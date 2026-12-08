#include "preview_disk_store.hpp"
#include "cache_directory.hpp"
#include "source_stamp.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/pipeline.hpp"
#include "../cache_version.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace dewarper::gui {
namespace {
constexpr std::string_view kLegacyRenderer =
    "91a5889b56d8b6b5f22da15aa178a3ca461bc8eb99f2514017579a11524be489";

using dewarper::writeFileWhole;
void writeFileWhole(const std::filesystem::path &path, const std::vector<unsigned char> &bytes) {
    writeOutputFile(path, [&](const auto &temporary) {
        std::ofstream output(temporary, std::ios::binary);
        output.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        output.close();
        if (!output)
            throw std::runtime_error("could not write preview pixels");
    });
}

std::mutex temporary_folder_mutex;
std::filesystem::path temporary_folder;
std::filesystem::path temporaryFolder() {
    std::lock_guard<std::mutex> lock(temporary_folder_mutex);
    return temporary_folder.empty() ? std::filesystem::temp_directory_path() : temporary_folder;
}
} // namespace

class PreviewDiskStore::State {
  public:
    explicit State(std::size_t budget = std::size_t(4) << 30,
                   std::filesystem::path temporary_parent = {})
        : temporary_parent_(std::move(temporary_parent)), budget_(budget) {}
    ~State() { removeTemporary(directory_, persistent_, directory_owner_); }

    static void removeAbandoned(const std::filesystem::path &folder) noexcept {
        const auto settled =
            std::filesystem::file_time_type::clock::now() - std::chrono::minutes(10);
        std::error_code error;
        for (std::filesystem::directory_iterator entry(folder, error), end; !error && entry != end;
             entry.increment(error)) {
            std::error_code unreadable;
            if (entry->path().filename().u8string().rfind("dewarper-previews-", 0) != 0 ||
                !entry->is_directory(unreadable) || entry->last_write_time(unreadable) > settled ||
                unreadable)
                continue;
            try {
                removeTemporary(entry->path(), false,
                                std::make_shared<CacheDirectory>(entry->path()));
            } catch (const std::exception &) {
            }
        }
    }

    void setImageFormat(CacheImageFormat format) {
        (void)cacheJpegQuality(format);
        std::lock_guard<std::mutex> lock(mutex_);
        format_ = format;
    }

    CacheImageFormat imageFormat() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return format_;
    }

    static nlohmann::json describeCanvas(const Canvas &canvas) {
        Preview preview;
        preview.canvas = canvas;
        return describe(preview).at("canvas");
    }

    static Canvas restoreCanvas(const nlohmann::json &canvas) {
        return restore({{"canvas", canvas},
                        {"output_size", {0, 0}},
                        {"warnings", nlohmann::json::array()}})
            .canvas;
    }

    std::optional<bool> sourceRefreshStatus(const std::string &identity) const {
        if (identity.empty())
            return std::nullopt;
        std::lock_guard<std::mutex> lock(mutex_);
        if (suspended_ || directory_.empty())
            return std::nullopt;
        const auto inspect = [&](const std::string &candidate) -> std::optional<bool> {
            try {
                const auto metadata = readJson(directory_ / filename(candidate));
                if (metadata.at("identity") == candidate && !metadataOnly(metadata))
                    return requiresSourceRender(metadata, format_);
            } catch (const std::exception &) {
            }
            return std::nullopt;
        };
        if (const auto result = inspect(identity))
            return *result;
        for (const auto &candidate : compatibleIdentities(identity))
            if (const auto result = inspect(candidate.first))
                return *result;
        return std::nullopt;
    }

    void transcodeExisting(const PipelineCallbacks &callbacks = {}) {
        if (!loadIndex(callbacks))
            return;
        std::vector<Record> records;
        CacheImageFormat format;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            records = records_;
            format = format_;
        }
        const auto interrupted = [&] {
            return (callbacks.cancelled && callbacks.cancelled()) || imageFormat() != format;
        };
        for (const auto &record : records) {
            if (record.image.empty())
                continue;
            if (interrupted())
                return;
            try {
                std::string identity, previous_image;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    const auto metadata = readJson(directory_ / record.manifest);
                    if (matchesFormat(metadata, format) || requiresSourceRender(metadata, format))
                        continue;
                    identity = metadata.at("identity");
                    previous_image = imageFilename(metadata);
                }
                nlohmann::json metadata;
                if (auto preview = read(identity, &metadata, false)) {
                    if (interrupted())
                        return;
                    write(identity, *preview, metadata, previous_image);
                }
            } catch (const std::exception &) {
            }
        }
    }

    bool retirementDue() const noexcept {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        return lock && !suspended_ && next_retirement_ && nowSeconds() >= next_retirement_;
    }

    void pruneRetired() noexcept {
        if (!retirementDue())
            return;
        try {
            if (loadIndex({}, true))
                withOpenDirectory([&] { pruneOccasionallyLocked(); });
        } catch (const std::exception &) {
        }
    }

    void clearAndSuspend() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        suspended_ = true;
        try {
            if (!directory_.empty()) {
                auto operation = lockDirectory();
                if (operation.onlyOwner()) {
                    std::error_code error;
                    for (const auto &entry :
                         std::filesystem::directory_iterator(directory_, error)) {
                        if (managedFile(entry.path()))
                            std::filesystem::remove(entry.path(), error);
                        else
                            removeAbandonedStage(entry, true);
                    }
                    std::filesystem::remove(directory_, error);
                }
            }
        } catch (const std::exception &) {
        }
        forgetDirectoryLocked();
    }

    void suspend() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        removeTemporary(directory_, persistent_, directory_owner_);
        forgetDirectoryLocked();
        persistent_ = false;
    }

    bool setDirectory(const std::filesystem::path &path, bool persistent) {
        std::lock_guard<std::mutex> migration(migration_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (suspended_ || !budget_)
                return false;
            if ((persistent && persistent_ && path == directory_) || (!persistent && !persistent_))
                return true;
        }
        if (!loadIndex())
            return false;
        std::filesystem::path target;
        std::shared_ptr<CacheDirectory> target_owner;
        try {
            target = persistent ? path : temporaryDirectory();
            if (target.empty())
                return false;
            target_owner = std::make_shared<CacheDirectory>(target);
            bool target_empty;
            {
                auto operation = target_owner->lock();
                std::filesystem::create_directories(target);
                target_empty = std::filesystem::is_empty(target);
                const auto probe = target / (".dewarper-probe-" + token_);
                writeFileWhole(probe, "");
                std::filesystem::remove(probe);
            }
            std::filesystem::path previous;
            std::shared_ptr<CacheDirectory> previous_owner;
            std::vector<Record> records;
            bool was_persistent;
            std::uint64_t generation;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (suspended_)
                    throw std::runtime_error("cache migration canceled");
                previous = directory_;
                if (!previous.empty() && !directory_owner_)
                    directory_owner_ = std::make_shared<CacheDirectory>(previous);
                previous_owner = directory_owner_;
                was_persistent = persistent_;
                generation = directory_generation_;
                records = records_;
            }
            std::vector<Record> migrated;
            for (const auto &record : records) {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (suspended_ || generation != directory_generation_)
                        throw std::runtime_error("cache migration canceled");
                }
                nlohmann::json metadata;
                std::vector<unsigned char> bytes, alpha_bytes;
                try {
                    auto operation = previous_owner->lock();
                    metadata = readJson(previous / record.manifest);
                    if (!metadataOnly(metadata)) {
                        bytes = readBytes(previous / imageFilename(metadata), metadata.at("bytes"));
                        const auto alpha = alphaFilename(metadata);
                        if (!alpha.empty())
                            alpha_bytes = readBytes(previous / alpha, metadata.at("alpha_bytes"));
                    }
                } catch (const std::exception &) {
                    continue;
                }
                auto operation = target_owner->lock();
                if (metadataOnly(metadata))
                    writeManifest(target, record.manifest, metadata);
                else
                    publish(target, record.manifest, metadata, bytes, alpha_bytes);
                replaceRecord(migrated, recordFrom(record.manifest, metadata));
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (suspended_ || generation != directory_generation_)
                    throw std::runtime_error("cache migration canceled");
                directory_ = target;
                directory_owner_ = target_owner;
                ++directory_generation_;
                index_loaded_ = target_empty;
                persistent_ = persistent;
                records_ = std::move(migrated);
                accounted_bytes_ = 0;
                next_retirement_ = nowSeconds();
            }
            removeTemporary(previous, was_persistent, previous_owner);
            return true;
        } catch (const std::exception &) {
            removeTemporary(target, persistent, target_owner);
            return false;
        }
    }

    CacheDirectory::Guard lockDirectory() {
        if (!directory_owner_)
            directory_owner_ = std::make_shared<CacheDirectory>(directory_);
        return directory_owner_->lock();
    }
    template <typename Body, typename Result = std::invoke_result_t<Body &>>
    Result withOpenDirectory(Body body) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (suspended_ || directory_.empty())
            return Result();
        auto operation = lockDirectory();
        return body();
    }
    void forgetDirectoryLocked() {
        directory_.clear();
        directory_owner_.reset();
        ++directory_generation_;
        index_loaded_ = true;
        records_.clear();
        accounted_bytes_ = 0;
        next_retirement_ = 0;
    }

    std::string sessionIdentity() {
        std::lock_guard<std::mutex> lock(mutex_);
        return token_ + "-" + std::to_string(++next_file_);
    }

    void activate(const std::string &identity) noexcept {
        try {
            withOpenDirectory([&] { activateLocked(filename(identity)); });
        } catch (const std::exception &) {
        }
    }

    std::optional<nlohmann::json> readMetadata(const std::string &identity,
                                               const std::string &replacement_identity = {}) {
        if (identity.empty())
            return std::nullopt;
        try {
            return withOpenDirectory([&]() -> std::optional<nlohmann::json> {
                pruneOccasionallyLocked();
                const auto manifest = filename(identity);
                const auto metadata = readJson(directory_ / manifest);
                if (!metadataOnly(metadata) || metadata.at("identity") != identity)
                    return std::nullopt;
                replaceRecord(records_, recordFrom(manifest, metadata));
                activateLocked(manifest);
                std::error_code error;
                std::filesystem::last_write_time(
                    directory_ / manifest, std::filesystem::file_time_type::clock::now(), error);
                if (!replacement_identity.empty()) {
                    try {
                        promoteIdentityLocked(identity, replacement_identity);
                    } catch (const std::exception &) {
                    }
                }
                return std::optional<nlohmann::json>{metadata.at("metadata")};
            });
        } catch (const std::exception &) {
            return std::nullopt;
        }
    }

    bool writeMetadata(const std::string &identity, const nlohmann::json &value) {
        if (identity.empty())
            return false;
        const nlohmann::json metadata = {
            {"format", "dewarper-preview-metadata-1"}, {"identity", identity}, {"metadata", value}};
        const auto bytes = metadata.dump().size();
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            if (suspended_ || bytes > budget_)
                return false;
            if (directory_.empty()) {
                directory_ = temporaryDirectory();
                ++directory_generation_;
            }
            if (directory_.empty())
                return false;
            auto operation = lockDirectory();
            const auto manifest = filename(identity);
            try {
                const auto previous = recordFrom(manifest, readJson(directory_ / manifest));
                if (!previous.image.empty()) {
                    touchPayload(previous);
                    scheduleRetirement(nowSeconds() + retirement_seconds);
                }
            } catch (const std::exception &) {
            }
            writeManifest(directory_, manifest, metadata);
            replaceRecord(records_, recordFrom(manifest, metadata));
            activateLocked(manifest);
            accounted_bytes_ += bytes;
            if (accounted_bytes_ > budget_)
                pruneLocked();
            else
                pruneOccasionallyLocked();
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }

    bool setMetadata(const std::string &identity, const nlohmann::json &extra_metadata) {
        try {
            return withOpenDirectory([&] {
                const auto manifest = filename(identity);
                auto metadata = readJson(directory_ / manifest);
                if (metadata.at("identity") != identity)
                    return false;
                if (metadata.value("metadata", nlohmann::json()) == extra_metadata)
                    return true;
                metadata["metadata"] = extra_metadata;
                writeManifest(directory_, manifest, metadata);
                return true;
            });
        } catch (const std::exception &) {
            return false;
        }
    }

    bool write(const std::string &identity, const Preview &preview,
               const nlohmann::json &extra_metadata = nullptr) {
        return write(identity, preview, extra_metadata, {});
    }

  private:
    bool write(const std::string &identity, const Preview &preview,
               const nlohmann::json &extra_metadata, const std::string &previous_image) {
        if (!budget_ || preview.bgr.empty())
            return false;
        try {
            CacheImageFormat format;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (suspended_)
                    return false;
                format = format_;
            }
            const int quality = cacheJpegQuality(format);
            cv::Mat pixels = preview.bgr;
            if (!quality && !preview.alpha.empty()) {
                cv::cvtColor(preview.bgr, pixels, cv::COLOR_BGR2BGRA);
                cv::insertChannel(preview.alpha, pixels, 3);
            }
            std::vector<unsigned char> encoded, alpha_encoded;
            const auto extension = quality ? ".jpg" : ".png";
            const std::vector<int> encoding =
                quality ? std::vector<int>{cv::IMWRITE_JPEG_QUALITY, quality}
                        : std::vector<int>{cv::IMWRITE_PNG_COMPRESSION, 1};
            if (!cv::imencode(extension, pixels, encoded, encoding) ||
                (quality && !preview.alpha.empty() &&
                 !cv::imencode(".png", preview.alpha, alpha_encoded,
                               {cv::IMWRITE_PNG_COMPRESSION, 1})) ||
                encoded.size() + alpha_encoded.size() > budget_)
                return false;
            std::lock_guard<std::mutex> lock(mutex_);
            if (suspended_ || format != format_)
                return false;
            if (directory_.empty()) {
                directory_ = temporaryDirectory();
                ++directory_generation_;
            }
            if (directory_.empty())
                return false;
            auto operation = lockDirectory();
            const auto manifest = filename(identity);
            if (!previous_image.empty() &&
                imageFilename(readJson(directory_ / manifest)) != previous_image)
                return false;
            const auto basename = prefix() + token_ + "-" + std::to_string(++next_file_);
            const auto image = basename + extension;
            const auto alpha = alpha_encoded.empty() ? std::string{} : basename + "-alpha.png";
            auto metadata = describe(preview);
            metadata["format"] = "dewarper-preview-1";
            metadata["identity"] = identity;
            metadata["image"] = image;
            metadata["bytes"] = encoded.size();
            metadata["encoding"] = quality ? "jpeg" : "png";
            metadata["quality"] = quality;
            metadata["source_quality"] = quality ? quality : 101;
            metadata["crop_geometry_revision"] = cropGeometryRevision(identity);
            metadata["metadata"] = extra_metadata;
            if (!alpha.empty()) {
                metadata["alpha_image"] = alpha;
                metadata["alpha_bytes"] = alpha_encoded.size();
            }
            std::optional<Record> previous;
            try {
                const auto old = readJson(directory_ / manifest);
                previous = recordFrom(manifest, old);
                if (!previous_image.empty()) {
                    metadata["source_quality"] =
                        std::min(sourceQuality(old), quality ? quality : 101);
                    metadata["crop_geometry_revision"] =
                        old.value("crop_geometry_revision", nlohmann::json(0));
                }
                if (old.at("identity") == identity && old.contains("compatibility_group") &&
                    !previous->group.empty())
                    metadata["compatibility_group"] = nlohmann::json::parse(previous->group);
            } catch (const std::exception &) {
            }
            if (!previous_image.empty() && previous && previous->retired)
                metadata["retired_at"] = previous->retired;
            publish(directory_, manifest, metadata, encoded, alpha_encoded);
            replaceRecord(records_, recordFrom(manifest, metadata));
            if (previous) {
                touchPayload(*previous);
                scheduleRetirement(nowSeconds() + retirement_seconds);
            }
            if (previous_image.empty())
                activateLocked(manifest);
            accounted_bytes_ += encoded.size() + alpha_encoded.size() + metadata.dump().size();
            if (accounted_bytes_ > budget_)
                pruneLocked();
            else
                pruneOccasionallyLocked();
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }

  public:
    std::optional<Preview> read(const std::string &identity,
                                nlohmann::json *extra_metadata = nullptr,
                                const std::string &replacement_identity = {}) {
        if (auto preview = read(identity, extra_metadata, true)) {
            if (!replacement_identity.empty())
                promoteIdentity(identity, replacement_identity);
            return preview;
        }
        for (const auto &candidate : compatibleIdentities(identity)) {
            if (auto preview = read(candidate.first, extra_metadata, true)) {
                if (!replacement_identity.empty())
                    promoteIdentity(candidate.first, replacement_identity);
                else if (candidate.second)
                    adoptCompatibilityGroup(candidate.first, identity);
                return preview;
            }
        }
        return std::nullopt;
    }

  private:
    static std::vector<std::pair<std::string, bool>>
    compatibleIdentities(const std::string &identity) {
        std::vector<std::pair<std::string, bool>> result;
        auto [key, region] = parseIdentity(identity);
        if (!key.is_object() || !key.contains("renderer") || !key["renderer"].is_string() ||
            key["renderer"] != detail::renderCacheVersion() || !key.contains("purpose") ||
            !key["purpose"].is_string())
            return result;
        const auto purpose = key.value("purpose", std::string());
        if (purpose != "preview" && purpose != "editing-context-1")
            return result;
        for (const auto version : detail::compatibleRenderCacheVersions()) {
            const bool legacy = version == kLegacyRenderer;
            if (legacy && purpose != "preview")
                continue;
            auto compatible = key;
            compatible["renderer"] = std::string(version);
            if (legacy) {
                compatible.erase("purpose");
                compatible.erase("page");
            }
            if (region) {
                auto regional = nlohmann::json::parse(identity);
                regional[0] = compatible.dump();
                compatible = std::move(regional);
            }
            result.emplace_back(compatible.dump(), legacy);
        }
        return result;
    }

    std::optional<Preview> read(const std::string &identity, nlohmann::json *extra_metadata,
                                bool activate) {
        if (identity.empty())
            return std::nullopt;
        nlohmann::json metadata;
        try {
            std::vector<unsigned char> encoded, alpha_encoded;
            const bool found = withOpenDirectory([&] {
                pruneOccasionallyLocked();
                const auto manifest = filename(identity);
                metadata = readJson(directory_ / manifest);
                if (metadata.at("format") != "dewarper-preview-1" ||
                    metadata.at("identity") != identity)
                    return false;
                const auto image = imageFilename(metadata);
                encoded = readBytes(directory_ / image, metadata.at("bytes"));
                const auto alpha = alphaFilename(metadata);
                if (!alpha.empty())
                    alpha_encoded = readBytes(directory_ / alpha, metadata.at("alpha_bytes"));
                replaceRecord(records_, recordFrom(manifest, metadata));
                std::error_code error;
                const auto now = std::filesystem::file_time_type::clock::now();
                std::filesystem::last_write_time(directory_ / image, now, error);
                std::filesystem::last_write_time(directory_ / manifest, now, error);
                if (!alpha.empty())
                    std::filesystem::last_write_time(directory_ / alpha, now, error);
                return true;
            });
            if (!found)
                return std::nullopt;
            auto preview = restore(metadata);
            const auto size = metadata.at("size").get<std::array<int, 2>>();
            if (size[0] < 1 || size[1] < 1 || std::uint64_t(size[0]) * size[1] > 64'000'000)
                throw std::runtime_error("invalid cached preview pixels");
            const bool alpha = metadata.at("alpha");
            const bool jpeg = metadata.value("encoding", "png") == "jpeg";
            if (jpeg ? !jpegHeaderMatches(encoded, size)
                     : !pngHeaderMatches(encoded, size, alpha ? 6 : 2))
                throw std::runtime_error("invalid cached preview pixels");
            if (jpeg && (alpha != !alpha_encoded.empty() ||
                         (alpha && !pngHeaderMatches(alpha_encoded, size, 0))))
                throw std::runtime_error("invalid cached preview pixels");
            const auto pixels = cv::imdecode(encoded, cv::IMREAD_UNCHANGED);
            if (pixels.size() != cv::Size(size[0], size[1]) ||
                pixels.type() != (alpha && !jpeg ? CV_8UC4 : CV_8UC3))
                throw std::runtime_error("invalid cached preview pixels");
            if (jpeg && alpha) {
                preview.alpha = cv::imdecode(alpha_encoded, cv::IMREAD_UNCHANGED);
                if (preview.alpha.size() != pixels.size() || preview.alpha.type() != CV_8UC1)
                    throw std::runtime_error("invalid cached preview pixels");
                preview.bgr = pixels;
            } else if (alpha) {
                cv::cvtColor(pixels, preview.bgr, cv::COLOR_BGRA2BGR);
                cv::extractChannel(pixels, preview.alpha, 3);
            } else
                preview.bgr = pixels;
            if (extra_metadata)
                *extra_metadata = metadata.value("metadata", nlohmann::json());
            if (activate)
                withOpenDirectory([&] { activateLocked(filename(identity)); });
            return preview;
        } catch (const std::exception &) {
            discardCorrupt(identity, metadata);
            return std::nullopt;
        }
    }

  private:
    void promoteIdentity(const std::string &previous, const std::string &identity) noexcept {
        try {
            withOpenDirectory([&] { promoteIdentityLocked(previous, identity); });
        } catch (const std::exception &) {
        }
    }
    void promoteIdentityLocked(const std::string &previous, const std::string &identity) {
        const auto old_manifest = filename(previous), manifest = filename(identity);
        if (old_manifest == manifest)
            return;
        auto metadata = readJson(directory_ / old_manifest);
        if (metadata.at("identity") != previous)
            return;
        try {
            if (readJson(directory_ / manifest).at("identity") == identity)
                return;
        } catch (const std::exception &) {
        }
        metadata["identity"] = identity;
        metadata.erase("compatibility_group");
        writeManifest(directory_, manifest, metadata);
        std::error_code error;
        if (!std::filesystem::remove(directory_ / old_manifest, error)) {
            std::filesystem::remove(directory_ / manifest, error);
            return;
        }
        records_.erase(
            std::remove_if(records_.begin(), records_.end(),
                           [&](const auto &record) { return record.manifest == old_manifest; }),
            records_.end());
        replaceRecord(records_, recordFrom(manifest, metadata));
        activateLocked(manifest);
    }
    void adoptCompatibilityGroup(const std::string &legacy, const std::string &current) noexcept {
        try {
            const auto group = identityGroup(current);
            if (group.empty())
                return;
            withOpenDirectory([&] {
                const auto manifest = filename(legacy);
                auto metadata = readJson(directory_ / manifest);
                const auto parsed_group = nlohmann::json::parse(group);
                if (metadata.at("identity") != legacy ||
                    metadata.value("compatibility_group", nlohmann::json()) == parsed_group)
                    return;
                metadata["compatibility_group"] = parsed_group;
                writeManifest(directory_, manifest, metadata);
                replaceRecord(records_, recordFrom(manifest, metadata));
                activateLocked(manifest);
            });
        } catch (const std::exception &) {
        }
    }

    void discardCorrupt(const std::string &identity, const nlohmann::json &observed) noexcept {
        if (observed.is_null())
            return;
        try {
            withOpenDirectory([&] {
                const auto manifest = filename(identity);
                if (readJson(directory_ / manifest) != observed)
                    return;
                const auto record = recordFrom(manifest, observed);
                std::error_code error;
                std::filesystem::remove(directory_ / manifest, error);
                removePayload(directory_, record);
                records_.erase(
                    std::remove_if(records_.begin(), records_.end(),
                                   [&](const auto &item) { return item.manifest == manifest; }),
                    records_.end());
            });
        } catch (const std::exception &) {
        }
    }
    struct Record {
        std::string manifest, image, alpha, group;
        std::int64_t retired = 0;
        std::uint64_t accessed_order = 0;
        std::optional<std::array<std::uint64_t, 4>> manifest_stamp;
    };
    static std::string prefix() { return "dewarper-preview-v1-"; }
    static constexpr std::int64_t retirement_seconds = 30;
    static std::int64_t nowSeconds() {
        return std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }
    static bool managedFile(const std::filesystem::path &path) {
        const auto name = path.filename().string();
        const auto extension = path.extension();
        return name.compare(0, prefix().size(), prefix()) == 0 &&
               (extension == ".png" || extension == ".jpg" || extension == ".json");
    }
    struct IdentityKey {
        nlohmann::json key;
        bool region;
    };
    static IdentityKey parseIdentity(const std::string &identity) {
        auto key = nlohmann::json::parse(identity, nullptr, false);
        const bool region =
            key.is_array() && key.size() == 7 && key[0].is_string() && key[1] == "region";
        if (region)
            key = nlohmann::json::parse(key[0].get<std::string>(), nullptr, false);
        return {std::move(key), region};
    }
    static std::string identityGroup(const std::string &identity) {
        const auto [key, region] = parseIdentity(identity);
        if (!key.is_object() || !key.contains("page") || !key.contains("source") ||
            !key.contains("frame") || !key.contains("maximum"))
            return {};
        return nlohmann::json::array({key.at("source"), key.at("frame"), key.at("page"),
                                      key.at("maximum"), key.value("purpose", "preview"), region})
            .dump();
    }
    static Record recordFrom(const std::string &manifest, const nlohmann::json &metadata) {
        auto group = identityGroup(metadata.at("identity"));
        if (group.empty() && metadata.contains("compatibility_group")) {
            const auto [key, region] = parseIdentity(metadata.at("identity").get<std::string>());
            const auto &saved = metadata.at("compatibility_group");
            if (key.is_object() && key.value("renderer", std::string()) == kLegacyRenderer &&
                !key.contains("page") && !key.contains("purpose") && saved.is_array() &&
                saved.size() == 6 && saved[2].is_number_unsigned() &&
                saved[0] == key.at("source") && saved[1] == key.at("frame") &&
                saved[3] == key.at("maximum") && saved[4] == "preview" && saved[5] == region)
                group = saved.dump();
        }
        return {manifest, metadataOnly(metadata) ? std::string{} : imageFilename(metadata),
                metadataOnly(metadata) ? std::string{} : alphaFilename(metadata), std::move(group),
                metadata.value("retired_at", std::int64_t(0))};
    }
    void touchPayload(const Record &record) {
        std::error_code error;
        const auto now = std::filesystem::file_time_type::clock::now();
        if (!record.image.empty())
            std::filesystem::last_write_time(directory_ / record.image, now, error);
        if (!record.alpha.empty())
            std::filesystem::last_write_time(directory_ / record.alpha, now, error);
    }
    void activateLocked(const std::string &manifest) {
        const auto active = std::find_if(records_.begin(), records_.end(), [&](const auto &record) {
            return record.manifest == manifest;
        });
        if (active == records_.end())
            return;
        const auto active_stamp = sourceChangeStamp(directory_ / manifest);
        if (active->manifest_stamp && *active->manifest_stamp != active_stamp)
            *active = recordFrom(manifest, readJson(directory_ / manifest));
        active->manifest_stamp = active_stamp;
        active->accessed_order = ++access_clock_;
        if (active->group.empty())
            return;
        const auto group = active->group;
        const auto now = nowSeconds();
        for (auto &record : records_) {
            if (record.group != group ||
                (record.manifest == manifest ? !record.retired : record.retired != 0))
                continue;
            try {
                auto metadata = readJson(directory_ / record.manifest);
                const auto retired = record.manifest == manifest ? 0 : now + retirement_seconds;
                metadata["retired_at"] = retired;
                writeManifest(directory_, record.manifest, metadata);
                const auto accessed = record.accessed_order;
                record = recordFrom(record.manifest, metadata);
                record.accessed_order = accessed;
                record.manifest_stamp = sourceChangeStamp(directory_ / record.manifest);
                if (retired)
                    scheduleRetirement(retired);
            } catch (const std::exception &) {
            }
        }
    }
    void scheduleRetirement(std::int64_t deadline) {
        if (!next_retirement_ || deadline < next_retirement_)
            next_retirement_ = deadline;
    }
    void pruneOccasionallyLocked() {
        if (next_retirement_ && nowSeconds() >= next_retirement_)
            pruneLocked();
    }
    static void removeAbandonedStage(const std::filesystem::directory_entry &entry, bool force) {
        std::error_code error;
        if (entry.path().filename().string().rfind(".dewarper-write-", 0) != 0 ||
            !entry.is_directory(error) || entry.is_symlink(error))
            return;
        const auto modified = entry.last_write_time(error);
        if (error || (!force && std::filesystem::file_time_type::clock::now() - modified <
                                    std::chrono::seconds(retirement_seconds)))
            return;
        bool managed = true;
        for (const auto &child : std::filesystem::directory_iterator(entry.path(), error))
            managed = managed && managedFile(child.path()) && !child.is_directory(error);
        if (managed && !error)
            std::filesystem::remove_all(entry.path(), error);
    }
    static std::string filename(const std::string &identity) {
        std::uint64_t hash = 14695981039346656037ULL;
        for (unsigned char byte : identity) {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
        std::ostringstream name;
        name << prefix() << std::hex << std::setw(16) << std::setfill('0') << hash << ".json";
        return name.str();
    }
    static std::string imageFilename(const nlohmann::json &metadata, const char *key = "image") {
        const auto name = metadata.at(key).get<std::string>();
        const auto path = std::filesystem::path(name);
        if (name.compare(0, prefix().size(), prefix()) != 0 || path.filename() != path ||
            (path.extension() != ".png" && path.extension() != ".jpg"))
            throw std::runtime_error("invalid preview image filename");
        return name;
    }
    static std::string alphaFilename(const nlohmann::json &metadata) {
        if (!metadata.contains("alpha_image"))
            return {};
        const auto name = imageFilename(metadata, "alpha_image");
        if (std::filesystem::path(name).extension() != ".png")
            throw std::runtime_error("invalid preview alpha filename");
        return name;
    }
    static bool metadataOnly(const nlohmann::json &metadata) {
        return metadata.value("format", "") == "dewarper-preview-metadata-1";
    }
    static void writeManifest(const std::filesystem::path &directory, const std::string &manifest,
                              const nlohmann::json &metadata) {
        writeFileWhole(directory / manifest, metadata.dump());
    }
    static int sourceQuality(const nlohmann::json &metadata) {
        return metadata.value("source_quality", 0);
    }
    static int cropGeometryRevision(const std::string &identity) {
        const auto key = parseIdentity(identity).key;
        if (!key.is_object() || !key.contains("render"))
            return 0;
        const auto &render = key.at("render");
        if (!render.is_array() || render.size() < 4)
            return 0;
        const auto &crop = render[3];
        if (crop == "content" && render.size() > 9 && render[9] != "photographed")
            return 2;
        return crop == "tight" || crop == "loose" || crop == "content" || crop == "content-layer"
                   ? 1
                   : 0;
    }
    static bool requiresSourceRender(const nlohmann::json &metadata, CacheImageFormat format) {
        const int required_revision = cropGeometryRevision(metadata.at("identity"));
        const auto revision = metadata.find("crop_geometry_revision");
        if (required_revision && (revision == metadata.end() || !revision->is_number_integer() ||
                                  *revision < required_revision))
            return true;
        const int quality = cacheJpegQuality(format);
        if ((quality ? quality : 101) > sourceQuality(metadata))
            return true;
        return metadata.value("encoding", "png") == "jpeg" && !matchesFormat(metadata, format);
    }
    static bool matchesFormat(const nlohmann::json &metadata, CacheImageFormat format) {
        const int quality = cacheJpegQuality(format);
        return metadata.value("encoding", "png") == (quality ? "jpeg" : "png") &&
               metadata.value("quality", 0) == quality;
    }
    static void removePayload(const std::filesystem::path &directory, const Record &record) {
        std::error_code error;
        if (!record.image.empty())
            std::filesystem::remove(directory / record.image, error);
        if (!record.alpha.empty())
            std::filesystem::remove(directory / record.alpha, error);
    }
    static bool pngHeaderMatches(const std::vector<unsigned char> &encoded,
                                 const std::array<int, 2> &size, int colour_type) {
        constexpr std::array<unsigned char, 16> header = {137, 80, 78, 71, 13,  10,  26,  10,
                                                          0,   0,  0,  13, 'I', 'H', 'D', 'R'};
        if (encoded.size() < 33 || !std::equal(header.begin(), header.end(), encoded.begin()))
            return false;
        const auto dimension = [&](std::size_t offset) {
            return (std::uint32_t(encoded[offset]) << 24) |
                   (std::uint32_t(encoded[offset + 1]) << 16) |
                   (std::uint32_t(encoded[offset + 2]) << 8) | encoded[offset + 3];
        };
        return dimension(16) == static_cast<std::uint32_t>(size[0]) &&
               dimension(20) == static_cast<std::uint32_t>(size[1]) && encoded[24] == 8 &&
               encoded[25] == colour_type && encoded[26] == 0 && encoded[27] == 0 &&
               encoded[28] <= 1;
    }
    static bool jpegHeaderMatches(const std::vector<unsigned char> &encoded,
                                  const std::array<int, 2> &size) {
        if (encoded.size() < 4 || encoded[0] != 0xff || encoded[1] != 0xd8)
            return false;
        std::size_t offset = 2;
        while (offset + 3 < encoded.size()) {
            if (encoded[offset++] != 0xff)
                return false;
            while (offset < encoded.size() && encoded[offset] == 0xff)
                ++offset;
            if (offset == encoded.size())
                return false;
            const auto marker = encoded[offset++];
            if (marker == 0xda || marker == 0xd9 || marker == 0)
                return false;
            if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8))
                continue;
            if (offset + 2 > encoded.size())
                return false;
            const std::size_t length = (std::size_t(encoded[offset]) << 8) | encoded[offset + 1];
            if (length < 2 || length > encoded.size() - offset)
                return false;
            if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 &&
                marker != 0xcc) {
                if (length < 17)
                    return false;
                const int height = (int(encoded[offset + 3]) << 8) | encoded[offset + 4];
                const int width = (int(encoded[offset + 5]) << 8) | encoded[offset + 6];
                return encoded[offset + 2] == 8 && encoded[offset + 7] == 3 && width == size[0] &&
                       height == size[1];
            }
            offset += length;
        }
        return false;
    }
    static std::vector<unsigned char> readBytes(const std::filesystem::path &path,
                                                std::size_t size) {
        if (size > 256u * 1024 * 1024 || std::filesystem::file_size(path) != size)
            throw std::runtime_error("invalid preview file size");
        std::vector<unsigned char> bytes(size);
        std::ifstream input(path, std::ios::binary);
        input.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
        if (!input)
            throw std::runtime_error("could not read preview");
        return bytes;
    }
    static nlohmann::json readJson(const std::filesystem::path &path) {
        const auto size = std::filesystem::file_size(path);
        if (size > 32u * 1024 * 1024)
            throw std::runtime_error("invalid preview metadata size");
        const auto bytes = readBytes(path, static_cast<std::size_t>(size));
        return nlohmann::json::parse(bytes.begin(), bytes.end());
    }
    static void publish(const std::filesystem::path &directory, const std::string &manifest,
                        const nlohmann::json &metadata, const std::vector<unsigned char> &pixels,
                        const std::vector<unsigned char> &alpha) {
        const auto image = directory / imageFilename(metadata);
        const auto alpha_name = alphaFilename(metadata);
        writeFileWhole(image, pixels);
        try {
            if (!alpha_name.empty())
                writeFileWhole(directory / alpha_name, alpha);
            writeManifest(directory, manifest, metadata);
        } catch (...) {
            std::error_code error;
            std::filesystem::remove(image, error);
            if (!alpha_name.empty())
                std::filesystem::remove(directory / alpha_name, error);
            throw;
        }
    }
    static void replaceRecord(std::vector<Record> &records, Record record) {
        const auto found = std::find_if(records.begin(), records.end(), [&](const Record &entry) {
            return entry.manifest == record.manifest;
        });
        if (found == records.end())
            records.push_back(std::move(record));
        else {
            record.accessed_order = found->accessed_order;
            *found = std::move(record);
        }
    }
    static std::vector<Record> readDirectory(const std::filesystem::path &directory,
                                             const PipelineCallbacks &callbacks,
                                             const std::vector<Record> &known = {}) {
        std::map<std::string, const Record *> previous;
        for (const auto &record : known)
            previous.emplace(record.manifest, &record);
        std::vector<Record> records;
        for (const auto &entry : std::filesystem::directory_iterator(directory)) {
            if (callbacks.cancelled && callbacks.cancelled())
                throw OperationCancelled();
            const auto name = entry.path().filename().string();
            if (name.compare(0, prefix().size(), prefix()) || entry.path().extension() != ".json")
                continue;
            try {
                const auto stamp = sourceChangeStamp(entry.path());
                const auto cached = previous.find(name);
                if (cached != previous.end() && cached->second->manifest_stamp == stamp) {
                    records.push_back(*cached->second);
                    continue;
                }
                const auto metadata = readJson(entry.path());
                if ((!metadataOnly(metadata) && metadata.at("format") != "dewarper-preview-1") ||
                    filename(metadata.at("identity")) != name)
                    continue;
                if (metadataOnly(metadata)) {
                    if (!metadata.contains("metadata"))
                        continue;
                } else {
                    const auto image = imageFilename(metadata);
                    const std::size_t bytes = metadata.at("bytes");
                    if (std::filesystem::file_size(directory / image) != bytes)
                        continue;
                    const auto alpha = alphaFilename(metadata);
                    if (!alpha.empty() && std::filesystem::file_size(directory / alpha) !=
                                              metadata.at("alpha_bytes").get<std::size_t>())
                        continue;
                }
                if (sourceChangeStamp(entry.path()) != stamp)
                    continue;
                auto record = recordFrom(name, metadata);
                record.manifest_stamp = stamp;
                records.push_back(std::move(record));
            } catch (const std::exception &) {
            }
        }
        return records;
    }
    bool loadIndex(const PipelineCallbacks &callbacks = {}, bool force = false) {
        std::lock_guard<std::mutex> indexing(index_mutex_);
        std::filesystem::path directory;
        std::uint64_t generation;
        std::map<std::string, std::tuple<std::string, std::int64_t, std::string>> observed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (suspended_)
                return false;
            if (directory_.empty() || (index_loaded_ && !force))
                return true;
            directory = directory_;
            generation = directory_generation_;
            for (const auto &record : records_)
                observed.emplace(record.manifest,
                                 std::make_tuple(record.image, record.retired, record.group));
        }
        try {
            auto loaded = readDirectory(directory, callbacks);
            std::lock_guard<std::mutex> lock(mutex_);
            if (suspended_ || generation != directory_generation_)
                return false;
            auto operation = lockDirectory();
            for (auto &record : loaded) {
                const auto current =
                    std::find_if(records_.begin(), records_.end(), [&](const auto &item) {
                        return item.manifest == record.manifest;
                    });
                const auto original = observed.find(record.manifest);
                if (current == records_.end())
                    records_.push_back(std::move(record));
                else if (original != observed.end() &&
                         std::tie(current->image, current->retired, current->group) ==
                             original->second) {
                    record.accessed_order = current->accessed_order;
                    *current = std::move(record);
                }
            }
            index_loaded_ = true;
            pruneLocked();
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }
    void pruneLocked() {
        if (directory_.empty() || suspended_ || !index_loaded_)
            return;
        refreshRecordsLocked();
        const auto now = nowSeconds();
        next_retirement_ = 0;
        evictToBudgetLocked(dropRetiredLocked(now), now);
    }
    void refreshRecordsLocked() {
        auto current = readDirectory(directory_, {}, records_);
        std::map<std::string, std::uint64_t> accessed;
        for (const auto &record : records_)
            accessed[record.manifest] = record.accessed_order;
        for (auto &record : current)
            record.accessed_order = accessed[record.manifest];
        records_ = std::move(current);
    }
    std::set<std::string> dropRetiredLocked(std::int64_t now) {
        std::set<std::string> referenced;
        std::error_code error;
        records_.erase(
            std::remove_if(records_.begin(), records_.end(),
                           [&](const Record &record) {
                               if (!std::filesystem::exists(directory_ / record.manifest, error) ||
                                   (!record.image.empty() &&
                                    !std::filesystem::exists(directory_ / record.image, error)) ||
                                   (!record.alpha.empty() &&
                                    !std::filesystem::exists(directory_ / record.alpha, error)))
                                   return true;
                               if (record.retired && record.retired <= now) {
                                   std::filesystem::remove(directory_ / record.manifest, error);
                                   removePayload(directory_, record);
                                   return true;
                               }
                               if (record.retired)
                                   scheduleRetirement(record.retired);
                               referenced.insert(record.manifest);
                               if (!record.image.empty())
                                   referenced.insert(record.image);
                               if (!record.alpha.empty())
                                   referenced.insert(record.alpha);
                               return false;
                           }),
            records_.end());
        return referenced;
    }
    void evictToBudgetLocked(const std::set<std::string> &referenced, std::int64_t now) {
        std::error_code error;
        struct CachedFile {
            std::filesystem::path path;
            std::uintmax_t bytes;
            std::filesystem::file_time_type accessed;
        };
        std::map<std::string, CachedFile> files;
        std::uintmax_t bytes = 0;
        const auto file_now = std::filesystem::file_time_type::clock::now();
        for (const auto &entry : std::filesystem::directory_iterator(directory_)) {
            if (!managedFile(entry.path())) {
                removeAbandonedStage(entry, false);
                if (entry.path().filename().string().rfind(".dewarper-write-", 0) == 0 &&
                    std::filesystem::exists(entry.path(), error))
                    scheduleRetirement(now + retirement_seconds);
                continue;
            }
            const auto name = entry.path().filename().string();
            const auto size = entry.file_size(error);
            if (error)
                continue;
            const auto accessed = entry.last_write_time(error);
            if (error)
                continue;
            if (!referenced.count(name)) {
                const auto age =
                    std::chrono::duration_cast<std::chrono::seconds>(file_now - accessed);
                if (age >= std::chrono::seconds(retirement_seconds)) {
                    std::filesystem::remove(entry.path(), error);
                    continue;
                }
                scheduleRetirement(now + retirement_seconds - age.count());
            }
            bytes += size;
            files.emplace(name, CachedFile{entry.path(), size, accessed});
        }
        struct CachedEntry {
            std::vector<CachedFile> files;
            std::filesystem::file_time_type accessed;
            std::uint64_t order = 0;
        };
        std::vector<CachedEntry> entries;
        for (const auto &record : records_) {
            CachedEntry entry{{}, std::filesystem::file_time_type::min(), record.accessed_order};
            for (const auto &name : {record.manifest, record.image, record.alpha}) {
                const auto found = files.find(name);
                if (found == files.end())
                    continue;
                entry.accessed = std::max(entry.accessed, found->second.accessed);
                entry.files.push_back(std::move(found->second));
                files.erase(found);
            }
            if (!entry.files.empty())
                entries.push_back(std::move(entry));
        }
        for (auto &[name, file] : files)
            entries.push_back({{std::move(file)}, file.accessed, 0});
        std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) {
            return std::tie(a.accessed, a.order) < std::tie(b.accessed, b.order);
        });
        const auto target =
            bytes > budget_ ? budget_ - std::min(budget_ / 10, std::size_t(256) << 20) : budget_;
        std::set<std::string> removed;
        for (const auto &entry : entries) {
            if (bytes <= target)
                break;
            for (const auto &file : entry.files)
                if (std::filesystem::remove(file.path, error)) {
                    bytes -= file.bytes;
                    removed.insert(file.path.filename().string());
                }
        }
        records_.erase(std::remove_if(records_.begin(), records_.end(),
                                      [&](const auto &record) {
                                          return removed.count(record.manifest) ||
                                                 removed.count(record.image) ||
                                                 removed.count(record.alpha);
                                      }),
                       records_.end());
        if (!removed.empty())
            scheduleRetirement(now + retirement_seconds);
        accounted_bytes_ = bytes;
    }
    std::filesystem::path temporaryDirectory() const {
        const auto parent = temporary_parent_.empty() ? temporaryFolder() : temporary_parent_;
        std::error_code created;
        std::filesystem::create_directories(parent, created);
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            const auto directory =
                parent / ("dewarper-previews-" + token_ + "-" + std::to_string(++next_directory_));
            std::error_code error;
            if (!std::filesystem::create_directory(directory, error))
                continue;
            std::filesystem::permissions(directory, std::filesystem::perms::owner_all,
                                         std::filesystem::perm_options::replace, error);
            if (!error)
                return directory;
            std::filesystem::remove(directory, error);
        }
        return {};
    }
    static void removeTemporary(const std::filesystem::path &path, bool persistent,
                                const std::shared_ptr<CacheDirectory> &owner) noexcept {
        if (persistent || path.empty())
            return;
        try {
            if (owner) {
                auto operation = owner->lock();
                if (!operation.onlyOwner())
                    return;
                std::error_code error;
                std::filesystem::remove_all(path, error);
            } else {
                std::error_code error;
                std::filesystem::remove_all(path, error);
            }
        } catch (const std::exception &) {
        }
    }
    static nlohmann::json englishWarnings(const std::vector<Message> &warnings) {
        auto result = nlohmann::json::array();
        for (const auto &warning : warnings)
            result.push_back(warning.englishLine());
        return result;
    }
    static std::vector<Message> restoredWarnings(const nlohmann::json &saved) {
        std::vector<Message> warnings;
        for (const auto &warning : saved.get<std::vector<std::string>>())
            warnings.push_back(Message::fromEnglish(warning));
        return warnings;
    }
    static nlohmann::json describe(const Preview &preview) {
        const auto &c = preview.canvas;
        nlohmann::json result = {
            {"size", {preview.bgr.cols, preview.bgr.rows}},
            {"alpha", !preview.alpha.empty()},
            {"output_size", {preview.output_size.width, preview.output_size.height}},
            {"warnings", englishWarnings(preview.warnings)},
            {"canvas",
             {{"origin", {c.origin.x, c.origin.y}},
              {"minimum", {c.minimum.x, c.minimum.y}},
              {"maximum", {c.maximum.x, c.maximum.y}},
              {"ppu", c.ppu},
              {"yppu", c.yppu},
              {"height_ratio", c.height_ratio},
              {"output_scale", c.output_scale},
              {"conservative_ppu", c.conservative_ppu},
              {"explicit_width", c.explicit_width},
              {"size", {c.size.width, c.size.height}},
              {"crop", c.crop},
              {"warnings", englishWarnings(c.warnings)},
              {"crop_failure_code", c.crop_failure_code},
              {"quarter_turns", c.quarter_turns},
              {"unrotated_size", {c.unrotated_size.width, c.unrotated_size.height}}}}};
        result["canvas"]["crop_footprint"] =
            c.crop_footprint ? nlohmann::json{c.crop_footprint->x, c.crop_footprint->y,
                                              c.crop_footprint->width, c.crop_footprint->height}
                             : nlohmann::json();
        return result;
    }
    static Preview restore(const nlohmann::json &metadata) {
        const auto &saved = metadata.at("canvas");
        const auto point = [&](const char *key) {
            const auto value = saved.at(key).get<std::array<double, 2>>();
            if (!std::isfinite(value[0]) || !std::isfinite(value[1]))
                throw std::runtime_error("invalid preview coordinate");
            return cv::Point2d(value[0], value[1]);
        };
        const auto size = [](const nlohmann::json &value) {
            const auto pair = value.get<std::array<int, 2>>();
            if (pair[0] < 0 || pair[1] < 0)
                throw std::runtime_error("invalid preview canvas size");
            return cv::Size(pair[0], pair[1]);
        };
        const auto positive = [&](const char *key) {
            const double value = saved.at(key);
            if (!std::isfinite(value) || value <= 0)
                throw std::runtime_error("invalid preview scale");
            return value;
        };
        Preview preview;
        preview.output_size = size(metadata.at("output_size"));
        preview.warnings = restoredWarnings(metadata.at("warnings"));
        auto &c = preview.canvas;
        c.origin = point("origin");
        c.minimum = point("minimum");
        c.maximum = point("maximum");
        c.ppu = positive("ppu");
        c.yppu = positive("yppu");
        c.height_ratio = positive("height_ratio");
        c.output_scale = positive("output_scale");
        c.conservative_ppu = positive("conservative_ppu");
        c.explicit_width = saved.at("explicit_width");
        c.size = size(saved.at("size"));
        c.crop = saved.at("crop");
        c.warnings = restoredWarnings(saved.at("warnings"));
        c.crop_failure_code = saved.at("crop_failure_code");
        c.quarter_turns = saved.at("quarter_turns");
        c.unrotated_size = size(saved.at("unrotated_size"));
        if (!saved.at("crop_footprint").is_null()) {
            const auto box = saved.at("crop_footprint").get<std::array<double, 4>>();
            for (double value : box)
                if (!std::isfinite(value))
                    throw std::runtime_error("invalid preview crop footprint");
            c.crop_footprint = cv::Rect2d(box[0], box[1], box[2], box[3]);
        }
        return preview;
    }
    inline static std::atomic<std::uint64_t> next_directory_{0};
    static std::string sessionToken() {
        const auto time = std::chrono::steady_clock::now().time_since_epoch().count();
        try {
            return std::to_string(std::random_device{}()) + "-" + std::to_string(time);
        } catch (const std::exception &) {
            return std::to_string(time) + "-" + std::to_string(++next_directory_);
        }
    }
    const std::string token_ = sessionToken();
    mutable std::mutex mutex_;
    std::mutex index_mutex_, migration_mutex_;
    std::shared_ptr<CacheDirectory> directory_owner_;
    std::filesystem::path directory_, temporary_parent_;
    bool persistent_ = false, suspended_ = false, index_loaded_ = true;
    std::uint64_t directory_generation_ = 0;
    std::int64_t next_retirement_ = 0;
    std::vector<Record> records_;
    std::size_t budget_;
    std::uintmax_t accounted_bytes_ = 0;
    std::uint64_t next_file_ = 0, access_clock_ = 0;
    CacheImageFormat format_ = CacheImageFormat::Png;
};

PreviewDiskStore::PreviewDiskStore(std::size_t budget, std::filesystem::path temporary_parent)
    : state_(std::make_unique<State>(budget, std::move(temporary_parent))) {}
PreviewDiskStore::~PreviewDiskStore() = default;
void PreviewDiskStore::useTemporaryFolder(std::filesystem::path folder) {
    std::lock_guard<std::mutex> lock(temporary_folder_mutex);
    temporary_folder = std::move(folder);
}
void PreviewDiskStore::removeAbandoned(const std::filesystem::path &folder) noexcept {
    State::removeAbandoned(folder);
}
void PreviewDiskStore::setImageFormat(CacheImageFormat format) { state_->setImageFormat(format); }
CacheImageFormat PreviewDiskStore::imageFormat() const { return state_->imageFormat(); }
nlohmann::json PreviewDiskStore::describeCanvas(const Canvas &canvas) {
    return State::describeCanvas(canvas);
}
Canvas PreviewDiskStore::restoreCanvas(const nlohmann::json &canvas) {
    return State::restoreCanvas(canvas);
}
bool PreviewDiskStore::needsSourceRender(const std::string &identity) const {
    return state_->sourceRefreshStatus(identity).value_or(false);
}
std::optional<bool> PreviewDiskStore::sourceRefreshStatus(const std::string &identity) const {
    return state_->sourceRefreshStatus(identity);
}
void PreviewDiskStore::transcodeExisting(const PipelineCallbacks &callbacks) {
    state_->transcodeExisting(callbacks);
}
bool PreviewDiskStore::retirementDue() const noexcept { return state_->retirementDue(); }
void PreviewDiskStore::pruneRetired() noexcept { state_->pruneRetired(); }
void PreviewDiskStore::clearAndSuspend() noexcept { state_->clearAndSuspend(); }
void PreviewDiskStore::suspend() noexcept { state_->suspend(); }
bool PreviewDiskStore::setDirectory(const std::filesystem::path &path, bool persistent) {
    return state_->setDirectory(path, persistent);
}
std::string PreviewDiskStore::sessionIdentity() { return state_->sessionIdentity(); }
void PreviewDiskStore::activate(const std::string &identity) noexcept {
    state_->activate(identity);
}
std::optional<nlohmann::json>
PreviewDiskStore::readMetadata(const std::string &identity,
                               const std::string &replacement_identity) {
    return state_->readMetadata(identity, replacement_identity);
}
bool PreviewDiskStore::writeMetadata(const std::string &identity, const nlohmann::json &value) {
    return state_->writeMetadata(identity, value);
}
bool PreviewDiskStore::setMetadata(const std::string &identity, const nlohmann::json &value) {
    return state_->setMetadata(identity, value);
}
bool PreviewDiskStore::write(const std::string &identity, const Preview &preview,
                             const nlohmann::json &metadata) {
    return state_->write(identity, preview, metadata);
}
std::optional<Preview> PreviewDiskStore::read(const std::string &identity, nlohmann::json *metadata,
                                              const std::string &replacement_identity) {
    return state_->read(identity, metadata, replacement_identity);
}
} // namespace dewarper::gui
