#pragma once

#include "preview_cache.hpp"
#include "source_stamp.hpp"
#include "../render_cache.hpp"
#include "../cache_digest.hpp"
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <vector>

namespace dewarper::gui {
class PreviewContext {
  public:
    std::shared_ptr<PreviewDiskStore> disk = std::make_shared<PreviewDiskStore>();

    void clearAndSuspend() noexcept { disk->clearAndSuspend(); }

    bool retirementDue() const noexcept { return disk->retirementDue(); }

    void pruneRetired() noexcept { disk->pruneRetired(); }

    void setImageFormat(CacheImageFormat format) { disk->setImageFormat(format); }

    void transcodeExisting(const PipelineCallbacks &callbacks = {}) {
        disk->transcodeExisting(callbacks);
    }

    void setProject(const std::filesystem::path &path, bool alongside) noexcept {
        try {
            auto directory = path;
            if (alongside && !directory.empty()) {
                directory += "_cache";
                if (disk->setDirectory(directory, true))
                    return;
            }
            if (!disk->setDirectory({}, false))
                disk->suspend();
        } catch (...) {
            disk->suspend();
        }
    }

    PreviewCacheLocation location(const std::shared_ptr<Document> &document, std::size_t page,
                                  const RenderOptions &options, cv::Size maximum,
                                  const PipelineCallbacks &callbacks) {
        if (callbacks.cancelled && callbacks.cancelled())
            throw OperationCancelled();
        auto fingerprint = correctedFromFingerprint(*document);
        if (!fingerprint)
            return {disk, {}};
        verifySource(*document, *fingerprint, callbacks);
        fingerprint = correctedFromFingerprint(*document);
        if (callbacks.cancelled && callbacks.cancelled())
            throw OperationCancelled();
        const auto geometry = identity(document, page);
        const auto size = sourceSize(*document);
        nlohmann::json key = {
            {"preview_format", 2},
            {"renderer", detail::renderCacheVersion()},
            {"models", modelsIdentity()},
            {"source", *fingerprint},
            {"frame", document->source_frame},
            {"page", page},
            {"purpose", "preview"},
            {"size", {size.width, size.height}},
            {"geometry", geometry->digest},
            {"maximum", {maximum.width, maximum.height}},
            {"render",
             {options.width.value_or(0), options.height, options.scale, options.crop,
              options.diagnostic, options.extra_crop_margin, options.quarter_turns,
              options.layer_crops, options.content_handwriting, options.crop_background,
              options.synthesize_paper}}};
        return {disk, key.dump(), [key, geometry] {
                    auto legacy = key;
                    legacy["preview_format"] = 1;
                    legacy["geometry"] = geometry->serialized;
                    return legacy.dump();
                }};
    }

    void keepPlan(const std::shared_ptr<Document> &document, std::size_t page,
                  const RenderOptions &options, const PipelineCallbacks &callbacks) noexcept {
        try {
            if (!document)
                return;
            auto fingerprint = correctedFromFingerprint(*document);
            if (!fingerprint)
                return;
            verifySource(*document, *fingerprint, callbacks);
            fingerprint = correctedFromFingerprint(*document);
            const auto engine = planEngineIdentity();
            if (!fingerprint || engine.empty())
                return;
            const auto plan_identity =
                nlohmann::json{{"purpose", "plan-1"},
                               {"renderer", detail::renderCacheVersion()},
                               {"engine", engine},
                               {"source", *fingerprint},
                               {"frame", document->source_frame},
                               {"page", page},
                               {"geometry", identity(document, page)->digest},
                               {"plan", detail::cacheDigest(detail::planKey(
                                            *document, page, detail::planInputs(options)))}}
                    .dump();
            bool saved_before;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                saved_before = plans_saved_.count(plan_identity) != 0;
            }
            bool from_disk = false;
            const bool kept = restorePlan(*document, page, options, [&] {
                from_disk = true;
                std::optional<std::vector<std::uint8_t>> saved;
                if (const auto metadata = disk->readMetadata(plan_identity))
                    saved = fromHex(metadata->value("plan", std::string()));
                return saved;
            });
            if (!kept || saved_before)
                return;
            if (!from_disk)
                if (const auto plan = savedPlan(*document, page, options))
                    disk->writeMetadata(plan_identity, {{"plan", toHex(*plan)}});
            std::lock_guard<std::mutex> lock(mutex_);
            plans_saved_.insert(plan_identity);
        } catch (...) {
        }
    }

  private:
    static std::string toHex(const std::vector<std::uint8_t> &bytes) {
        constexpr char digits[] = "0123456789abcdef";
        std::string text;
        text.reserve(bytes.size() * 2);
        for (const auto byte : bytes) {
            text.push_back(digits[byte >> 4]);
            text.push_back(digits[byte & 15]);
        }
        return text;
    }
    static std::optional<std::vector<std::uint8_t>> fromHex(const std::string &text) {
        const auto digit = [](char c) {
            return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        };
        if (text.empty() || text.size() % 2)
            return std::nullopt;
        std::vector<std::uint8_t> bytes(text.size() / 2);
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            const int high = digit(text[2 * i]), low = digit(text[2 * i + 1]);
            if (high < 0 || low < 0)
                return std::nullopt;
            bytes[i] = static_cast<std::uint8_t>(high << 4 | low);
        }
        return bytes;
    }
    struct SourceStamp {
        std::uintmax_t size;
        std::filesystem::file_time_type modified;
        std::array<std::uint64_t, 4> changed;
        std::string fingerprint;
        bool operator==(const SourceStamp &other) const {
            return std::tie(size, modified, changed, fingerprint) ==
                   std::tie(other.size, other.modified, other.changed, other.fingerprint);
        }
    };
    static SourceStamp sourceStamp(const std::filesystem::path &path,
                                   const std::string &fingerprint) {
        return {std::filesystem::file_size(path), std::filesystem::last_write_time(path),
                sourceChangeStamp(path), fingerprint};
    }
    struct Verification {
        SourceStamp stamp;
        std::condition_variable ready;
        bool complete = false, same_bytes = false;
        std::exception_ptr failure;
    };
    struct Receipt {
        std::string identity;
        nlohmann::json value;
    };
    static Receipt receipt(const std::filesystem::path &path, const SourceStamp &stamp,
                           std::size_t frame, const char *purpose, const char *format) {
        const nlohmann::json key = {{"source", path.generic_u8string()},
                                    {"fingerprint", stamp.fingerprint},
                                    {"frame", frame},
                                    {"page", 0},
                                    {"maximum", {0, 0}},
                                    {"purpose", purpose},
                                    {"size", stamp.size},
                                    {"modified", stamp.modified.time_since_epoch().count()},
                                    {"changed", stamp.changed}};
        auto identity = key.dump();
        nlohmann::json value = {{"format", format}, {"identity", identity}};
        return {std::move(identity), std::move(value)};
    }
    static void requireStamp(const std::filesystem::path &path, const SourceStamp &stamp) {
        if (!(sourceStamp(path, stamp.fingerprint) == stamp))
            throw SourceChanged(Message("source image changed while it was being read"));
    }
    void verifySource(const Document &document, const std::string &expected,
                      const PipelineCallbacks &callbacks) {
        const auto path =
            std::filesystem::weakly_canonical(std::filesystem::absolute(document.source_path));
        readSteadily([&] {
            const auto stamp = sourceStamp(path, expected);
            if (!verifiedBytes(path, stamp, callbacks))
                verifyContent(document, path, stamp, callbacks);
        });
    }
    bool verifiedBytes(const std::filesystem::path &path, const SourceStamp &stamp,
                       const PipelineCallbacks &callbacks) {
        const auto check_cancelled = [&] {
            if (callbacks.cancelled && callbacks.cancelled())
                throw OperationCancelled();
        };
        std::shared_ptr<Verification> verification;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            const auto found = sources_.find(path);
            if (found != sources_.end() && found->second == stamp)
                return true;
            auto &pending = verifications_[path];
            if (pending && pending->stamp == stamp) {
                verification = pending;
                while (!verification->complete) {
                    verification->ready.wait_for(lock, std::chrono::milliseconds(20));
                    lock.unlock();
                    check_cancelled();
                    lock.lock();
                }
                if (verification->failure)
                    std::rethrow_exception(verification->failure);
                return verification->same_bytes;
            }
            verification = std::make_shared<Verification>();
            verification->stamp = stamp;
            pending = verification;
        }
        std::exception_ptr failure;
        bool request_cancelled = false, same_bytes = false;
        try {
            const auto bytes =
                receipt(path, stamp, 0, "source-verification-1", "dewarper-source-verification-1");
            const auto saved = disk->readMetadata(bytes.identity);
            request_cancelled = callbacks.cancelled && callbacks.cancelled();
            requireStamp(path, stamp);
            same_bytes = saved && *saved == bytes.value;
            if (!same_bytes) {
                same_bytes = fileContentsFingerprint(path) == stamp.fingerprint;
                requireStamp(path, stamp);
                if (same_bytes)
                    disk->writeMetadata(bytes.identity, bytes.value);
            }
        } catch (...) {
            failure = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!failure && same_bytes)
                sources_.insert_or_assign(path, stamp);
            verification->failure = failure;
            verification->same_bytes = same_bytes;
            verification->complete = true;
            const auto current = verifications_.find(path);
            if (current != verifications_.end() && current->second == verification)
                verifications_.erase(current);
        }
        verification->ready.notify_all();
        if (failure)
            std::rethrow_exception(failure);
        if (request_cancelled)
            throw OperationCancelled();
        check_cancelled();
        return same_bytes;
    }
    void verifyContent(const Document &document, const std::filesystem::path &path,
                       const SourceStamp &stamp, const PipelineCallbacks &callbacks) {
        const std::pair<std::filesystem::path, std::size_t> place{path, document.source_frame};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto found = contents_.find(place);
            if (found != contents_.end() && found->second == stamp)
                return;
        }
        const auto content =
            receipt(path, stamp, document.source_frame, "source-content-verification-1",
                    "dewarper-source-content-verification-1");
        const auto saved = disk->readMetadata(content.identity);
        requireStamp(path, stamp);
        if (!saved || *saved != content.value) {
            verifyCorrectedSource(document);
            requireStamp(path, stamp);
            disk->writeMetadata(content.identity, content.value);
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            contents_.insert_or_assign(place, stamp);
        }
        if (callbacks.cancelled && callbacks.cancelled())
            throw OperationCancelled();
    }
    struct GeometryIdentity {
        detail::RenderIdentity geometry;
        bool custom_active;
        std::optional<std::array<double, 4>> custom;
        std::string serialized, digest;
    };
    std::shared_ptr<const GeometryIdentity> identity(const std::shared_ptr<Document> &document,
                                                     std::size_t page) {
        auto key = detail::renderIdentity(*document, page);
        const auto &fit = document->pages.at(page);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto entry = identities_.begin(); entry != identities_.end(); ++entry)
                if ((*entry)->geometry == key &&
                    (*entry)->custom_active == fit.custom_crop_active &&
                    (*entry)->custom == fit.custom_crop) {
                    auto result = *entry;
                    identities_.erase(entry);
                    identities_.push_back(result);
                    return result;
                }
        }
        std::string bytes;
        bytes.reserve(key.geometry.size() * 2);
        constexpr char hex[] = "0123456789abcdef";
        for (const unsigned char byte : key.geometry) {
            bytes.push_back(hex[byte >> 4]);
            bytes.push_back(hex[byte & 15]);
        }
        auto serialized =
            nlohmann::json::array({bytes, key.assessment, key.diagnostics, fit.custom_crop_active});
        serialized.push_back(fit.custom_crop ? nlohmann::json(*fit.custom_crop) : nlohmann::json());
        auto result = std::make_shared<GeometryIdentity>(GeometryIdentity{
            std::move(key), fit.custom_crop_active, fit.custom_crop, serialized.dump(), {}});
        result->digest = detail::cacheDigest(result->serialized);
        constexpr std::size_t budget = 8u << 20;
        const auto retained = [](const GeometryIdentity &value) {
            return value.geometry.geometry.size() + 3 * value.serialized.size();
        };
        const auto bytes_retained = retained(*result);
        if (bytes_retained <= budget) {
            std::lock_guard<std::mutex> lock(mutex_);
            std::size_t total = bytes_retained;
            for (const auto &entry : identities_)
                total += retained(*entry);
            while (!identities_.empty() && (total > budget || identities_.size() >= 4)) {
                total -= retained(*identities_.front());
                identities_.erase(identities_.begin());
            }
            identities_.push_back(result);
        }
        return result;
    }
    std::mutex mutex_;
    std::vector<std::shared_ptr<const GeometryIdentity>> identities_;
    std::set<std::string> plans_saved_;
    std::map<std::filesystem::path, SourceStamp> sources_;
    std::map<std::pair<std::filesystem::path, std::size_t>, SourceStamp> contents_;
    std::map<std::filesystem::path, std::shared_ptr<Verification>> verifications_;
};
} // namespace dewarper::gui
