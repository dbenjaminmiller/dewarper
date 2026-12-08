#pragma once
#include "dewarper/pipeline.hpp"
#include "../cache_memory.hpp"
#include "preview_disk_store.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace dewarper::gui {
inline const cv::Size kDisplayedPreviewSize{2200, 2400};
inline bool displaySized(const Preview &preview) {
    const auto output = preview.output_size;
    if (preview.bgr.empty() || output.empty())
        return false;
    const double ratio = std::min({1., double(kDisplayedPreviewSize.width) / output.width,
                                   double(kDisplayedPreviewSize.height) / output.height});
    return std::abs(preview.bgr.cols - output.width * ratio) <= 1. &&
           std::abs(preview.bgr.rows - output.height * ratio) <= 1.;
}
inline bool sameRendering(const RenderOptions &a, const RenderOptions &b) {
    const auto synthesized = [](const RenderOptions &v) {
        return v.crop_background == "paper" && v.synthesize_paper;
    };
    return std::tie(a.width, a.height, a.scale, a.crop, a.diagnostic, a.extra_crop_margin,
                    a.quarter_turns, a.layer_crops, a.content_handwriting, a.crop_background) ==
               std::tie(b.width, b.height, b.scale, b.crop, b.diagnostic, b.extra_crop_margin,
                        b.quarter_turns, b.layer_crops, b.content_handwriting, b.crop_background) &&
           synthesized(a) == synthesized(b);
}
inline cv::Mat shownPixels(const Preview &preview, double square = 8, cv::Point2d offset = {0, 0}) {
    if (preview.alpha.empty())
        return preview.bgr;
    cv::Mat shown(preview.bgr.size(), CV_8UC3);
    std::vector<int> columns(shown.cols);
    for (int x = 0; x < shown.cols; ++x)
        columns[x] = static_cast<int>(std::floor((x + offset.x) / square)) & 1;
    for (int y = 0; y < shown.rows; ++y) {
        const auto *pixel = preview.bgr.ptr<cv::Vec3b>(y);
        const auto *alpha = preview.alpha.ptr<std::uint8_t>(y);
        auto *out = shown.ptr<cv::Vec3b>(y);
        const int row = static_cast<int>(std::floor((y + offset.y) / square)) & 1;
        for (int x = 0; x < shown.cols; ++x) {
            const int behind = columns[x] != row ? 204 : 255, a = alpha[x];
            for (int c = 0; c < 3; ++c)
                out[x][c] =
                    static_cast<std::uint8_t>((pixel[x][c] * a + behind * (255 - a) + 127) / 255);
        }
    }
    return shown;
}
inline cv::Mat displayRgb(const Preview &preview, double square = 8, cv::Point2d offset = {0, 0}) {
    cv::Mat rgb;
    if (!preview.bgr.empty())
        cv::cvtColor(shownPixels(preview, square, offset), rgb, cv::COLOR_BGR2RGB);
    return rgb;
}
struct PreviewCacheLocation {
    std::shared_ptr<PreviewDiskStore> store;
    std::string identity;
    std::function<std::string()> legacy_identity;

    std::string legacyIdentity() const {
        return legacy_identity ? legacy_identity() : std::string{};
    }
    template <typename Change> PreviewCacheLocation mapped(Change change) const {
        const auto apply = [change](const std::string &value) {
            return value.empty() ? value : change(value);
        };
        auto result = *this;
        result.identity = apply(identity);
        if (legacy_identity)
            result.legacy_identity = [previous = legacy_identity, apply] {
                return apply(previous());
            };
        return result;
    }
    PreviewCacheLocation withPurpose(const std::string &purpose) const {
        return mapped([purpose](const std::string &value) {
            auto key = nlohmann::json::parse(value);
            key["purpose"] = purpose;
            return key.dump();
        });
    }
    PreviewCacheLocation region(cv::Rect bounds, double density) const {
        return mapped([bounds, density](const std::string &value) {
            return nlohmann::json::array(
                       {value, "region", bounds.x, bounds.y, bounds.width, bounds.height, density})
                .dump();
        });
    }
    bool needsSourceRender() const {
        if (!store)
            return false;
        if (const auto current = store->sourceRefreshStatus(identity))
            return *current;
        return legacy_identity && store->needsSourceRender(legacyIdentity());
    }
    std::optional<Preview> read(nlohmann::json *metadata = nullptr) const {
        if (!store || identity.empty())
            return std::nullopt;
        if (auto result = store->read(identity, metadata))
            return result;
        return legacy_identity ? store->read(legacyIdentity(), metadata, identity)
                               : std::optional<Preview>{};
    }
    std::optional<nlohmann::json> readMetadata() const {
        if (!store || identity.empty())
            return std::nullopt;
        if (auto result = store->readMetadata(identity))
            return result;
        return legacy_identity ? store->readMetadata(legacyIdentity(), identity)
                               : std::optional<nlohmann::json>{};
    }
};

struct PreviewSource {
    std::shared_ptr<Document> document;
    std::size_t page = 0;
    RenderOptions options;
    std::function<PreviewCacheLocation(const PipelineCallbacks &)> detail_cache_location;
    std::weak_ptr<const Document> shows;
};

struct PreparedPreview : Preview {
    std::optional<PreviewSource> source;
    cv::Mat rgb;
    PreparedPreview() = default;
    PreparedPreview(Preview preview, std::optional<PreviewSource> owner = {}, cv::Mat display = {})
        : Preview(std::move(preview)), source(std::move(owner)), rgb(std::move(display)) {}
};

struct PreviewCacheOptions {
    std::size_t memory_bytes = 64u * 1024 * 1024;
    std::size_t disk_bytes = std::size_t(4) << 30;
    std::filesystem::path temporary_directory;
};

class PreviewCache {
  public:
    using Render = std::function<Preview(const Document &, std::size_t, const RenderOptions &,
                                         cv::Size, const PipelineCallbacks &)>;
    explicit PreviewCache(Render render = renderPreview, PreviewCacheOptions options = {})
        : state_(std::make_shared<State>(options)), render_(std::move(render)) {
        const std::weak_ptr<State> weak = state_;
        state_->residency = detail::CacheResidency::track([weak] {
            const auto state = weak.lock();
            if (!state)
                return false;
            std::unique_lock<std::mutex> lock(state->mutex, std::try_to_lock);
            if (!lock)
                return false;
            std::size_t bytes = 0;
            for (auto &entry : state->entries) {
                entry.releasePixels();
                bytes += entry.bytes();
            }
            state->residency->setBytes(bytes);
            return true;
        });
    }
    PreparedPreview render(const std::shared_ptr<Document> &document, std::size_t page,
                           const RenderOptions &options, cv::Size maximum,
                           const PipelineCallbacks &callbacks, PreviewCacheLocation location = {},
                           const nlohmann::json &metadata = nullptr, bool refresh_source = false) {
        checkCancelled(callbacks);
        if (!location.store)
            location.store = state_->disk;
        Request request{document, page, options, maximum, std::move(location)};
        request.refresh_source = refresh_source;
        request.interactive = callbacks.interactive;
        const bool refresh_cached = refresh_source && request.location.needsSourceRender();
        auto subscriber = std::make_shared<std::atomic<bool>>(false);
        auto disk_identity = request.location.identity;
        std::optional<PreparedPreview> cached;
        std::shared_ptr<Flight> flight;
        bool producer = false;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            cached = lookUpLocked(request, refresh_cached, disk_identity);
            if (!cached)
                std::tie(flight, producer) = joinFlightLocked(request, subscriber);
            state_->residency->touch();
        }
        if (cached) {
            request.location.store->activate(disk_identity);
            if (!metadata.is_null())
                request.location.store->setMetadata(disk_identity, metadata);
            reportWarnings(*cached, callbacks);
            checkCancelled(callbacks);
            return *cached;
        }
        if (producer)
            produce(flight, subscriber, disk_identity, metadata, callbacks);
        return awaitFlight(flight, subscriber, producer, callbacks);
    }

    void forgetGoneDocuments() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        auto &entries = state_->entries;
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [](const Entry &entry) { return entry.document.expired(); }),
                      entries.end());
        std::size_t bytes = 0;
        for (const auto &entry : entries)
            bytes += entry.bytes();
        state_->residency->setBytes(bytes);
    }

  private:
    struct Request {
        std::shared_ptr<Document> document;
        std::size_t page = 0;
        RenderOptions options;
        cv::Size maximum;
        PreviewCacheLocation location;
        bool refresh_source = false, interactive = false;
    };
    struct Entry {
        std::weak_ptr<Document> document;
        std::size_t page;
        RenderOptions options;
        cv::Size maximum;
        Preview preview;
        cv::Mat rgb;
        std::weak_ptr<PreviewDiskStore> store;
        std::string identity;
        std::uint64_t accessed;
        bool persistent_identity;
        std::size_t metadata_bytes = 0;
        bool matches(const Request &request) const {
            return document.lock() == request.document && page == request.page &&
                   maximum == request.maximum && sameRendering(options, request.options) &&
                   store.lock() == request.location.store &&
                   (request.location.identity.empty() || identity == request.location.identity);
        }
        std::size_t pixelBytes() const {
            return preview.bgr.total() * preview.bgr.elemSize() +
                   preview.alpha.total() * preview.alpha.elemSize() + rgb.total() * rgb.elemSize();
        }
        std::size_t bytes() const { return metadata_bytes + pixelBytes(); }
        std::size_t metadataBytes() const {
            std::size_t bytes = sizeof(Entry) + identity.size() + options.crop.size() +
                                options.crop_background.size() + preview.canvas.crop.dump().size() +
                                preview.canvas.crop_failure_code.size();
            for (const auto *warnings : {&preview.warnings, &preview.canvas.warnings}) {
                bytes += warnings->capacity() * sizeof(Message);
                for (const auto &warning : *warnings)
                    bytes +=
                        warning.english().size() + warning.text().size() + warning.subject().size();
            }
            return bytes;
        }
        void releasePixels() {
            preview.bgr.release();
            preview.alpha.release();
            rgb.release();
        }
    };
    struct Flight {
        explicit Flight(Request request) : request(std::move(request)) {}
        Request request;
        std::mutex mutex;
        std::condition_variable ready;
        std::vector<std::weak_ptr<std::atomic<bool>>> subscribers;
        bool accepting = true, done = false;
        PreparedPreview preview;
        std::exception_ptr error;
        bool serves(const Request &other) const {
            return request.document == other.document && request.page == other.page &&
                   request.maximum == other.maximum &&
                   sameRendering(request.options, other.options) &&
                   request.location.store == other.location.store &&
                   request.location.identity == other.location.identity &&
                   request.refresh_source == other.refresh_source &&
                   (!other.interactive || request.interactive);
        }
    };
    struct State {
        explicit State(const PreviewCacheOptions &options)
            : disk(std::make_shared<PreviewDiskStore>(options.disk_bytes,
                                                      options.temporary_directory)),
              memory_bytes(options.memory_bytes) {}
        std::mutex mutex;
        std::vector<Entry> entries;
        std::vector<std::shared_ptr<Flight>> flights;
        std::shared_ptr<detail::CacheResidency> residency;
        std::shared_ptr<PreviewDiskStore> disk;
        std::size_t memory_bytes;
        std::uint64_t clock = 0;
    };
    static void checkCancelled(const PipelineCallbacks &callbacks) {
        if (callbacks.cancelled && callbacks.cancelled())
            throw OperationCancelled();
    }
    static void reportWarnings(const Preview &preview, const PipelineCallbacks &callbacks) {
        if (callbacks.warning)
            for (const auto &warning : preview.warnings)
                callbacks.warning(warning);
    }
    std::optional<PreparedPreview> lookUpLocked(const Request &request, bool refresh,
                                                std::string &disk_identity) {
        for (auto &entry : state_->entries)
            if (entry.matches(request)) {
                entry.accessed = ++state_->clock;
                disk_identity = entry.identity;
                if (refresh || entry.preview.bgr.empty())
                    return std::nullopt;
                return PreparedPreview{
                    entry.preview, PreviewSource{request.document, request.page, request.options},
                    entry.rgb};
            }
        return std::nullopt;
    }
    std::pair<std::shared_ptr<Flight>, bool>
    joinFlightLocked(const Request &request, const std::shared_ptr<std::atomic<bool>> &subscriber) {
        for (const auto &pending : state_->flights) {
            if (!pending->serves(request))
                continue;
            std::lock_guard<std::mutex> flight_lock(pending->mutex);
            if (pending->accepting) {
                pending->subscribers.push_back(subscriber);
                return {pending, false};
            }
        }
        auto flight = std::make_shared<Flight>(request);
        flight->subscribers.push_back(subscriber);
        state_->flights.push_back(flight);
        return {flight, true};
    }
    void produce(const std::shared_ptr<Flight> &flight,
                 const std::shared_ptr<std::atomic<bool>> &subscriber, std::string disk_identity,
                 const nlohmann::json &metadata, const PipelineCallbacks &callbacks) {
        const auto &request = flight->request;
        try {
            auto shared_callbacks = callbacks;
            shared_callbacks.cancelled = [flight, subscriber, &callbacks] {
                if (callbacks.cancelled && callbacks.cancelled())
                    subscriber->store(true);
                std::lock_guard<std::mutex> lock(flight->mutex);
                for (const auto &weak : flight->subscribers)
                    if (const auto active = weak.lock(); active && !active->load())
                        return false;
                flight->accepting = false;
                return true;
            };
            const PreviewSource source{request.document, request.page, request.options};
            PreparedPreview preview;
            bool restored = false;
            if (!disk_identity.empty()) {
                auto disk_location = request.location;
                disk_location.identity = disk_identity;
                if (auto stored = disk_location.read()) {
                    if (!request.refresh_source || !disk_location.needsSourceRender()) {
                        preview = PreparedPreview{std::move(*stored), source};
                        restored = true;
                    }
                }
                checkCancelled(shared_callbacks);
            }
            if (!restored)
                preview = PreparedPreview{render_(*request.document, request.page, request.options,
                                                  request.maximum, shared_callbacks),
                                          source};
            preview.canvas.page_mask.release();
            preview.rgb = displayRgb(preview);
            checkCancelled(shared_callbacks);
            const auto &store = request.location.store;
            if (disk_identity.empty())
                disk_identity = store->sessionIdentity();
            if (!restored)
                store->write(disk_identity, preview, metadata);
            else if (!metadata.is_null())
                store->setMetadata(disk_identity, metadata);
            checkCancelled(shared_callbacks);
            {
                std::lock_guard<std::mutex> lock(state_->mutex);
                auto &entries = state_->entries;
                entries.erase(std::remove_if(entries.begin(), entries.end(),
                                             [&](const Entry &entry) {
                                                 return entry.document.expired() ||
                                                        entry.matches(request);
                                             }),
                              entries.end());
                entries.push_back({request.document, request.page, request.options, request.maximum,
                                   preview, preview.rgb, store, disk_identity, ++state_->clock,
                                   !request.location.identity.empty()});
                entries.back().metadata_bytes = entries.back().metadataBytes();
                trimMemory();
            }
            if (restored)
                reportWarnings(preview, callbacks);
            {
                std::lock_guard<std::mutex> lock(flight->mutex);
                flight->preview = std::move(preview);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(flight->mutex);
            flight->error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(flight->mutex);
            flight->done = true;
            flight->accepting = false;
        }
        flight->ready.notify_all();
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            auto &flights = state_->flights;
            flights.erase(std::remove(flights.begin(), flights.end(), flight), flights.end());
        }
        detail::CacheMemory::instance().trim();
    }
    static PreparedPreview awaitFlight(const std::shared_ptr<Flight> &flight,
                                       const std::shared_ptr<std::atomic<bool>> &subscriber,
                                       bool producer, const PipelineCallbacks &callbacks) {
        std::unique_lock<std::mutex> lock(flight->mutex);
        while (!flight->done) {
            lock.unlock();
            if (callbacks.cancelled && callbacks.cancelled()) {
                subscriber->store(true);
                throw OperationCancelled();
            }
            lock.lock();
            flight->ready.wait_for(lock, std::chrono::milliseconds(20),
                                   [&] { return flight->done; });
        }
        const auto error = flight->error;
        auto preview = flight->preview;
        lock.unlock();
        checkCancelled(callbacks);
        if (error)
            std::rethrow_exception(error);
        if (!producer)
            reportWarnings(preview, callbacks);
        return preview;
    }
    void trimMemory() {
        auto &entries = state_->entries;
        std::size_t bytes = 0;
        for (const auto &entry : entries)
            bytes += entry.bytes();
        std::sort(entries.begin(), entries.end(),
                  [](const auto &a, const auto &b) { return a.accessed < b.accessed; });
        for (auto &entry : entries) {
            if (bytes <= state_->memory_bytes)
                break;
            bytes -= entry.pixelBytes();
            entry.releasePixels();
        }
        const auto index_limit = std::max(state_->memory_bytes, std::size_t(64 * 1024));
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [&](const Entry &entry) {
                                         if (bytes <= state_->memory_bytes ||
                                             (!entry.persistent_identity && bytes <= index_limit))
                                             return false;
                                         bytes -= entry.bytes();
                                         return true;
                                     }),
                      entries.end());
        state_->residency->setBytes(bytes);
        state_->residency->touch();
    }
    std::shared_ptr<State> state_;
    Render render_;
};
} // namespace dewarper::gui
