#include "../src/gui/preview_cache.hpp"
#include "../src/gui/cache_directory.hpp"
#include "../src/gui/preview_thumbnail.hpp"
#include "../src/gui/page_editing.hpp"
#include <array>
#include <future>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#ifndef _WIN32
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace dewarper::gui {
struct CacheDirectoryTestAccess {
    static long references(const CacheDirectory &directory) { return directory.state_.use_count(); }
};
} // namespace dewarper::gui

using namespace dewarper;
using namespace dewarper::gui;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
void waitFor(const std::function<bool()> &ready) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ready()) {
        if (std::chrono::steady_clock::now() > until)
            throw std::runtime_error("test gate timed out");
        std::this_thread::yield();
    }
}
bool cancelled(std::future<PreparedPreview> &result) {
    try {
        (void)result.get();
        return false;
    } catch (const OperationCancelled &) {
        return true;
    }
}
void sharedRender(bool cancel_producer, bool interactive_producer = false,
                  bool interactive_follower = false) {
    std::atomic<int> renders{0}, follower_checks{0};
    std::atomic<bool> producer_cancel{false}, follower_cancel{false}, release{false};
    auto document = std::make_shared<Document>();
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &callbacks) {
        ++renders;
        waitFor([&] { return release.load(); });
        if (callbacks.cancelled())
            throw OperationCancelled();
        Preview p;
        p.bgr = cv::Mat(2, 3, CV_8UC3, cv::Scalar(30, 20, 10));
        p.output_size = p.bgr.size();
        p.warnings = {Message::verbatim("same warning")};
        return p;
    });
    PipelineCallbacks first, second;
    first.interactive = interactive_producer;
    second.interactive = interactive_follower;
    first.cancelled = [&] { return producer_cancel.load(); };
    second.cancelled = [&] {
        ++follower_checks;
        return follower_cancel.load();
    };
    auto leader = std::async(std::launch::async,
                             [&] { return cache.render(document, 0, {}, {20, 20}, first); });
    waitFor([&] { return renders.load() == 1; });
    auto follower = std::async(std::launch::async,
                               [&] { return cache.render(document, 0, {}, {20, 20}, second); });
    waitFor([&] { return follower_checks.load() >= 2; });
    if (cancel_producer)
        producer_cancel = true;
    else
        follower_cancel = true;
    if (!cancel_producer)
        require(cancelled(follower), "subscriber cancellation waited for renderer");
    release = true;
    PreparedPreview kept;
    if (cancel_producer) {
        require(cancelled(leader), "producer caller ignored its own cancellation");
        kept = follower.get();
    } else
        kept = leader.get();
    require(renders == 1 && !kept.bgr.empty(),
            "one cancelled caller stopped or duplicated shared work");
    int warnings = 0;
    PipelineCallbacks cached;
    cached.warning = [&](const auto &) { ++warnings; };
    (void)cache.render(document, 0, {}, {20, 20}, cached);
    require(renders == 1 && warnings == 1, "cache hit did not reuse render and replay warning");
    require(kept.rgb.at<cv::Vec3b>(0, 0) == cv::Vec3b(10, 20, 30),
            "worker display conversion changed RGB order");
    RenderOptions changed;
    changed.content_handwriting = true;
    (void)cache.render(document, 0, changed, {20, 20}, {});
    require(renders == 2, "different content-handwriting identity reused stale pixels");
}
void goneDocuments() {
    std::atomic<int> renders{0};
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &) {
        ++renders;
        Preview preview;
        preview.bgr = cv::Mat(4, 6, CV_8UC3, cv::Scalar(30, 20, 10));
        preview.output_size = preview.bgr.size();
        return preview;
    });
    auto open = std::make_shared<Document>(), closed = std::make_shared<Document>();
    (void)cache.render(open, 0, {}, {20, 20}, {});
    const cv::Mat pixels = cache.render(closed, 0, {}, {20, 20}, {}).bgr;
    const auto references = [&] { return pixels.u->refcount; };
    require(renders == 2 && references() == 2, "the cache did not keep the renders");
    cache.forgetGoneDocuments();
    require(references() == 2, "the cache let go of the render of a document still open");
    closed.reset();
    cache.forgetGoneDocuments();
    require(references() == 1, "the cache kept the render of a document gone");
    (void)cache.render(open, 0, {}, {20, 20}, {});
    require(renders == 2, "the cache rendered a document still open again");
}
void foregroundFlight() {
    std::atomic<int> renders{0};
    std::atomic<bool> background_started{false}, release_background{false};
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &callbacks) {
        ++renders;
        if (!callbacks.interactive) {
            background_started = true;
            waitFor([&] { return release_background.load(); });
        }
        Preview preview;
        preview.bgr = cv::Mat(2, 3, CV_8UC3, cv::Scalar(30, 20, 10));
        preview.output_size = preview.bgr.size();
        return preview;
    });
    auto document = std::make_shared<Document>();
    auto background =
        std::async(std::launch::async, [&] { return cache.render(document, 0, {}, {20, 20}, {}); });
    waitFor([&] { return background_started.load(); });
    PipelineCallbacks callbacks;
    callbacks.interactive = true;
    auto foreground = std::async(
        std::launch::async, [&] { return cache.render(document, 0, {}, {20, 20}, callbacks); });
    const bool independent =
        foreground.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    release_background = true;
    const auto displayed = foreground.get();
    const auto optional = background.get();
    require(independent && renders == 2, "foreground display joined a blocked background render");
    require(!displayed.bgr.empty() && cv::norm(displayed.bgr, optional.bgr, cv::NORM_INF) == 0,
            "independent foreground render changed the published pixels");
}
void allCancelled() {
    std::atomic<int> started{0};
    std::atomic<bool> stop{false};
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &callbacks) -> Preview {
        ++started;
        waitFor([&] { return callbacks.cancelled(); });
        throw OperationCancelled();
    });
    auto document = std::make_shared<Document>();
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&] { return stop.load(); };
    auto call = std::async(std::launch::async,
                           [&] { return cache.render(document, 0, {}, {20, 20}, callbacks); });
    waitFor([&] { return started.load() == 1; });
    stop = true;
    require(cancelled(call), "all-cancelled request did not stop renderer");
}
void explicitSourceOwnership() {
    auto &memory = detail::CacheMemory::instance();
    struct RestoreBudget {
        std::size_t budget;
        ~RestoreBudget() { detail::CacheMemory::instance().setBudget(budget); }
    } restore{memory.budget()};
    std::array<unsigned char, 18> pixels{};
    int renders = 0;
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &) {
        ++renders;
        Preview p;
        p.bgr = cv::Mat(2, 3, CV_8UC3, pixels.data());
        p.output_size = p.bgr.size();
        return p;
    });
    auto first = std::make_shared<Document>(), second = std::make_shared<Document>();
    const auto a = cache.render(first, 0, {}, {20, 20}, {});
    memory.setBudget(0);
    const auto b = cache.render(second, 1, {}, {20, 20}, {});
    const PreparedPreview source{static_cast<const Preview &>(a)};
    require(a.bgr.data == b.bgr.data && b.bgr.data == source.bgr.data,
            "shared-address fixture did not reuse one buffer");
    require(a.source && a.source->document == first && a.source->page == 0 && b.source &&
                b.source->document == second && b.source->page == 1,
            "eviction or reused pixels changed a published preview's source");
    require(!source.source, "source photograph inherited a stale rendered-page owner");
    (void)cache.render(first, 0, {}, {20, 20}, {});
    require(renders == 2, "disk cache did not survive decoded-memory eviction");
    std::weak_ptr<Document> retained = first;
    first.reset();
    require(!retained.expired() && a.source->document == retained.lock(),
            "published preview did not retain its detail source");
}
void transparentPixels() {
    Preview p;
    p.bgr = cv::Mat(1, 3, CV_8UC3, cv::Scalar(11, 22, 33));
    p.alpha = cv::Mat(1, 3, CV_8U);
    p.alpha.at<unsigned char>(0, 0) = 0;
    p.alpha.at<unsigned char>(0, 1) = 128;
    p.alpha.at<unsigned char>(0, 2) = 255;
    const auto rgb = displayRgb(p, 1);
    require(rgb.at<cv::Vec3b>(0, 0) == cv::Vec3b(255, 255, 255),
            "transparent checkerboard changed");
    require(rgb.at<cv::Vec3b>(0, 2) == cv::Vec3b(33, 22, 11), "opaque display changed");
    for (int c = 0; c < 3; ++c)
        require(rgb.at<cv::Vec3b>(0, 1)[c] ==
                    (cv::Vec3b(33, 22, 11)[c] * 128 + 204 * 127 + 127) / 255,
                "partial-alpha rounding changed");
}

void editableGeometry() {
    Document document;
    document.image.bgr = cv::Mat(6, 4, CV_8UC3, cv::Scalar::all(240));
    document.pages.emplace_back();
    require(pageHasEditableGeometry(document, 0, {}), "ordinary page was not editable");
    RenderOptions diagnostic;
    diagnostic.diagnostic = true;
    require(!pageHasEditableGeometry(document, 0, diagnostic), "diagnostic page was editable");
    require(!pageHasEditableCrop(document, 0, diagnostic), "diagnostic page had a crop editor");
    auto &diagnostics = document.pages[0].model.diagnostics;
    diagnostics = {{"mode", "passthrough"}, {"reason", "blank"}};
    require(!pageHasEditableGeometry(document, 0, {}), "blank page acquired editing geometry");
    require(pageHasEditableCrop(document, 0, {}), "blank page lost its crop editor");
    diagnostics = {{"mode", "passthrough"}, {"content_assessment", {{"reason", "blank"}}}};
    require(!pageHasEditableGeometry(document, 0, {}),
            "blank assessment acquired editing geometry");
    diagnostics = {{"mode", "passthrough"}};
    document.assessment = {{"reason", "blank"}};
    require(!pageHasEditableGeometry(document, 0, {}), "blank source acquired editing geometry");
    document.pages.emplace_back();
    require(pageHasEditableGeometry(document, 0, {}), "spread inherited whole-image blank state");
    for (const auto size : {cv::Size(1, 1), cv::Size(1, 8), cv::Size(8, 1)}) {
        document.image.bgr = cv::Mat(size, CV_8UC3, cv::Scalar::all(240));
        require(!pageHasEditableGeometry(document, 0, {}),
                "degenerate source acquired editing geometry");
        require(!pageHasEditableCrop(document, 0, {}),
                "degenerate source acquired a zero-area crop editor");
    }
}

void derivedThumbnails() {
    PreparedPreview source;
    source.bgr = cv::Mat(31, 17, CV_8UC3, cv::Scalar(10, 20, 30));
    source.output_size = {170, 310};
    source.warnings = {Message::verbatim("kept warning")};
    source.canvas.origin = {1.25, -3.5};
    source.canvas.ppu = 2.5;
    source.canvas.yppu = 4.25;
    source.canvas.crop_footprint = cv::Rect2d{1., 2., 3., 4.};
    source.source = PreviewSource{std::make_shared<Document>(), 1, {}};
    const auto page_point = [](const Canvas &canvas, cv::Point2d point) {
        const auto size = canvas.unrotated_size;
        if (canvas.quarter_turns == 1)
            point = {size.width - 1. - point.y, point.x};
        else if (canvas.quarter_turns == 2)
            point = {size.width - 1. - point.x, size.height - 1. - point.y};
        else if (canvas.quarter_turns == 3)
            point = {point.y, size.height - 1. - point.x};
        return canvas.origin + cv::Point2d(point.x / canvas.ppu, point.y / canvas.yppu);
    };
    for (int turns = 0; turns < 4; ++turns) {
        source.canvas.quarter_turns = turns;
        source.canvas.size = source.bgr.size();
        source.canvas.unrotated_size = turns % 2 ? cv::Size(31, 17) : source.bgr.size();
        const auto thumbnail = resizedPreview(source, {5, 7});
        require(thumbnail.bgr.size() == cv::Size(4, 7) &&
                    thumbnail.canvas.size == thumbnail.bgr.size() &&
                    thumbnail.output_size == source.output_size &&
                    thumbnail.canvas.crop_footprint == source.canvas.crop_footprint &&
                    thumbnail.warnings == source.warnings && thumbnail.source &&
                    thumbnail.source->document == source.source->document &&
                    thumbnail.source->page == 1,
                "derived thumbnail lost output dimensions, crop, warnings, or source");
        for (const cv::Point2d point :
             {cv::Point2d(0., 0.), cv::Point2d(3., 6.), cv::Point2d(1.25, 2.75)}) {
            const cv::Point2d sampled{(point.x + .5) * source.bgr.cols / thumbnail.bgr.cols - .5,
                                      (point.y + .5) * source.bgr.rows / thumbnail.bgr.rows - .5};
            require(cv::norm(page_point(thumbnail.canvas, point) -
                             page_point(source.canvas, sampled)) < 1e-12,
                    "derived thumbnail shifted rotated or rounded canvas coordinates");
        }
        require(thumbnail.alpha.empty() &&
                    cv::norm(thumbnail.rgb, displayRgb(thumbnail), cv::NORM_INF) == 0,
                "opaque thumbnail display pixels are inconsistent");
    }
    PreparedPreview transparent;
    transparent.bgr = cv::Mat(1, 2, CV_8UC3);
    transparent.bgr.at<cv::Vec3b>(0, 0) = {0, 200, 0};
    transparent.bgr.at<cv::Vec3b>(0, 1) = {0, 0, 255};
    transparent.alpha = cv::Mat(1, 2, CV_8U);
    transparent.alpha.at<std::uint8_t>(0, 0) = 255;
    transparent.alpha.at<std::uint8_t>(0, 1) = 0;
    transparent.canvas.size = transparent.bgr.size();
    transparent.output_size = {200, 100};
    const auto mixed = resizedPreview(transparent, {1, 1});
    require(mixed.bgr.at<cv::Vec3b>(0, 0) == cv::Vec3b(0, 200, 0) &&
                mixed.alpha.at<std::uint8_t>(0, 0) == 128 &&
                cv::norm(mixed.rgb, displayRgb(mixed), cv::NORM_INF) == 0,
            "transparent colour contaminated thumbnail edges");
    require(transparent.bgr.at<cv::Vec3b>(0, 1) == cv::Vec3b(0, 0, 255) &&
                transparent.alpha.at<std::uint8_t>(0, 0) == 255,
            "thumbnail generation modified the full preview");
    const auto unchanged = resizedPreview(transparent, {20, 20});
    require(unchanged.bgr.data == transparent.bgr.data &&
                unchanged.alpha.data == transparent.alpha.data && !unchanged.rgb.empty(),
            "thumbnail generation enlarged or discarded an already small preview");
    PreparedPreview thin;
    thin.bgr = cv::Mat(1000, 1, CV_8UC3, cv::Scalar::all(20));
    thin.canvas.size = thin.bgr.size();
    require(resizedPreview(thin, {240, 320}).bgr.size() == cv::Size(1, 320),
            "thin derived thumbnail lost its one-pixel minimum");
}

struct TemporaryDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("dewarper-preview-check-" + std::to_string(std::random_device{}()));
    TemporaryDirectory() { std::filesystem::create_directory(path); }
    ~TemporaryDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

void diskReuse() {
    TemporaryDirectory directory;
    int renders = 0;
    cv::Mat mask(20, 30, CV_8U, cv::Scalar(255));
    auto document = std::make_shared<Document>();
    {
        PreviewCacheOptions limits;
        limits.memory_bytes = 0;
        limits.temporary_directory = directory.path;
        PreviewCache cache(
            [&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                const PipelineCallbacks &) {
                ++renders;
                Preview preview;
                preview.bgr = cv::Mat(5, 7, CV_8UC3, cv::Scalar(19, 38, 57));
                preview.alpha = cv::Mat(5, 7, CV_8U, cv::Scalar(128));
                preview.canvas.size = preview.bgr.size();
                preview.canvas.origin = {1.25, -2.5};
                preview.canvas.page_mask = mask;
                preview.canvas.crop = {{"test", 7}};
                preview.output_size = {70, 50};
                preview.warnings = {Message::verbatim("retained warning")};
                return preview;
            },
            limits);
        const auto first = cache.render(document, 0, {}, {20, 20}, {});
        require(first.canvas.page_mask.empty() && mask.u->refcount == 1,
                "published preview retained an unused analysis mask");
        int warnings = 0;
        PipelineCallbacks callbacks;
        callbacks.warning = [&](const auto &) { ++warnings; };
        const auto restored = cache.render(document, 0, {}, {20, 20}, callbacks);
        require(renders == 1 && warnings == 1, "disk hit rendered again or lost warnings");
        require(cv::norm(first.bgr, restored.bgr, cv::NORM_INF) == 0 &&
                    cv::norm(first.alpha, restored.alpha, cv::NORM_INF) == 0 &&
                    cv::norm(first.rgb, restored.rgb, cv::NORM_INF) == 0,
                "disk round trip changed pixels");
        require(restored.canvas.origin == first.canvas.origin &&
                    restored.canvas.crop == first.canvas.crop &&
                    restored.output_size == first.output_size && restored.source &&
                    restored.source->document == document,
                "disk round trip changed placement or source identity");
        PipelineCallbacks stopped;
        stopped.cancelled = [] { return true; };
        bool was_cancelled = false;
        try {
            (void)cache.render(document, 0, {}, {20, 20}, stopped);
        } catch (const OperationCancelled &) {
            was_cancelled = true;
        }
        require(was_cancelled && renders == 1, "cached request ignored cancellation");
        for (const auto &entry : std::filesystem::recursive_directory_iterator(directory.path))
            if (entry.path().extension() == ".png")
                std::ofstream(entry.path(), std::ios::binary | std::ios::trunc) << "broken";
        (void)cache.render(document, 0, {}, {20, 20}, {});
        require(renders == 2, "damaged disk preview did not fall back to rendering");
        (void)cache.render(document, 1, {}, {20, 20}, {});
        (void)cache.render(std::make_shared<Document>(), 0, {}, {20, 20}, {});
        (void)cache.render(document, 0, {}, {21, 20}, {});
        require(renders == 5, "disk cache mixed page, document, or size identities");
    }
    require(std::filesystem::is_empty(directory.path), "session cache files survived destruction");
}

void diskFailure() {
    TemporaryDirectory directory;
    const auto file = directory.path / "not-a-directory";
    std::ofstream(file) << "untouched";
    PreviewCacheOptions limits;
    limits.memory_bytes = 0;
    limits.temporary_directory = file;
    int renders = 0;
    PreviewCache cache(
        [&](const Document &, std::size_t, const RenderOptions &, cv::Size,
            const PipelineCallbacks &) {
            ++renders;
            Preview preview;
            preview.bgr = cv::Mat(2, 3, CV_8UC3, cv::Scalar(1, 2, 3));
            return preview;
        },
        limits);
    const auto document = std::make_shared<Document>();
    for (int request = 0; request < 2; ++request)
        require(!cache.render(document, 0, {}, {20, 20}, {}).bgr.empty(),
                "disk-cache failure prevented a preview");
    require(renders == 2 && std::filesystem::file_size(file) == 9,
            "failed disk cache reused pixels or changed an unrelated file");
}

Preview diskFixture() {
    Preview preview;
    preview.bgr = cv::Mat(8, 12, CV_8UC3, cv::Scalar(40, 80, 120));
    preview.canvas.origin = {-3.5, 8.25};
    preview.canvas.minimum = {-4, 8};
    preview.canvas.maximum = {20, 40};
    preview.canvas.ppu = 2.75;
    preview.canvas.yppu = 3.5;
    preview.canvas.height_ratio = 1.25;
    preview.canvas.output_scale = .75;
    preview.canvas.conservative_ppu = 1.5;
    preview.canvas.explicit_width = true;
    preview.canvas.size = {12, 8};
    preview.canvas.unrotated_size = {8, 12};
    preview.canvas.quarter_turns = 1;
    preview.canvas.crop_footprint = cv::Rect2d(1.25, 2.5, 3.75, 4.5);
    preview.canvas.crop = {{"requested", "page"}};
    preview.canvas.crop_failure_code = "test-code";
    preview.canvas.warnings = {Message::verbatim("canvas warning")};
    preview.warnings = {Message::verbatim("preview warning")};
    preview.output_size = {120, 80};
    return preview;
}

std::pair<std::filesystem::path, nlohmann::json> manifestFor(const std::filesystem::path &directory,
                                                             const std::string &identity) {
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        if (entry.path().extension() != ".json")
            continue;
        std::ifstream input(entry.path());
        auto metadata = nlohmann::json::parse(input);
        if (metadata.at("identity") == identity)
            return {entry.path(), std::move(metadata)};
    }
    throw std::runtime_error("cache manifest was not found");
}

void ageOrphans(const std::filesystem::path &directory) {
    const auto old = std::filesystem::file_time_type::clock::now() - std::chrono::seconds(31);
    for (const auto &entry : std::filesystem::directory_iterator(directory))
        if (entry.is_regular_file())
            std::filesystem::last_write_time(entry.path(), old);
    PreviewDiskStore reopened;
    require(reopened.setDirectory(directory, true), "could not reopen aged cache");
    reopened.pruneRetired();
}

void imageFormats() {
    TemporaryDirectory directory;
    PreviewDiskStore store;
    require(store.setDirectory(directory.path, true), "could not configure format fixture");
    auto expected = diskFixture();
    expected.bgr.create(256, 384, CV_8UC3);
    expected.alpha.create(expected.bgr.size(), CV_8U);
    cv::RNG random(117);
    for (int y = 0; y < expected.bgr.rows; ++y)
        for (int x = 0; x < expected.bgr.cols; ++x) {
            const auto value =
                static_cast<unsigned char>((x / 3 + y / 2 + random.uniform(0, 31)) % 236);
            expected.bgr.at<cv::Vec3b>(y, x) = {value, static_cast<unsigned char>(value + 5),
                                                static_cast<unsigned char>(value + 10)};
            expected.alpha.at<unsigned char>(y, x) = (x * 3 + y * 11) % 256;
        }
    const std::string identity = "all formats retain preview placement and alpha";
    const nlohmann::json extra = {{"editing_setup", {1.25, 2.5, 30., 40.}}, {"version", 1}};
    require(store.write(identity, expected, extra), "PNG format fixture failed");
    const auto original = manifestFor(directory.path, identity);
    const auto original_image = directory.path / original.second.at("image").get<std::string>();
    const auto png_bytes = std::filesystem::file_size(original_image);
    auto legacy = original.second;
    legacy.erase("encoding");
    legacy.erase("quality");
    legacy.erase("source_quality");
    std::ofstream(original.first) << legacy;
    nlohmann::json restored_extra;
    const auto old = store.read(identity, &restored_extra);
    require(old && restored_extra == extra && cv::norm(old->bgr, expected.bgr, cv::NORM_INF) == 0 &&
                cv::norm(old->alpha, expected.alpha, cv::NORM_INF) == 0,
            "legacy PNG or extra metadata could not be restored exactly");
    require(store.needsSourceRender(identity),
            "legacy PNG with unknown JPEG ancestry was presented as verified lossless pixels");
    require(store.write(identity, expected, extra) && !store.needsSourceRender(identity),
            "fresh original pixels did not establish quality provenance");

    store.setImageFormat(CacheImageFormat::Jpeg80);
    const auto retained = store.read(identity);
    require(retained && std::filesystem::exists(original_image) &&
                cv::norm(retained->bgr, expected.bgr, cv::NORM_INF) == 0,
            "format preference discarded a usable old preview before replacement");
    PipelineCallbacks stopped;
    stopped.cancelled = [] { return true; };
    store.transcodeExisting(stopped);
    require(std::filesystem::exists(original_image), "cancelled conversion removed old preview");
    auto invalid = expected;
    invalid.bgr = cv::Mat(expected.bgr.size(), CV_8UC2);
    require(!store.write(identity, invalid, extra) && store.read(identity) &&
                std::filesystem::exists(original_image),
            "failed replacement discarded the existing preview");
    auto readers = std::async(std::launch::async, [&] {
        for (int i = 0; i != 30; ++i)
            require(store.read(identity).has_value(),
                    "recompression interrupted an existing reader");
    });
    store.transcodeExisting();
    readers.get();
    auto migrated = manifestFor(directory.path, identity).second;
    require(migrated.at("encoding") == "jpeg" && migrated.at("quality") == 80 &&
                migrated.contains("alpha_image") && std::filesystem::exists(original_image),
            "successful JPEG conversion did not retain replaced PNG during grace period");
    ageOrphans(directory.path);
    require(!std::filesystem::exists(original_image), "expired replaced PNG was retained");
    require(migrated.at("bytes").get<std::size_t>() +
                    migrated.at("alpha_bytes").get<std::size_t>() <
                png_bytes,
            "JPEG80 did not reduce the photo-like fixture's cache size");

    std::uintmax_t previous_size = std::numeric_limits<std::uintmax_t>::max();
    for (const auto format : {CacheImageFormat::Jpeg100, CacheImageFormat::Jpeg90,
                              CacheImageFormat::Jpeg80, CacheImageFormat::Jpeg60}) {
        store.setImageFormat(format);
        require(store.write(identity, expected, extra), "JPEG format write failed");
        const auto metadata = manifestFor(directory.path, identity).second;
        const auto size = metadata.at("bytes").get<std::uintmax_t>();
        require(size <= previous_size && metadata.at("quality") == cacheJpegQuality(format),
                "JPEG quality selection did not control encoding size");
        previous_size = size;
        const auto actual = store.read(identity, &restored_extra);
        require(actual && actual->bgr.size() == expected.bgr.size() &&
                    actual->output_size == expected.output_size &&
                    actual->canvas.origin == expected.canvas.origin &&
                    actual->canvas.crop_footprint == expected.canvas.crop_footprint &&
                    actual->warnings == expected.warnings && restored_extra == extra &&
                    cv::norm(actual->alpha, expected.alpha, cv::NORM_INF) == 0 &&
                    cv::norm(actual->bgr, expected.bgr, cv::NORM_L1) / (expected.bgr.total() * 3) <
                        20.,
                "JPEG round trip changed geometry, metadata, alpha, or exceeded image tolerance");
        ageOrphans(directory.path);
        std::size_t files = 0;
        for (const auto &unused : std::filesystem::directory_iterator(directory.path)) {
            (void)unused;
            ++files;
        }
        require(files == 3, "format changes retained superseded pixel representations");
    }
    const auto before = *store.read(identity);
    store.setImageFormat(CacheImageFormat::Png);
    store.transcodeExisting();
    const auto after = store.read(identity, &restored_extra);
    require(after && cv::norm(before.bgr, after->bgr, cv::NORM_INF) == 0 &&
                cv::norm(expected.alpha, after->alpha, cv::NORM_INF) == 0 &&
                restored_extra == extra,
            "quality upgrade discarded its old decoded preview before regeneration");
    require(store.needsSourceRender(identity) &&
                manifestFor(directory.path, identity).second.at("encoding") == "jpeg",
            "quality upgrade misrepresented a transcoded JPEG as a fresh PNG");
    require(store.write(identity, expected, extra) && !store.needsSourceRender(identity),
            "fresh PNG did not satisfy the requested quality upgrade");
    const auto renamed = directory.path / "moved";
    require(store.setDirectory(renamed, true) && store.read(identity),
            "format-aware cache migration lost a preview");
    store.setImageFormat(CacheImageFormat::Jpeg80);
    store.transcodeExisting();
    const auto jpeg_directory = directory.path / "jpeg-moved";
    require(store.setDirectory(jpeg_directory, true) && store.read(identity),
            "JPEG alpha sidecar was not migrated with the preview");
    const auto alpha =
        manifestFor(jpeg_directory, identity).second.at("alpha_image").get<std::string>();
    std::ofstream(jpeg_directory / alpha, std::ios::binary | std::ios::trunc) << "broken alpha";
    require(!store.read(identity), "corrupt JPEG alpha sidecar was accepted");
}

void sourceQualityUpgrade() {
    TemporaryDirectory directory;
    auto store = std::make_shared<PreviewDiskStore>();
    require(store->setDirectory(directory.path, true), "quality upgrade fixture did not open");
    const auto original = diskFixture();
    store->setImageFormat(CacheImageFormat::Jpeg60);
    const std::string identity = "fresh original quality";
    require(store->write(identity, original), "quality upgrade fixture did not write");
    const auto previous = manifestFor(directory.path, identity).second;
    const auto payload = directory.path / previous.at("image").get<std::string>();
    const auto degraded = store->read(identity);
    require(degraded && cv::norm(degraded->bgr, original.bgr, cv::NORM_INF) > 0,
            "quality fixture did not discard any JPEG detail");
    const auto document = std::make_shared<Document>();
    std::atomic<int> renders{0};
    std::atomic<bool> fail{true};
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &) {
        ++renders;
        if (fail.load())
            throw std::runtime_error("source currently unavailable");
        return original;
    });
    const PreviewCacheLocation location{store, identity};
    (void)cache.render(document, 0, {}, {30, 30}, {}, location);
    store->setImageFormat(CacheImageFormat::Png);
    store->transcodeExisting();
    require(location.needsSourceRender() && store->read(identity) &&
                std::filesystem::exists(payload),
            "quality upgrade removed the existing image before source regeneration");
    bool failed = false;
    try {
        (void)cache.render(document, 0, {}, {30, 30}, {}, location, nullptr, true);
    } catch (const std::runtime_error &) {
        failed = true;
    }
    require(failed && renders == 1 && store->read(identity) && std::filesystem::exists(payload) &&
                location.needsSourceRender(),
            "failed source regeneration lost its previous usable preview");
    fail = false;
    const auto restored = cache.render(document, 0, {}, {30, 30}, {}, location, nullptr, true);
    const auto saved = store->read(identity);
    require(renders == 2 && saved && !location.needsSourceRender() &&
                cv::norm(restored.bgr, original.bgr, cv::NORM_INF) == 0 &&
                cv::norm(saved->bgr, original.bgr, cv::NORM_INF) == 0 &&
                std::filesystem::exists(payload) &&
                manifestFor(directory.path, identity).second.at("source_quality") == 101,
            "quality upgrade reused JPEG artifacts or omitted the retirement grace period");
    store->setImageFormat(CacheImageFormat::Jpeg90);
    store->transcodeExisting();
    require(!store->needsSourceRender(identity), "lossless PNG could not supply a JPEG preview");
    store->setImageFormat(CacheImageFormat::Jpeg80);
    store->transcodeExisting();
    require(store->needsSourceRender(identity) &&
                manifestFor(directory.path, identity).second.at("quality") == 90,
            "repeated lossy encoding was treated as a fresh original render");
}

void retiredVariantsAndClear() {
    TemporaryDirectory directory;
    const auto fixture = diskFixture();
    auto identity =
        nlohmann::json{{"source", "same-source"}, {"frame", 0},           {"page", 0},
                       {"maximum", {200, 200}},   {"purpose", "preview"}, {"geometry", "before"}};
    const auto before = identity.dump();
    identity["geometry"] = "after";
    const auto after = identity.dump();
    identity["page"] = 1;
    const auto other_page = identity.dump();
    auto store = std::make_shared<PreviewDiskStore>();
    require(store->setDirectory(directory.path, true), "could not open retirement fixture");
    require(store->write(before, fixture) && store->write(other_page, fixture) &&
                store->write(after, fixture),
            "could not write replacement variants");
    require(manifestFor(directory.path, before).second.at("retired_at").get<std::int64_t>() > 0 &&
                !manifestFor(directory.path, other_page).second.contains("retired_at"),
            "replacement did not retire only its own page variant");
    const auto region_one = nlohmann::json::array({before, "region", 0, 0, 20, 20, 1.}).dump();
    const auto region_two = nlohmann::json::array({before, "region", 20, 0, 20, 20, 1.}).dump();
    require(
        store->write(region_one, fixture) && store->write(region_two, fixture) &&
            manifestFor(directory.path, region_one).second.at("retired_at").get<std::int64_t>() > 0,
        "replaced detail regions did not enter retirement");
    store->pruneRetired();
    require(store->read(before).has_value(), "quick undo could not reuse the previous variant");
    require(manifestFor(directory.path, before).second.at("retired_at") == 0 &&
                manifestFor(directory.path, after).second.at("retired_at").get<std::int64_t>() > 0,
            "undo did not reactivate prior variant and retire its replacement");
    PreviewCache cache([](const Document &, std::size_t, const RenderOptions &, cv::Size,
                          const PipelineCallbacks &) -> Preview {
        throw std::runtime_error("undo should reuse cached pixels");
    });
    const auto document = std::make_shared<Document>();
    (void)cache.render(document, 0, {}, {200, 200}, {}, {store, before});
    require(store->write(after, fixture), "could not replace RAM-cached revision");
    (void)cache.render(document, 0, {}, {200, 200}, {}, {store, before});
    require(manifestFor(directory.path, before).second.at("retired_at") == 0,
            "RAM cache undo failed to reactivate its disk entry");
    auto retired = manifestFor(directory.path, after);
    retired.second["retired_at"] = 1;
    std::ofstream(retired.first) << retired.second;
    {
        PreviewDiskStore reopened;
        require(reopened.setDirectory(directory.path, true), "could not reopen retired cache");
        reopened.pruneRetired();
        require(!reopened.read(after) && reopened.read(before) && reopened.read(other_page),
                "expired variant cleanup removed active or unrelated pages");
    }
    require(!store->retirementDue(), "retirement was due before its grace period elapsed");
    const auto unrelated = directory.path / "keep-me.txt";
    std::ofstream(unrelated) << "unrelated";
    std::atomic<bool> writing{false};
    auto writer = std::async(std::launch::async, [&] {
        writing = true;
        for (int i = 0; i != 10; ++i)
            store->write(after, fixture);
    });
    waitFor([&] { return writing.load(); });
    store->clearAndSuspend();
    writer.get();
    require(std::filesystem::exists(unrelated) && !store->read(before) &&
                !store->write(after, fixture) && !store->setDirectory(directory.path, true),
            "clear/suspend removed unrelated files or allowed cache resurrection");
    std::size_t files = 0;
    for (const auto &unused : std::filesystem::directory_iterator(directory.path)) {
        (void)unused;
        ++files;
    }
    require(files == 1, "clear/suspend left managed cache files behind");
}

void backgroundIndexing() {
    TemporaryDirectory directory;
    auto expected = diskFixture();
    const std::string identity = "indexing keeps direct reads and replacement writes available";
    {
        PreviewDiskStore initial;
        require(initial.setDirectory(directory.path, true) && initial.write(identity, expected),
                "could not populate indexing fixture");
    }
    PreviewDiskStore store;
    require(store.setDirectory(directory.path, true) && store.retirementDue(),
            "existing cache was not attached for background indexing");
    std::atomic<bool> indexing{false}, release{false};
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&] {
        indexing = true;
        waitFor([&] { return release.load(); });
        return false;
    };
    auto background = std::async(std::launch::async, [&] { store.transcodeExisting(callbacks); });
    waitFor([&] { return indexing.load(); });
    auto active = std::async(std::launch::async, [&] {
        require(store.read(identity).has_value(), "direct preview read failed during indexing");
        expected.bgr.setTo(cv::Scalar(9, 19, 29));
        require(store.write(identity, expected), "replacement write failed during indexing");
    });
    const bool ready = active.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    release = true;
    active.get();
    background.get();
    require(ready, "manifest indexing blocked active preview readers or writers");
    const auto current = store.read(identity);
    require(current && cv::norm(current->bgr, expected.bgr, cv::NORM_INF) == 0,
            "background indexing replaced a concurrently published preview");
}

void metadataRepair() {
    TemporaryDirectory directory;
    auto store = std::make_shared<PreviewDiskStore>();
    require(store->setDirectory(directory.path, true), "could not open metadata fixture");
    store->setImageFormat(CacheImageFormat::Jpeg80);
    const auto fixture = diskFixture();
    const std::string identity = "metadata repair uses original pixels";
    require(store->write(identity, fixture), "could not write metadata fixture");
    const auto image = manifestFor(directory.path, identity).second.at("image");
    const nlohmann::json metadata = {{"setup", {2, 3, 4, 5}}};
    PreviewCache cache([](const Document &, std::size_t, const RenderOptions &, cv::Size,
                          const PipelineCallbacks &) -> Preview {
        throw std::runtime_error("metadata repair should reuse disk pixels");
    });
    const auto document = std::make_shared<Document>();
    (void)cache.render(document, 0, {}, {20, 20}, {}, {store, identity}, metadata);
    nlohmann::json actual;
    require(store->read(identity, &actual) && actual == metadata &&
                manifestFor(directory.path, identity).second.at("image") == image,
            "metadata repair recompressed or lost existing pixels");
    const auto canvas =
        PreviewDiskStore::restoreCanvas(PreviewDiskStore::describeCanvas(fixture.canvas));
    require(canvas.origin == fixture.canvas.origin &&
                canvas.crop_footprint == fixture.canvas.crop_footprint,
            "standalone canvas metadata round trip failed");
}

void corruptDiskHeader() {
    TemporaryDirectory directory;
    auto store = std::make_shared<PreviewDiskStore>();
    require(store->setDirectory(directory.path, true), "could not open disk header fixture");
    const auto expected = diskFixture();
    const std::string identity = "corrupt PNG dimensions";
    require(store->write(identity, expected), "could not write disk header fixture");
    std::filesystem::path image;
    for (const auto &entry : std::filesystem::directory_iterator(directory.path))
        if (entry.path().extension() == ".png")
            image = entry.path();
    std::ifstream input(image, std::ios::binary);
    std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
    require(bytes.size() >= 33, "PNG fixture has no IHDR");
    const auto setWord = [&](std::size_t offset, std::uint32_t value) {
        for (unsigned part = 0; part < 4; ++part)
            bytes[offset + part] = static_cast<unsigned char>(value >> (24 - part * 8));
    };
    setWord(16, 100000);
    setWord(20, 100000);
    std::uint32_t crc = 0xffffffff;
    for (std::size_t index = 12; index < 29; ++index) {
        crc ^= bytes[index];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
    setWord(29, ~crc);
    input.close();
    {
        std::ofstream output(image, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    }
    int decoder_errors = 0;
    void *previous_data = nullptr;
    const auto previous = cv::redirectError(
        [](int, const char *, const char *, const char *, int, void *data) {
            ++*static_cast<int *>(data);
            return 0;
        },
        &decoder_errors, &previous_data);
    const auto restored = store->read(identity);
    cv::redirectError(previous, previous_data);
    require(!restored && decoder_errors == 0,
            "corrupt PNG dimensions reached the decoder before being rejected");
    int renders = 0;
    PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                           const PipelineCallbacks &) {
        ++renders;
        return expected;
    });
    const auto preview =
        cache.render(std::make_shared<Document>(), 0, {}, {20, 20}, {}, {store, identity});
    require(renders == 1 && cv::norm(preview.bgr, expected.bgr, cv::NORM_INF) == 0 &&
                store->read(identity).has_value(),
            "invalid PNG dimensions did not fall back to a fresh usable preview");
}

void sharedDirectoryOwnership() {
    TemporaryDirectory directory;
    const auto path = directory.path / "shared";
    PreviewDiskStore first(4096), second(4096);
    require(first.setDirectory(path, true) && second.setDirectory(path, true),
            "shared cache attach failed");
    require(first.writeMetadata("first", std::string(2500, 'a')) &&
                second.writeMetadata("second", std::string(80, 'b')),
            "shared cache fixture failed");
    const auto other = manifestFor(path, "second").first;
    std::filesystem::last_write_time(other, std::filesystem::file_time_type::clock::now() -
                                                std::chrono::seconds(60));
    require(first.writeMetadata("first", std::string(2500, 'a')) && second.readMetadata("second"),
            "one cache owner pruned another owner's valid record below budget");
    first.clearAndSuspend();
    require(!first.writeMetadata("closed", 1) && second.readMetadata("second") &&
                second.writeMetadata("still open", 1),
            "closing one cache owner removed a live owner's cache");
    second.clearAndSuspend();
    require(!std::filesystem::exists(path), "last cache owner failed to clear its cache");
}

void ownershipAfterDirectoryReplacement(bool replace_immediately) {
    TemporaryDirectory directory;
    const auto path = directory.path / "shared";
    auto first = std::make_unique<CacheDirectory>(path);
    std::future<std::unique_ptr<CacheDirectory>> pending;
    {
        auto clearing = first->lock();
        require(clearing.onlyOwner(), "directory replacement fixture has another owner");
        const auto references = CacheDirectoryTestAccess::references(*first);
        pending =
            std::async(std::launch::async, [&] { return std::make_unique<CacheDirectory>(path); });
        waitFor([&] { return CacheDirectoryTestAccess::references(*first) > references; });
        std::filesystem::rename(path, directory.path / "retired");
        if (replace_immediately)
            std::filesystem::create_directory(path);
    }
    auto reopened = pending.get();
    first.reset();
    CacheDirectory later(path);
    auto operation = reopened->lock();
    require(!operation.onlyOwner(),
            "an opener waiting during cleanup retained the old directory's ownership lock");
}

void separateProcessOwnership(const char *executable) {
#ifndef _WIN32
    TemporaryDirectory directory;
    const auto path = directory.path / "shared";
    PreviewDiskStore parent(4096);
    require(parent.setDirectory(path, true) &&
                parent.writeMetadata("parent", std::string(2500, 'a')),
            "parent cache fixture failed");
    const auto child = fork();
    require(child >= 0, "could not start cache ownership test child");
    if (!child) {
        execl(executable, executable, "--write-shared-cache", path.c_str(), nullptr);
        _exit(127);
    }
    int status = 0;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "cache ownership test child failed");
    const auto manifest = manifestFor(path, "child").first;
    std::filesystem::last_write_time(manifest, std::filesystem::file_time_type::clock::now() -
                                                   std::chrono::seconds(60));
    require(parent.writeMetadata("parent", std::string(2500, 'a')) && parent.readMetadata("child"),
            "a process pruned another process's valid cache entry");
#else
    (void)executable;
#endif
}

void abandonedPreviews(const char *executable) {
#ifndef _WIN32
    TemporaryDirectory directory;
    const auto previews = [&] {
        std::vector<std::filesystem::path> found;
        for (const auto &entry : std::filesystem::directory_iterator(directory.path))
            found.push_back(entry.path());
        return found;
    };
    const auto age = [](const std::filesystem::path &folder) {
        std::filesystem::last_write_time(folder, std::filesystem::file_time_type::clock::now() -
                                                     std::chrono::hours(1));
    };
    const auto child = fork();
    require(child >= 0, "could not start the previews' owner");
    if (!child) {
        execl(executable, executable, "--hold-temporary-previews", directory.path.c_str(), nullptr);
        _exit(127);
    }
    for (int wait = 0; wait < 1000 && previews().empty(); ++wait)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto held = previews();
    require(held.size() == 1, "the previews' owner made no temporary folder");
    age(held[0]);
    const auto fresh = directory.path / "dewarper-previews-fresh";
    std::filesystem::create_directory(fresh);
    PreviewDiskStore::removeAbandoned(directory.path);
    require(std::filesystem::exists(held[0]) && std::filesystem::exists(fresh),
            "a running copy's previews were removed");
    kill(child, SIGKILL);
    int status = 0;
    waitpid(child, &status, 0);
    age(held[0]);
    PreviewDiskStore::removeAbandoned(directory.path);
    require(!std::filesystem::exists(held[0]), "the previews of a copy that ended were kept");
    require(std::filesystem::exists(fresh), "a folder perhaps not yet locked was removed");
#else
    (void)executable;
#endif
}

void migrationDoesNotBlockReaders() {
    TemporaryDirectory directory;
    const auto source = directory.path / "source";
    const auto target = directory.path / "target";
    PreviewDiskStore store;
    require(store.setDirectory(source, true) && store.writeMetadata("kept", 17),
            "migration fixture failed");
    std::future<bool> migration, read;
    bool responsive = false;
    {
        CacheDirectory destination(target);
        auto blocked = destination.lock();
        migration =
            std::async(std::launch::async, [&] { return store.setDirectory(target, true); });
        require(migration.wait_for(std::chrono::milliseconds(30)) == std::future_status::timeout,
                "destination gate did not hold migration");
        read = std::async(std::launch::async, [&] {
            (void)store.retirementDue();
            return store.readMetadata("kept") == 17;
        });
        responsive = read.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
        if (responsive)
            require(store.writeMetadata("arrived", 23), "migration blocked current cache writes");
    }
    require(read.get() && responsive, "cache migration blocked a current-directory reader");
    require(migration.get() && store.readMetadata("kept") == 17 &&
                store.readMetadata("arrived") == 23,
            "migration failed to retain completed entries");
}

void unwritableDirectoryFallback() {
#ifndef _WIN32
    if (geteuid() == 0)
        return;
    TemporaryDirectory directory;
    const auto target = directory.path / "readonly";
    std::filesystem::create_directory(target);
    std::filesystem::permissions(target, std::filesystem::perms::owner_read |
                                             std::filesystem::perms::owner_exec);
    PreviewDiskStore store;
    require(store.writeMetadata("kept", 42), "could not prepare temporary cache");
    const bool accepted = store.setDirectory(target, true);
    std::filesystem::permissions(target, std::filesystem::perms::owner_all);
    require(!accepted && store.readMetadata("kept") == 42 && store.writeMetadata("next", 43),
            "unwritable persistent directory replaced a usable temporary cache");
#endif
}

void persistentReuseAndMigration() {
    TemporaryDirectory directory;
    const auto persistent = directory.path / "project.dewarper_cache";
    const auto second_path = directory.path / "renamed.dewarper_cache";
    const auto expected = diskFixture();
    const std::string identity = "exact geometry, source fingerprint, settings and version";
    {
        auto store = std::make_shared<PreviewDiskStore>(16u * 1024 * 1024, directory.path);
        require(std::filesystem::is_empty(directory.path), "unused cache created a directory");
        require(store->write(identity, expected), "could not cache session preview");
        auto reads = std::async(std::launch::async, [&] {
            for (int i = 0; i < 20; ++i)
                require(store->read(identity).has_value(), "migration lost a concurrent read");
        });
        require(store->setDirectory(persistent, true), "could not persist session previews");
        reads.get();
        std::size_t children = 0;
        for (const auto &unused : std::filesystem::directory_iterator(directory.path)) {
            (void)unused;
            ++children;
        }
        require(children == 1, "migration retained the old session directory");
    }
    require(std::filesystem::exists(persistent), "persistent previews deleted on close");
    {
        auto store = std::make_shared<PreviewDiskStore>();
        require(store->setDirectory(persistent, true), "could not reopen persistent previews");
        int renders = 0;
        PreviewCacheOptions limits;
        limits.memory_bytes = 0;
        PreviewCache cache(
            [&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                const PipelineCallbacks &) {
                ++renders;
                return expected;
            },
            limits);
        const auto document = std::make_shared<Document>();
        const PreviewCacheLocation location{store, identity};
        const auto restored = cache.render(document, 0, {}, {20, 20}, {}, location);
        require(renders == 0 && cv::norm(expected.bgr, restored.bgr, cv::NORM_INF) == 0,
                "cold persistent cache rerendered or changed pixels");
        const auto &a = expected.canvas;
        const auto &b = restored.canvas;
        require(a.origin == b.origin && a.minimum == b.minimum && a.maximum == b.maximum &&
                    a.ppu == b.ppu && a.yppu == b.yppu && a.height_ratio == b.height_ratio &&
                    a.output_scale == b.output_scale && a.conservative_ppu == b.conservative_ppu &&
                    a.explicit_width == b.explicit_width && a.size == b.size && a.crop == b.crop &&
                    a.warnings == b.warnings && a.crop_failure_code == b.crop_failure_code &&
                    a.quarter_turns == b.quarter_turns && a.unrotated_size == b.unrotated_size &&
                    a.crop_footprint == b.crop_footprint &&
                    expected.output_size == restored.output_size &&
                    expected.warnings == restored.warnings && restored.source &&
                    restored.source->document == document,
                "persistent cache changed canvas geometry or metadata");
        require(store->setDirectory(second_path, true), "Save As cache migration failed");
        require(std::filesystem::exists(persistent) && store->read(identity),
                "Save As deleted the previous project's cache or lost its preview");
        for (const auto &entry : std::filesystem::directory_iterator(second_path))
            if (entry.path().extension() == ".json")
                std::ofstream(entry.path(), std::ios::trunc) << "not valid JSON";
        (void)cache.render(document, 0, {}, {20, 20}, {}, location);
        require(renders == 1, "corrupt persistent metadata did not rerender");
        (void)cache.render(document, 0, {}, {20, 20}, {}, {store, identity + "changed"});
        require(renders == 2, "different persistent identities reused stale pixels");
        require(store->setDirectory({}, false) && store->read(identity),
                "turning persistence off lost completed previews");
    }
}

void metadataOnlyLifecycle() {
    TemporaryDirectory directory;
    auto identity = nlohmann::json{
        {"source", "photo"},       {"frame", 0},          {"page", 0}, {"maximum", {0, 0}},
        {"purpose", "page-folds"}, {"geometry", "before"}};
    const auto before = identity.dump();
    identity["geometry"] = "after";
    const auto after = identity.dump();
    const nlohmann::json first = {{"folds", {{1., 2.}, {3., 4.}}}};
    const nlohmann::json second = {{"folds", {{5., 6.}, {7., 8.}}}};
    PreviewDiskStore store;
    require(store.writeMetadata(before, first) && store.readMetadata(before) == first,
            "metadata-only cache did not round trip in temporary storage");
    require(store.setDirectory(directory.path / "saved", true) &&
                store.readMetadata(before) == first,
            "saving lost cached metadata");
    const auto path = directory.path / "saved";
    require(std::distance(std::filesystem::directory_iterator(path),
                          std::filesystem::directory_iterator{}) == 1,
            "metadata-only cache created a dummy pixel payload");
    store.setImageFormat(CacheImageFormat::Jpeg60);
    store.transcodeExisting();
    require(store.readMetadata(before) == first && !store.read(before),
            "format change corrupted metadata or presented it as pixels");
    require(store.writeMetadata(after, second) &&
                manifestFor(path, before).second.at("retired_at").get<std::int64_t>() > 0 &&
                store.readMetadata(before) == first &&
                manifestFor(path, after).second.at("retired_at").get<std::int64_t>() > 0,
            "metadata revision replacement or quick undo did not retain prior state");
    auto expired = manifestFor(path, after);
    expired.second["retired_at"] = 1;
    std::ofstream(expired.first) << expired.second;
    PreviewDiskStore reopened;
    require(reopened.setDirectory(path, true), "could not reopen metadata-only cache");
    reopened.pruneRetired();
    require(!reopened.readMetadata(after) && reopened.readMetadata(before) == first &&
                std::filesystem::is_directory(path),
            "metadata retirement removed active state or its directory");
    const auto moved = directory.path / "moved";
    require(reopened.setDirectory(moved, true) && reopened.readMetadata(before) == first,
            "Save As lost metadata-only records");
    auto corrupt = manifestFor(moved, before).first;
    std::ofstream(corrupt) << "broken";
    require(!reopened.readMetadata(before) && reopened.writeMetadata(before, first) &&
                reopened.readMetadata(before) == first,
            "metadata corruption did not remain recoverable");
    reopened.clearAndSuspend();
    require(!reopened.readMetadata(before) && !reopened.writeMetadata(before, first) &&
                !std::filesystem::exists(moved),
            "metadata-only cache survived permanent cleanup");
    PreviewDiskStore small(20);
    require(!small.writeMetadata(before, first), "metadata-only cache exceeded its budget");
}

void diskBudget() {
    TemporaryDirectory directory;
    PreviewDiskStore store(2400, directory.path);
    const auto persistent = directory.path / "bounded";
    require(store.setDirectory(persistent, true), "could not configure bounded disk cache");
    std::ofstream(persistent / "keep.txt") << "not a cache entry";
    const auto preview = diskFixture();
    for (int i = 0; i < 12; ++i)
        require(store.write("page " + std::to_string(i), preview), "bounded cache write failed");
    std::uintmax_t bytes = 0;
    for (const auto &entry : std::filesystem::directory_iterator(persistent))
        if (entry.path().filename() != "keep.txt")
            bytes += entry.file_size();
    require(bytes <= 2400 && std::filesystem::exists(persistent / "keep.txt"),
            "disk pruning exceeded its budget or removed an unrelated file");
    require(store.read("page 11").has_value() && !store.read("page 0"),
            "disk pruning did not retain the most recent preview");
}

void diskBudgetWithCoarseTimestamps() {
    TemporaryDirectory directory;
    PreviewDiskStore source;
    require(source.setDirectory(directory.path, true), "could not prepare coarse timestamps");
    for (int i = 0; i < 12; ++i)
        require(source.write("page " + std::to_string(i), diskFixture()), "fixture write failed");
    PreviewDiskStore reopened(2400);
    require(reopened.setDirectory(directory.path, true), "could not reopen bounded cache");
    require(reopened.read("page 11").has_value(), "could not activate newest cache entry");
    const auto same_time = std::filesystem::file_time_type::clock::now();
    for (const auto &entry : std::filesystem::directory_iterator(directory.path))
        std::filesystem::last_write_time(entry.path(), same_time);
    reopened.pruneRetired();
    require(reopened.read("page 11").has_value() && !reopened.read("page 0"),
            "equal filesystem timestamps evicted the recently accessed preview");
    for (const auto &entry : std::filesystem::directory_iterator(directory.path)) {
        if (entry.path().extension() != ".json")
            continue;
        auto metadata = nlohmann::json::parse(std::ifstream(entry.path()));
        require(std::filesystem::is_regular_file(directory.path /
                                                 metadata.at("image").get<std::string>()),
                "budget eviction left a manifest without its pixels");
    }
}

void abandonedStages() {
    TemporaryDirectory directory;
    {
        PreviewDiskStore store;
        require(store.setDirectory(directory.path, true) &&
                    store.write("staged once", diskFixture()),
                "could not write staging fixture");
    }
    for (const auto &entry : std::filesystem::directory_iterator(directory.path))
        require(entry.path().filename().string().rfind(".dewarper-write-", 0) != 0,
                "a cache write left its stage behind");
    const auto abandoned = directory.path / ".dewarper-write-1-0";
    const auto recent = directory.path / ".dewarper-write-2-0";
    for (const auto &stage : {abandoned, recent}) {
        std::filesystem::create_directory(stage);
        std::ofstream(stage / "dewarper-preview-v1-0123456789abcdef.json") << "{";
    }
    std::filesystem::last_write_time(abandoned, std::filesystem::file_time_type::clock::now() -
                                                    std::chrono::seconds(31));
    PreviewDiskStore reopened;
    require(reopened.setDirectory(directory.path, true), "could not reopen staging fixture");
    reopened.pruneRetired();
    require(!std::filesystem::exists(abandoned) && std::filesystem::exists(recent) &&
                reopened.read("staged once").has_value(),
            "an interrupted write's stage was kept once old, or removed too soon");
}

void metadataBudget() {
    TemporaryDirectory directory;
    auto &memory = detail::CacheMemory::instance();
    const auto baseline = memory.retainedBytes();
    PreviewCacheOptions limits;
    limits.memory_bytes = 256 * 1024;
    limits.temporary_directory = directory.path;
    int renders = 0;
    PreviewCache cache(
        [&](const Document &, std::size_t, const RenderOptions &, cv::Size,
            const PipelineCallbacks &) {
            ++renders;
            auto preview = diskFixture();
            preview.canvas.crop["metadata"] = std::string(32 * 1024, 'c');
            preview.warnings.push_back(Message::verbatim(std::string(16 * 1024, 'w')));
            return preview;
        },
        limits);
    const auto document = std::make_shared<Document>();
    const auto store = std::make_shared<PreviewDiskStore>(32 * 1024 * 1024, directory.path);
    const std::string identity(96 * 1024, 'k');
    for (int page = 0; page < 12; ++page) {
        (void)cache.render(document, page, {}, {20, 20}, {},
                           {store, identity + std::to_string(page)});
        const auto retained = memory.retainedBytes() - baseline;
        require(retained >= identity.size() + 48 * 1024,
                "preview residency omitted identity or canvas metadata");
        require(retained <= limits.memory_bytes, "preview metadata exceeded its memory budget");
    }
    (void)cache.render(document, 0, {}, {20, 20}, {}, {store, identity + "0"});
    require(renders == 12, "metadata eviction lost persistent disk reuse");

    const auto budget = memory.budget();
    memory.setBudget(0);
    const auto retained = memory.retainedBytes() - baseline;
    memory.setBudget(budget);
    require(retained >= identity.size() && retained <= limits.memory_bytes,
            "global pixel eviction lost metadata accounting");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--write-shared-cache") {
            PreviewDiskStore child(4096);
            require(child.setDirectory(std::filesystem::u8path(argv[2]), true) &&
                        child.writeMetadata("child", std::string(80, 'b')),
                    "child cache write failed");
            child.clearAndSuspend();
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--hold-temporary-previews") {
            PreviewDiskStore::useTemporaryFolder(std::filesystem::u8path(argv[2]));
            PreviewDiskStore held;
            require(held.writeMetadata("held", 1), "temporary previews were not written");
            std::this_thread::sleep_for(std::chrono::minutes(2));
            return 0;
        }
        sharedRender(true);
        sharedRender(false);
        sharedRender(false, true, true);
        sharedRender(true, true, false);
        foregroundFlight();
        goneDocuments();
        allCancelled();
        transparentPixels();
        derivedThumbnails();
        editableGeometry();
        explicitSourceOwnership();
        diskReuse();
        diskFailure();
        corruptDiskHeader();
        imageFormats();
        sourceQualityUpgrade();
        retiredVariantsAndClear();
        metadataRepair();
        backgroundIndexing();
        sharedDirectoryOwnership();
        ownershipAfterDirectoryReplacement(false);
        ownershipAfterDirectoryReplacement(true);
        separateProcessOwnership(argv[0]);
        abandonedPreviews(argv[0]);
        migrationDoesNotBlockReaders();
        unwritableDirectoryFallback();
        persistentReuseAndMigration();
        metadataOnlyLifecycle();
        diskBudget();
        diskBudgetWithCoarseTimestamps();
        abandonedStages();
        metadataBudget();
        std::cout << "preview cache cancellation/display checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
