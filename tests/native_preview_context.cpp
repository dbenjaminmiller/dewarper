#include "dewarper/pipeline.hpp"
#include <atomic>

namespace {
std::atomic<std::size_t> source_hashes{0};
std::function<void()> after_source_hash;
} // namespace
namespace dewarper {
inline std::string countedSourceFingerprint(const std::filesystem::path &path) {
    ++source_hashes;
    auto result = fileContentsFingerprint(path);
    if (after_source_hash)
        after_source_hash();
    return result;
}
} // namespace dewarper
#define fileContentsFingerprint countedSourceFingerprint
#include "../src/gui/preview_context.hpp"
#undef fileContentsFingerprint
#include "../src/gui/page_folds_view.hpp"
#include "../src/gui/source_access.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <thread>
#include <tuple>

using namespace dewarper;
using namespace dewarper::gui;
namespace fs = std::filesystem;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
std::shared_ptr<Document> documentAt(const fs::path &path) {
    auto document = std::make_shared<Document>();
    document->source_path = path;
    document->analysis_scale = 1.;
    document->pages.resize(1);
    document->assessment = {{"kind", "text"}};
    document->pixel_store = detail::lazyPixelStore(
        {path,
         0,
         0,
         {24, 16},
         1.,
         {fileContentsFingerprint(path), detail::contentFingerprint(readImage(path, 0, 0).bgr)},
         1});
    return document;
}
Preview fixturePreview() {
    Preview preview;
    preview.bgr = cv::Mat(8, 12, CV_8UC3, cv::Scalar(17, 49, 91));
    preview.canvas.size = preview.bgr.size();
    preview.output_size = {24, 16};
    return preview;
}
void changeSourcePreservingMtime(const fs::path &path) {
    const auto size = fs::file_size(path);
    const auto modified = fs::last_write_time(path);
    const auto changed = sourceChangeStamp(path);
    char byte = 0;
    {
        std::ifstream file(path, std::ios::binary);
        file.seekg(-1, std::ios::end);
        file.get(byte);
    }
    byte = static_cast<char>(static_cast<unsigned char>(byte) ^ 0x55);
    for (int attempt = 0; attempt < 100; ++attempt) {
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            file.seekp(-1, std::ios::end);
            file.put(byte);
        }
        fs::last_write_time(path, modified);
        if (sourceChangeStamp(path) != changed)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    require(fs::file_size(path) == size && fs::last_write_time(path) == modified &&
                sourceChangeStamp(path) != changed,
            "source mutation fixture did not advance its filesystem change stamp");
}
void digestVectors() {
    require(detail::cacheDigest("") ==
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "empty SHA-256 vector failed");
    require(detail::cacheDigest("abc") ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "short SHA-256 vector failed");
    require(detail::cacheDigest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            "SHA-256 padding-boundary vector failed");
    require(detail::cacheDigest(std::string(1000000, 'a')) ==
                "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
            "multi-block SHA-256 vector failed");
}

void compactLegacyKeys(const fs::path &folder) {
    const auto path = folder / "compact-key.png";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar(14, 45, 97)));
    auto document = documentAt(path);
    document->pages[0].model.diagnostics["large"] = std::string(1000000, 'x');
    PreviewContext context;
    const auto directory = folder / ("compact-" + context.disk->sessionIdentity());
    require(context.disk->setDirectory(directory, true), "compact cache fixture did not open");
    auto location = context.location(document, 0, {}, {1200, 1600}, {});
    require(location.identity.size() < 1000 && location.legacyIdentity().size() > 1000000 &&
                nlohmann::json::parse(location.identity).at("geometry").get<std::string>().size() ==
                    64,
            "large geometry was retained in a persistent cache identity");
    const auto manifest = [&](const std::string &key) -> nlohmann::json {
        for (const auto &entry : fs::directory_iterator(directory)) {
            if (entry.path().extension() != ".json")
                continue;
            std::ifstream stream(entry.path());
            auto value = nlohmann::json::parse(stream);
            if (value.at("identity") == key)
                return value;
        }
        return nullptr;
    };
    for (const auto &variant : {location, location.withPurpose("editing-context-1"),
                                location.region({3, 4, 5, 6}, 1.25)}) {
        require(context.disk->write(variant.legacyIdentity(), fixturePreview(), {{"geometry", 7}}),
                "legacy pixel fixture did not write");
        const auto before = manifest(variant.legacyIdentity());
        const auto payload = directory / before.at("image").get<std::string>();
        const auto digest = fileContentsFingerprint(payload);
        nlohmann::json metadata;
        require(variant.read(&metadata).has_value() && metadata.at("geometry") == 7,
                "compact identity could not find legacy pixels");
        const auto after = manifest(variant.identity);
        require(after.at("image") == before.at("image") &&
                    fileContentsFingerprint(payload) == digest &&
                    manifest(variant.legacyIdentity()).is_null(),
                "compact key migration duplicated, recompressed or dropped legacy pixels");
    }
    if (!detail::compatibleRenderCacheVersions().empty()) {
        auto aliased = nlohmann::json::parse(location.legacyIdentity());
        aliased["renderer"] = detail::compatibleRenderCacheVersions().front();
        aliased["purpose"] = "editing-context-1";
        const auto alias_location =
            location.withPurpose("editing-context-1").region({9, 7, 3, 2}, 2.);
        const auto alias_key =
            nlohmann::json::array({aliased.dump(), "region", 9, 7, 3, 2, 2.}).dump();
        context.disk->setImageFormat(CacheImageFormat::Jpeg60);
        require(context.disk->write(alias_key, fixturePreview()),
                "renderer alias quality fixture failed");
        context.disk->setImageFormat(CacheImageFormat::Png);
        require(
            alias_location.needsSourceRender(),
            "quality query missed an old renderer alias before its first compact-key migration");
    }
    const auto folds = location.withPurpose("page-folds-1");
    require(context.disk->writeMetadata(folds.legacyIdentity(), {{"folds", 3}}) &&
                folds.readMetadata()->at("folds") == 3 &&
                context.disk->readMetadata(folds.identity).has_value(),
            "compact metadata identity did not reuse a legacy fold overlay");
    PreviewDiskStore reopened;
    require(reopened.setDirectory(directory, true) && reopened.read(location.identity),
            "compact key was not reusable after reopening");
    auto compact_only = location;
    compact_only.legacy_identity = []() -> std::string {
        throw std::runtime_error("warm cache serialized a legacy geometry identity");
    };
    require(compact_only.read() && !compact_only.needsSourceRender(),
            "compact preview read or quality check did not use its small identity");
    auto compact_folds = folds;
    compact_folds.legacy_identity = compact_only.legacy_identity;
    require(compact_folds.readMetadata().has_value(),
            "compact fold overlay serialized its old geometry identity");
}

void cropGeometryFreshness(const fs::path &folder) {
    const auto path = folder / "content-crop-revision.png";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar(31, 67, 103)));
    const auto document = documentAt(path);
    PreviewContext context;
    const auto directory = folder / ("crop-revision-" + context.disk->sessionIdentity());
    require(context.disk->setDirectory(directory, true), "crop revision fixture did not open");
    const auto manifest = [&](const std::string &identity) {
        for (const auto &entry : fs::directory_iterator(directory)) {
            if (entry.path().extension() != ".json")
                continue;
            std::ifstream stream(entry.path());
            auto metadata = nlohmann::json::parse(stream);
            if (metadata.at("identity") == identity)
                return std::make_pair(entry.path(), metadata);
        }
        throw std::runtime_error("crop revision manifest was missing");
    };
    RenderOptions options;
    for (const auto crop : {"tight", "loose", "content"})
        for (const bool layer : {false, true}) {
            options.crop = crop;
            options.layer_crops = layer;
            const auto affected = context.location(document, 0, options, {1200, 1600}, {});
            for (const auto &variant :
                 {affected, affected.withPurpose("editing-context-1"),
                  affected.region({1, 2, 5, 6}, 1.5),
                  affected.withPurpose("editing-context-1").region({1, 2, 5, 6}, 1.5)}) {
                require(context.disk->write(variant.legacyIdentity(), fixturePreview(),
                                            {{"bounds", 7}}),
                        "old automatic crop fixture did not write");
                auto previous = manifest(variant.legacyIdentity());
                previous.second.erase("crop_geometry_revision");
                previous.second["content_crop_revision"] = 1;
                {
                    std::ofstream stream(previous.first);
                    stream << previous.second;
                }
                const auto old_payload = directory / previous.second.at("image").get<std::string>();
                require(variant.needsSourceRender(), "old automatic crop did not request refresh");
                nlohmann::json old_metadata;
                require(variant.read(&old_metadata) && old_metadata.at("bounds") == 7 &&
                            variant.needsSourceRender(),
                        "old crop stopped displaying or became fresh during key promotion");
                context.disk->transcodeExisting();
                require(variant.needsSourceRender(),
                        "transcoding marked stale crop geometry as fresh");
                int renders = 0;
                auto fresh = fixturePreview();
                fresh.bgr = cv::Mat(fresh.bgr.size(), CV_8UC3, cv::Scalar(31, 67, 103));
                PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &,
                                       cv::Size, const PipelineCallbacks &) {
                    ++renders;
                    return fresh;
                });
                const auto visible = cache.render(document, 0, options, {1200, 1600}, {}, variant);
                require(renders == 0 &&
                            cv::norm(visible.bgr, fixturePreview().bgr, cv::NORM_INF) == 0,
                        "foreground discarded presumptive old crop pixels");
                const auto refreshed = cache.render(document, 0, options, {1200, 1600}, {}, variant,
                                                    {{"bounds", 11}}, true);
                nlohmann::json fresh_metadata;
                require(
                    renders == 1 && cv::norm(refreshed.bgr, fresh.bgr, cv::NORM_INF) == 0 &&
                        variant.read(&fresh_metadata) && fresh_metadata.at("bounds") == 11 &&
                        !variant.needsSourceRender() && fs::exists(old_payload) &&
                        manifest(variant.identity).second.at("crop_geometry_revision") == 1,
                    "source refresh did not replace stale crop geometry with a retirement grace");
            }
        }
    for (const auto &crop : {std::string{}, std::string{"music"}}) {
        options.crop = crop;
        options.layer_crops = true;
        const auto unaffected = context.location(document, 0, options, {240, 320}, {});
        require(context.disk->write(unaffected.identity, fixturePreview()),
                "unaffected crop fixture did not write");
        auto saved = manifest(unaffected.identity);
        saved.second.erase("crop_geometry_revision");
        {
            std::ofstream stream(saved.first);
            stream << saved.second;
        }
        require(unaffected.read() && !unaffected.needsSourceRender(),
                "crop geometry revision invalidated an unaffected preview");
    }
    for (const auto &[crop, background, stale] :
         std::vector<std::tuple<std::string, std::string, bool>>{
             {"content", "white", true},
             {"content", "transparent", true},
             {"content", "photographed", false},
             {"content-layer", "white", false}}) {
        options.crop = crop;
        options.crop_background = background;
        const auto cached = context.location(document, 0, options, {600, 800}, {});
        require(context.disk->write(cached.identity, fixturePreview()),
                "content crop fixture did not write");
        auto saved = manifest(cached.identity);
        saved.second["crop_geometry_revision"] = 1;
        {
            std::ofstream stream(saved.first);
            stream << saved.second;
        }
        require(cached.read() && cached.needsSourceRender() == stale,
                (crop + " crop with a " + background + " background " +
                 (stale ? "kept its masked pixels" : "rendered again"))
                    .c_str());
        if (!stale)
            continue;
        PreviewCache cache([&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                               const PipelineCallbacks &) { return fixturePreview(); });
        (void)cache.render(document, 0, options, {600, 800}, {}, cached, nullptr, true);
        require(!cached.needsSourceRender() &&
                    manifest(cached.identity).second.at("crop_geometry_revision") == 2,
                "a content box rendered again did not stay fresh");
    }
    options.crop_background = "photographed";
    options.crop = "content";
    const auto damaged = context.location(document, 0, options, {480, 640}, {});
    require(context.disk->write(damaged.identity, fixturePreview()),
            "damaged crop revision fixture did not write");
    auto saved = manifest(damaged.identity);
    saved.second["crop_geometry_revision"] = "obsolete";
    {
        std::ofstream stream(saved.first);
        stream << saved.second;
    }
    require(damaged.read() && damaged.needsSourceRender(),
            "malformed crop revision discarded old pixels or skipped source refresh");
    context.disk->setImageFormat(CacheImageFormat::Jpeg60);
    context.disk->transcodeExisting();
    require(damaged.read() && damaged.needsSourceRender(),
            "format conversion marked a malformed crop revision as fresh");
}

void identities(const fs::path &folder) {
    const auto path = folder / "source.bmp";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar(10, 20, 30)));
    const auto document = documentAt(path);
    PreviewContext context;
    const auto location = [&](const std::shared_ptr<Document> &value, RenderOptions options = {},
                              cv::Size size = {1200, 1600}) {
        return context.location(value, 0, options, size, {}).identity;
    };
    const auto original = location(document);
    const auto serialized = nlohmann::json::parse(original);
    const std::string version = detail::renderCacheVersion();
    require(version.size() == 64 &&
                std::all_of(version.begin(), version.end(),
                            [](unsigned char c) { return std::isxdigit(c); }) &&
                serialized.at("renderer") == version,
            "persistent identity did not include the raster compatibility version");
    require(version != detail::backendValidationVersion(),
            "project validation and raster compatibility still share one version");
    require(version == detail::cacheDigest("dewarper-preview-raster-" +
                                           std::to_string(DEWARPER_PREVIEW_RASTER_EPOCH) + "-" +
                                           releaseVersion()),
            "a new release did not start the previews afresh");
    require(serialized.at("models") == modelsIdentity(),
            "the previews' identity left out where the crop models run, or that they did not load");
    require(location(std::make_shared<Document>(*document)) == original,
            "an identical document clone changed preview identity");
    require(location(documentAt(path)) == original,
            "reopening identical source and geometry changed preview identity");
    document->pages[0].model.curvature += .125;
    require(location(document) != original, "in-place geometry edit reused a memoized identity");
    document->pages[0].model.curvature -= .125;
    require(location(document) == original, "restoring geometry did not restore its identity");
    const auto different = [&](const std::function<void(Document &)> &edit) {
        auto changed = std::make_shared<Document>(*document);
        edit(*changed);
        require(location(changed) != original, "a document edit reused stale preview identity");
    };
    different([](Document &d) { d.pages[0].model.curvature += .1; });
    different([](Document &d) { d.pages[0].custom_crop = std::array<double, 4>{1, 2, 3, 4}; });
    different([](Document &d) { d.pages[0].custom_crop_active = true; });
    different([](Document &d) { d.pages[0].model.diagnostics["geometry"] = 7; });
    different([](Document &d) { d.assessment["kind"] = "music"; });
    different([](Document &d) { d.image.automatic_quarter_turns = 1; });
    different([](Document &d) { d.source_frame = 1; });
    different([](Document &d) {
        ControlPoint point;
        point.position = {1, 2};
        d.pages[0].controls.push_back(point);
    });
    const std::vector<std::function<void(RenderOptions &)>> changes = {
        [](auto &o) { o.width = 500; },
        [](auto &o) { o.height += .25; },
        [](auto &o) { o.scale += .5; },
        [](auto &o) { o.crop = "page"; },
        [](auto &o) { o.diagnostic = !o.diagnostic; },
        [](auto &o) { o.extra_crop_margin += 10; },
        [](auto &o) { o.quarter_turns = 1; },
        [](auto &o) { o.layer_crops = !o.layer_crops; },
        [](auto &o) { o.content_handwriting = !o.content_handwriting; },
        [](auto &o) { o.crop_background = "paper"; },
        [](auto &o) { o.synthesize_paper = !o.synthesize_paper; }};
    for (const auto &change : changes) {
        RenderOptions options;
        change(options);
        require(location(document, options) != original, "render settings reused stale identity");
    }
    require(location(document, {}, {600, 800}) != original,
            "preview dimensions reused stale identity");
    PipelineCallbacks stopped;
    stopped.cancelled = [] { return true; };
    bool cancelled = false;
    try {
        context.location(document, 0, {}, {1200, 1600}, stopped);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "persistent identity ignored cancellation");
    changeSourcePreservingMtime(path);
    bool stale = false;
    try {
        location(document);
    } catch (const std::exception &) {
        stale = true;
    }
    require(stale, "same-size source edit with restored mtime reused a stale preview");
}

void sharedSourceVerification(const fs::path &folder) {
    const auto path = folder / "shared-verification.bmp";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar(31, 71, 127)));
    const auto document = documentAt(path);
    PreviewContext context;
    context.disk->suspend();
    std::mutex mutex;
    std::condition_variable ready;
    bool hashed = false, release = false;
    std::atomic<bool> cancelled{false};
    std::atomic<int> follower_checks{0};
    const auto before = source_hashes.load();
    after_source_hash = [&] {
        std::unique_lock<std::mutex> lock(mutex);
        hashed = true;
        ready.notify_all();
        ready.wait(lock, [&] { return release; });
    };
    const auto locate = [&](bool leader) {
        PipelineCallbacks callbacks;
        callbacks.cancelled = [&] {
            if (!leader)
                ++follower_checks;
            return leader && cancelled.load();
        };
        try {
            return context.location(document, 0, {}, {1200, 1600}, callbacks).identity;
        } catch (const OperationCancelled &) {
            return std::string();
        }
    };
    auto leader = std::async(std::launch::async, [&] { return locate(true); });
    {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [&] { return hashed; });
    }
    auto follower = std::async(std::launch::async, [&] { return locate(false); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (follower_checks.load() < 2 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool joined = follower_checks.load() >= 2;
    cancelled = true;
    {
        std::lock_guard<std::mutex> lock(mutex);
        release = true;
    }
    ready.notify_all();
    const auto leader_result = leader.get();
    const auto follower_result = follower.get();
    after_source_hash = {};
    require(joined && leader_result.empty() && !follower_result.empty(),
            "canceling the source-verification leader canceled a surviving request");
    require(source_hashes.load() == before + 1,
            "simultaneous preview requests hashed the same unchanged source more than once");
    require(context.location(document, 0, {}, {240, 320}, {}).identity.size() > 0 &&
                source_hashes.load() == before + 1,
            "shared verification was not retained for a later preview size");
    changeSourcePreservingMtime(path);
    const auto stale_before = source_hashes.load();
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool rejected = false;
        try {
            context.location(document, 0, {}, {1200, 1600}, {});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "failed shared source verification became a cache hit");
    }
    require(source_hashes.load() == stale_before + 2,
            "failed source verification was cached as successful");
}

void sourceVerificationReceipts(const fs::path &folder) {
    const auto path = folder / "verified-source.bmp";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar(45, 90, 120)));
    const auto document = documentAt(path);
    PreviewDiskStore names;
    const auto project = folder / ("verification-" + names.sessionIdentity() + ".dewarper");
    auto directory = project;
    directory += "_cache";
    const auto locate = [&](PreviewContext &context, const PipelineCallbacks &callbacks = {}) {
        return context.location(document, 0, {}, {1200, 1600}, callbacks);
    };
    const auto reopen = [&] {
        auto context = std::make_unique<PreviewContext>();
        context->setProject(project, true);
        return context;
    };
    const auto read_manifest = [](const fs::path &file) {
        std::ifstream input(file);
        return nlohmann::json::parse(input);
    };
    auto context = reopen();
    const auto before = source_hashes.load();
    const auto original = locate(*context).identity;
    require(source_hashes == before + 1, "first source verification did not hash its contents");
    require(locate(*context).identity == original && source_hashes == before + 1,
            "same-context verification repeated the source hash");
    fs::path initial_manifest;
    for (const auto &entry : fs::directory_iterator(directory))
        if (entry.path().extension() == ".json")
            initial_manifest = entry.path();
    require(!initial_manifest.empty(), "source verification did not persist a receipt");
    const auto receipt = read_manifest(initial_manifest);
    const auto receipt_key = nlohmann::json::parse(receipt.at("identity").get<std::string>());
    require(receipt_key.at("purpose") == "source-verification-1" &&
                receipt_key.at("source") == fs::weakly_canonical(path).generic_u8string(),
            "source receipt did not bind its canonical path");
    context = reopen();
    require(locate(*context).identity == original && source_hashes == before + 1 &&
                analysisPixelsIfLoaded(*document).empty(),
            "reopening a verified source repeated hashing or decoded its pixels");

    const auto modified = fs::last_write_time(path);
    fs::last_write_time(path, modified + std::chrono::seconds(2));
    require(locate(*context).identity == original && source_hashes == before + 2,
            "changed source metadata did not trigger fresh verification");
    require(read_manifest(initial_manifest).at("retired_at").get<std::int64_t>() > 0,
            "superseded source verification receipt was not retired");
    fs::path current_manifest;
    for (const auto &entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() != ".json")
            continue;
        const auto value = read_manifest(entry.path());
        if (value.value("retired_at", std::int64_t(0)) == 0)
            current_manifest = entry.path();
    }
    require(!current_manifest.empty(), "fresh source receipt was not active");
    const auto current_receipt = read_manifest(current_manifest);
    const auto current_identity = current_receipt.at("identity").get<std::string>();
    require(context->disk->writeMetadata(current_identity, {{"format", "invalid"}}),
            "could not damage source verification fixture");
    context = reopen();
    locate(*context);
    require(source_hashes == before + 3, "invalid receipt bypassed source verification");
    context = reopen();
    locate(*context);
    require(source_hashes == before + 3, "invalid receipt was not repaired");

    PipelineCallbacks cancel;
    int cancel_checks = 0;
    cancel.cancelled = [&] { return ++cancel_checks == 2; };
    context = reopen();
    bool cancelled = false;
    try {
        locate(*context, cancel);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled && source_hashes == before + 3,
            "persisted source verification ignored cancellation");

    fs::remove(current_manifest);
    context = reopen();
    locate(*context);
    require(source_hashes == before + 4, "missing receipt bypassed source verification");

    const auto change_source = [&] { changeSourcePreservingMtime(path); };
    change_source();
    context = reopen();
    bool stale = false;
    try {
        locate(*context);
    } catch (const std::runtime_error &) {
        stale = true;
    }
    require(stale && source_hashes == before + 5,
            "reopened context trusted a changed source with restored size and mtime");

    change_source();
    context = reopen();
    context->disk->suspend();
    after_source_hash = change_source;
    bool changing = false;
    try {
        locate(*context);
    } catch (const SourceChanged &) {
        changing = true;
    }
    after_source_hash = {};
    require(changing && source_hashes == before + 8,
            "source change during hashing was not detected by the final stamp check");

    change_source();
    context = reopen();
    locate(*context);
    const auto before_receipt_race = source_hashes.load();
    context = reopen();
    int reads = 0;
    PipelineCallbacks concurrent_edit;
    concurrent_edit.cancelled = [&] {
        if (++reads == 2)
            change_source();
        return false;
    };
    stale = false;
    try {
        locate(*context, concurrent_edit);
    } catch (const std::runtime_error &) {
        stale = true;
    }
    require(stale && source_hashes == before_receipt_race + 1,
            "source change while reading its receipt was not detected");
}

void plansAcrossReopening(const fs::path &folder) {
    cv::Mat image(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
    cv::rectangle(image, {70, 50}, {630, 850}, cv::Scalar(210, 225, 235), cv::FILLED);
    for (int row = 0; row < 14; ++row)
        cv::putText(image, "REOPENED " + std::to_string(row), {110, 120 + row * 50},
                    cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(30), 2, cv::LINE_AA);
    const auto source = folder / "reopened-plans.bmp";
    cv::imwrite(source.string(), image);
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    PreviewDiskStore names;
    const auto path = folder / ("reopened-" + names.sessionIdentity() + ".dewarper");
    Project made;
    made.images.emplace_back(std::make_shared<Document>(openDocument(source, analysis)));
    saveProject(path, made);
    RenderOptions loose;
    loose.crop = "loose";
    const auto reopen = [&] {
        auto context = std::make_shared<PreviewContext>();
        context->setProject(path, true);
        auto project = loadProject(path, {}, {}, {}, ProjectGeometryValidation::OnUse);
        return std::make_pair(context, project.images.at(0).document);
    };

    const auto [first, planned_document] = reopen();
    const auto planned = planCanvas(*planned_document, 0, loose).report();
    first->keepPlan(planned_document, 0, loose, {});

    const auto [second, reopened] = reopen();
    const auto hashes = source_hashes.load();
    second->keepPlan(reopened, 0, loose, {});
    require(savedPlan(*reopened, 0, loose) && planCanvas(*reopened, 0, loose).report() == planned &&
                analysisPixelsIfLoaded(*reopened).empty() && source_hashes == hashes,
            "a reopened project did not restore its saved plan without reading its source");

    changeSourcePreservingMtime(source);
    const auto [third, changed] = reopen();
    third->keepPlan(changed, 0, loose, {});
    bool refused = false;
    try {
        (void)planCanvas(*changed, 0, loose);
    } catch (const Error &) {
        refused = true;
    }
    require(!savedPlan(*changed, 0, loose) && refused && source_hashes == hashes + 1,
            "a source changed under the same size and time kept its saved plan");
}

void sourceAccessHintParsing(const fs::path &folder) {
    require(
        sourceAccessHints(
            R"({"active_source":{"path":"/Desktop/current.tif"},"format":"dewarper-project","gui_state":{)") ==
            std::vector<fs::path>{"/Desktop/current.tif"},
        "a truncated project prefix lost its recognized active source");
    const std::string recognized =
        R"({"format":"dewarper-project","active_source":{"path":"/Desktop/current.tif"},"other":")";
    for (const auto *partial : {"unfinished", "escape\\", "unicode\\u0", "utf8\xc3"})
        require(sourceAccessHints(recognized + partial) ==
                    std::vector<fs::path>{"/Desktop/current.tif"},
                "a truncated unrelated string lost an earlier valid source hint");
    require(
        sourceAccessHints(R"({"active_source":{"path":"/Desktop/current.tif"},"format":)").empty(),
        "an unrecognized project prefix exposed a source hint");
    const auto escaped = sourceAccessHints(
        R"({"format":"dewarper-project","active_source":{"path":"/Desktop/a\"b\u00e9.tif"}})");
    require(escaped == std::vector<fs::path>{fs::u8path("/Desktop/a\"b\xc3\xa9.tif")},
            "source hint parsing did not decode JSON escapes and UTF-8");

    const auto pending = sourceAccessHints(R"({
        "format":"dewarper-project",
        "gui_state":{
            "pending_images":[
                {"source":"/Desktop/first.tif"},
                {"source":"/Desktop/second.tif"},
                {"source":"/Documents/pending.tif","nested":{"source":"/fake/one.tif"}}
            ],
            "selected_pending_image":{"source":"/Downloads/selected.tif"}
        },
        "other":{"active_source":{"path":"/fake/two.tif"}},
        "active_source":{"nested":{"path":"/fake/three.tif"}},
        "images":[{"source":"/fake/four.tif"}]
    })");
    require(pending == std::vector<fs::path>{"/Desktop/first.tif", "/Documents/pending.tif",
                                             "/Downloads/selected.tif"},
            "pending source hints were not grouped or included nested lookalikes");
    require(
        sourceAccessHints(
            R"({"format":"dewarper-project","gui_state":{"pending_images":[{"source":"/Desktop/pending.tif"},)") ==
            std::vector<fs::path>{"/Desktop/pending.tif"},
        "a pending-only truncated project supplied no access hint");
    for (
        const auto *invalid :
        {R"({"active_source":{"path":"/Desktop/current.tif"},"format":"unrelated"})",
         R"({"format":"dewarper-project","format":"unrelated","active_source":{"path":"/Desktop/current.tif"}})",
         R"({"format":false,"active_source":{"path":"/Desktop/current.tif"}})",
         R"({"nested":{"format":"dewarper-project"},"active_source":{"path":"/Desktop/current.tif"}})",
         R"({"format":"dewarper-project","active_source":[{"path":"/Desktop/current.tif"}]})",
         R"({"format":"dewarper-project","active_source":{"path":"/Desktop/a\u0000b.tif"}})",
         R"({"format":"dewarper-project","active_source":{"path":42}})",
         R"({"format":"dewarper-project","active_source":{"path":"/Desktop/current.tif"},@bad})"})
        require(sourceAccessHints(invalid).empty(),
                "invalid or unrelated metadata exposed a source access hint");
    require(
        sourceAccessHints(
            R"({"format":"dewarper-session","source":{"absolute_path":"/Desktop/session.tif"},"active_source":{"path":"/fake/project.tif"}})") ==
            std::vector<fs::path>{"/Desktop/session.tif"},
        "session source hints used project-only metadata");
    require(sourceAccessHints(
                R"({"format":"dewarper-project","source":{"absolute_path":"/fake/session.tif"}})")
                .empty(),
            "project source hints used session-only metadata");

    nlohmann::json many = {{"format", "dewarper-project"},
                           {"gui_state", {{"pending_images", nlohmann::json::array()}}}};
    for (int i = 0; i < 100; ++i)
        many["gui_state"]["pending_images"].push_back(
            {{"source", "/folder-" + std::to_string(i) + "/image.tif"}});
    require(sourceAccessHints(many.dump()).size() == 8,
            "early source hints exceeded their bounded representative count");
    const auto oversized = std::string(R"({"format":"dewarper-project","padding":")") +
                           std::string(1 << 16, 'x') +
                           R"(","active_source":{"path":"/Desktop/late.tif"}})";
    require(sourceAccessHints(oversized).empty(),
            "source hints parsed past the bounded project prefix");

    const auto source = folder / "hint-source.tif";
    std::ofstream(source, std::ios::binary).put('x');
    BatchProject project;
    project.pending_images.push_back({source});
    project.storePendingImages();
    project.gui_state["selected_pending_image"] = {{"source", source.generic_u8string()}};
    const auto saved = folder / "access-hints.dewarper";
    saveProject(saved, project);
    require(sourceAccessHints(readProjectText(saved, 1 << 16)) == std::vector<fs::path>{source},
            "a compressed saved project did not expose its pending source hint");
}

void sourceAccessPreflight(const fs::path &folder) {
    const std::vector<fs::path> roots = {"/home/person/Desktop", "/home/person/Documents",
                                         "/home/person/Downloads"};
    BatchProject project;
    for (int i = 0; i < 2001; ++i)
        project.pending_images.push_back({roots[0] / (std::to_string(i) + ".tif")});
    const auto selected = project.pending_images[1042].source;
    project.pending_images.push_back({roots[1] / "score.tif"});
    project.pending_images.push_back({roots[2] / "source.tif"});
    project.pending_images.push_back({"/Volumes/Images/one.tif"});
    project.pending_images.push_back({"/Volumes/Images/two.tif"});
    project.pending_images.push_back({"/Volumes/Backup/three.tif"});
    project.pending_images.push_back({"/unprotected/source.tif"});
    project.pending_images.push_back({"/home/person/Desktop-old/source.tif"});
    std::vector<fs::path> reads;
    const auto read = [&](const fs::path &path) {
        reads.push_back(path);
        return true;
    };
    preflightSourceAccess(project, selected, roots, read);
    require(reads.size() == 5 && reads.front() == selected,
            "large-project access preflight did not check selected source first and group roots");
    reads.clear();
    preflightSourceAccess(project, "/unprotected/selected.tif", roots, read);
    require(reads.size() == 6 && reads.front() == "/unprotected/selected.tif",
            "an unprotected selected source was not checked");
    reads.clear();
    preflightSourceAccess(project, selected, roots, [&](const fs::path &path) {
        reads.push_back(path);
        return path != selected;
    });
    require(reads.size() == 6 && reads[1] == project.pending_images.front().source,
            "a missing representative suppressed the remaining source access check");
    reads.clear();
    preflightSourceAccess(project, {}, roots, read);
    require(reads.size() == 5 && reads.front() == project.pending_images.front().source,
            "pending-only project access preflight skipped its initial image");
    PipelineCallbacks cancelled;
    cancelled.cancelled = [] { return true; };
    bool stopped = false;
    reads.clear();
    try {
        preflightSourceAccess(project, selected, roots, read, cancelled);
    } catch (const OperationCancelled &) {
        stopped = true;
    }
    require(stopped && reads.empty(), "cancelled project preflight accessed sources");
    reads.clear();
    bool stopped_by_denial = false;
    try {
        preflightSourceAccess(project, selected, roots, [&](const fs::path &path) -> bool {
            reads.push_back(path);
            if (path == selected)
                throw fs::filesystem_error("access denied", path,
                                           std::make_error_code(std::errc::permission_denied));
            return true;
        });
    } catch (const fs::filesystem_error &) {
        stopped_by_denial = true;
    }
    require(!stopped_by_denial && reads.size() == 6 &&
                reads[1] == project.pending_images.front().source,
            "a source the system refused stopped the access check, or the project's opening");

    const auto source = folder / "access-source.png";
    cv::imwrite(source.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar::all(240)));
    const auto document = documentAt(source);
    PreviewContext cached;
    cached.location(document, 0, {}, {1200, 1600}, {});
    PreviewContext warm;
    warm.disk = cached.disk;
    BatchProject single;
    single.images.emplace_back(document);
    std::size_t source_reads = 0;
    const auto hashes = source_hashes.load();
    preflightSourceAccess(single, {}, {}, [&](const fs::path &path) {
        std::ifstream input(path, std::ios::binary);
        char byte;
        input.get(byte);
        require(bool(input), "preflight did not read the temporary source");
        ++source_reads;
        return true;
    });
    warm.location(document, 0, {}, {1200, 1600}, {});
    require(source_reads == 1 && source_hashes == hashes &&
                analysisPixelsIfLoaded(*document).empty(),
            "warm verification receipt suppressed source access or required a full hash/decode");
}

void persistenceAndFallback(const fs::path &folder) {
    const auto path = folder / "persistent-source.png";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar(30, 20, 10)));
    const auto project = folder / "project.dewarper";
    const auto expected = fixturePreview();
    {
        PreviewContext context;
        context.setProject(project, true);
        const auto document = documentAt(path);
        const auto location = context.location(document, 0, {}, {1200, 1600}, {});
        require(context.disk->write(location.identity, expected), "preview persistence failed");
    }
    int renders = 0;
    const auto render = [&](const Document &, std::size_t, const RenderOptions &, cv::Size,
                            const PipelineCallbacks &) {
        ++renders;
        return expected;
    };
    PreviewCacheOptions limits;
    limits.memory_bytes = 0;
    PreviewCache cache(render, limits);
    {
        PreviewContext reopened;
        reopened.setProject(project, true);
        const auto document = documentAt(path);
        const auto location = reopened.location(document, 0, {}, {1200, 1600}, {});
        const auto restored = cache.render(document, 0, {}, {1200, 1600}, {}, location);
        require(renders == 0 && cv::norm(expected.bgr, restored.bgr, cv::NORM_INF) == 0 &&
                    restored.source && restored.source->document == document,
                "project reopen required source rendering or lost its document");
    }
    const auto occupied = folder / "unwritable.dewarper_cache";
    std::ofstream(occupied) << "not a directory";
    PreviewContext fallback;
    fallback.setProject(folder / "unwritable.dewarper", true);
    const auto document = documentAt(path);
    const auto location = fallback.location(document, 0, {}, {1200, 1600}, {});
    (void)cache.render(document, 0, {}, {1200, 1600}, {}, location);
    (void)cache.render(document, 0, {}, {1200, 1600}, {}, location);
    require(renders == 1 && fs::file_size(occupied) == 15,
            "unavailable project cache did not use temporary previews or changed the blocker");
}
void foldOverlayPersistence(const fs::path &folder) {
    const auto path = folder / "fold-source.png";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar::all(240)));
    const auto document = documentAt(path);
    const auto context = std::make_shared<PreviewContext>();
    PageFoldsView expected;
    expected.lines = {{{1., 2.}, {3., 4.}}};
    expected.controls = {{{0, {1., 2.}}, {1, {3., 4.}}}};
    expected.automatic = expected.resettable = true;
    const auto saved = serializePageFoldsView(expected);
    auto location = context->location(document, 0, {}, {1, 1}, {});
    auto identity = nlohmann::json::parse(location.identity);
    identity["purpose"] = "page-folds-1";
    require(location.store->writeMetadata(identity.dump(), saved), "fold overlay was not cached");
    const auto restored = pageFoldsView(document, 0, {}, context);
    require(serializePageFoldsView(*restored) == saved && restored->document.lock() == document &&
                restored->page == 0 && analysisPixelsIfLoaded(*document).empty(),
            "cached fold overlay was changed or decoded its source");
    for (const auto &change : std::vector<std::function<void(nlohmann::json &)>>{
             [](auto &v) { v["controls"][0][0][0] = kMaximumFoldPoints; },
             [](auto &v) { v["controls"][0][1][0] = 0; },
             [](auto &v) { v["lines"][0][0] = {1., 2., 3.}; },
             [](auto &v) { v["lines"][0][0][0] = nullptr; }}) {
        auto invalid = saved;
        change(invalid);
        PageFoldsView destination;
        bool rejected = false;
        try {
            restorePageFoldsView(destination, invalid);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "corrupt fold overlay was accepted");
    }
    PipelineCallbacks stopped;
    stopped.cancelled = [] { return true; };
    bool cancelled = false;
    try {
        pageFoldsView(document, 0, stopped, context);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "cached fold overlay ignored cancellation");
    for (const auto revision : {nlohmann::json(nullptr), nlohmann::json("obsolete")}) {
        auto legacy = saved;
        if (revision.is_null())
            legacy.erase("algorithm_revision");
        else
            legacy["algorithm_revision"] = revision;
        require(location.store->writeMetadata(identity.dump(), legacy),
                "legacy fold fixture was not cached");
        const auto refreshed = pageFoldsView(document, 0, {}, context);
        const auto refreshed_metadata = location.store->readMetadata(identity.dump());
        require(refreshed->lines.empty() && !refreshed->automatic && refreshed_metadata &&
                    refreshed_metadata->at("algorithm_revision") == kPageFoldsViewRevision,
                "stale or malformed fold revision prevented fresh automatic overlays");
    }
}
void compatibleRasterVersions(const fs::path &folder) {
    const auto path = folder / "compatible-source.png";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar::all(230)));
    const auto document = documentAt(path);
    PreviewContext context;
    const auto current = context.location(document, 0, {}, {1200, 1600}, {}).identity;
    const auto key = nlohmann::json::parse(current);
    const auto fixture = fixturePreview();
    PreviewDiskStore unknown;
    auto unverified = key;
    unverified["renderer"] = "unknown-renderer";
    require(unknown.write(unverified.dump(), fixture) && !unknown.read(current),
            "unverified renderer version was reused");
    for (const auto version : detail::compatibleRenderCacheVersions()) {
        PreviewDiskStore disk;
        auto old = key;
        old["renderer"] = std::string(version);
        const bool legacy =
            version == "91a5889b56d8b6b5f22da15aa178a3ca461bc8eb99f2514017579a11524be489";
        if (legacy) {
            old.erase("purpose");
            old.erase("page");
        }
        const nlohmann::json metadata = {{"editing", "unchanged"}};
        require(disk.write(old.dump(), fixture, metadata), "compatible preview was not written");
        nlohmann::json restored_metadata;
        const auto restored = disk.read(current, &restored_metadata);
        require(restored && cv::norm(restored->bgr, fixture.bgr, cv::NORM_INF) == 0 &&
                    restored_metadata == metadata,
                "compatible renderer did not reuse its pixels and metadata");
        const auto region = nlohmann::json::array({current, "region", 1, 2, 12, 8, .5});
        auto old_region = region;
        old_region[0] = old.dump();
        require(disk.write(old_region.dump(), fixture, metadata) && disk.read(region.dump()),
                "compatible regional detail preview was not reused");
        for (std::size_t field = 2; field < region.size(); ++field) {
            auto changed = region;
            changed[field] = region[field].get<double>() + 1.;
            require(!disk.read(changed.dump()), "different detail coordinates reused old pixels");
        }
        for (const auto &change : std::vector<std::function<void(nlohmann::json &)>>{
                 [](auto &v) { v["renderer"] = "unknown-renderer"; },
                 [](auto &v) { v["source"] = "changed-source"; },
                 [](auto &v) { v["geometry"] = "changed-geometry"; },
                 [](auto &v) { v["render"][3] = "different-crop"; },
                 [](auto &v) { v["maximum"] = {300, 400}; },
                 [](auto &v) { v["purpose"] = "page-folds-1"; }}) {
            auto changed = key;
            change(changed);
            require(!disk.read(changed.dump()), "incompatible preview was reused");
        }
        auto editing = key;
        editing["purpose"] = "editing-context-1";
        require(!disk.read(editing.dump()), "ordinary preview was reused as editing metadata");
        if (!legacy) {
            auto old_editing = editing;
            old_editing["renderer"] = std::string(version);
            require(disk.write(old_editing.dump(), fixture, metadata) && disk.read(editing.dump()),
                    "compatible editing-context metadata was not reused");
        }
        auto newer = fixture;
        newer.bgr = cv::Mat(fixture.bgr.size(), CV_8UC3, cv::Scalar::all(1));
        require(disk.write(current, newer), "current preview was not written");
        const auto preferred = disk.read(current);
        require(preferred && cv::norm(preferred->bgr, newer.bgr, cv::NORM_INF) == 0,
                "legacy preview took precedence over a current entry");
    }
}
void legacyPreviewRetirement(const fs::path &folder) {
    constexpr std::string_view legacy_version =
        "91a5889b56d8b6b5f22da15aa178a3ca461bc8eb99f2514017579a11524be489";
    const auto &versions = detail::compatibleRenderCacheVersions();
    if (std::find(versions.begin(), versions.end(), legacy_version) == versions.end())
        return;
    const auto path = folder / "retirement-source.png";
    cv::imwrite(path.string(), cv::Mat(16, 24, CV_8UC3, cv::Scalar::all(210)));
    const auto document = documentAt(path);
    PreviewContext context;
    const auto current = context.location(document, 0, {}, {1200, 1600}, {}).identity;
    auto legacy = nlohmann::json::parse(current);
    legacy["renderer"] = std::string(legacy_version);
    legacy.erase("page");
    legacy.erase("purpose");
    const auto directory = folder / ("legacy-retirement-" + context.disk->sessionIdentity());
    PreviewDiskStore initial;
    initial.setImageFormat(CacheImageFormat::Jpeg80);
    require(initial.setDirectory(directory, true) && initial.write(legacy.dump(), fixturePreview()),
            "legacy retirement fixture was not written");
    fs::path manifest;
    for (const auto &entry : fs::directory_iterator(directory))
        if (entry.path().extension() == ".json")
            manifest = entry.path();
    const auto read_metadata = [&] {
        std::ifstream input(manifest);
        return nlohmann::json::parse(input);
    };
    const auto before = read_metadata();
    const auto payload = directory / before.at("image").get<std::string>();
    const auto payload_hash = fileContentsFingerprint(payload);
    require(initial.read(current).has_value(), "legacy retirement fixture was not reused");
    const auto grouped = read_metadata();
    require(grouped.at("compatibility_group").at(2) == 0 &&
                grouped.at("image") == before.at("image") &&
                fileContentsFingerprint(payload) == payload_hash,
            "legacy group adoption rewrote its compressed pixels");
    PreviewDiskStore reopened;
    require(reopened.setDirectory(directory, true) && reopened.read(current),
            "legacy group was not restored after reopening");
    reopened.setImageFormat(CacheImageFormat::Jpeg60);
    reopened.transcodeExisting();
    require(reopened.needsSourceRender(legacy.dump()) && read_metadata().at("quality") == 80,
            "legacy JPEG was recompressed without an original-source render");
    require(reopened.write(legacy.dump(), fixturePreview()),
            "legacy quality refresh could not publish original pixels");
    const auto transcoded = read_metadata();
    require(transcoded.at("quality") == 60 &&
                transcoded.at("compatibility_group") == grouped.at("compatibility_group"),
            "cache recompression discarded the legacy retirement group");
    const auto transcoded_payload = directory / transcoded.at("image").get<std::string>();
    const auto transcoded_hash = fileContentsFingerprint(transcoded_payload);
    document->pages[0].model.curvature += .125;
    const auto replacement = context.location(document, 0, {}, {1200, 1600}, {}).identity;
    require(reopened.write(replacement, fixturePreview()), "replacement preview was not written");
    require(read_metadata().at("retired_at").get<std::int64_t>() > 0 &&
                fileContentsFingerprint(transcoded_payload) == transcoded_hash,
            "superseded legacy preview did not enter normal retirement");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("usage: preview-context-check scratch-directory");
        const fs::path folder = argv[1];
        fs::create_directories(folder);
        digestVectors();
        compactLegacyKeys(folder);
        cropGeometryFreshness(folder);
        identities(folder);
        sourceVerificationReceipts(folder);
        sharedSourceVerification(folder);
        plansAcrossReopening(folder);
        sourceAccessHintParsing(folder);
        sourceAccessPreflight(folder);
        persistenceAndFallback(folder);
        foldOverlayPersistence(folder);
        compatibleRasterVersions(folder);
        legacyPreviewRetirement(folder);
        std::cout << "preview context identity/persistence checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
