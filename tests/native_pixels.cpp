#include "dewarper/pipeline.hpp"
#include "dewarper/page_folds.hpp"
#include "../src/cache_memory.hpp"
#include "../src/pipeline_internal.hpp"
#include "../src/source_pyramid.hpp"
#include "../src/source_stamp.hpp"
#include <future>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool identical(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
}
void sourceIdentityChecks(const fs::path &folder) {
    const auto path = folder / "source-identity.bmp";
    const auto session = folder / "source-identity.dewarper";
    cv::imwrite(path.string(), cv::Mat(64, 64, CV_8UC3, cv::Scalar::all(245)));
    AnalysisOptions options;
    options.music = false;
    options.page_count = 1;
    options.orientation = 0;
    auto original = openDocument(path, options);
    require(original.image.source_identity && original.image.source_identity->fingerprint.empty(),
            "initial decoding hashed the source before a fingerprint was needed");
    const auto fingerprint = correctedFromFingerprint(original);
    require(fingerprint.has_value(), "initial decode did not retain its source identity");
    saveSession(session, original);
    const auto inspection = inspectImageSource(path, false);
    const auto before = detail::sourceStamp(path);
    for (int attempt = 0; attempt != 100; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cv::imwrite(path.string(), cv::Mat(64, 64, CV_8UC3, cv::Scalar::all(205)));
        fs::last_write_time(path, before.modified);
        if (detail::sourceStamp(path) != before)
            break;
    }
    require(detail::sourceStamp(path) != before && fs::file_size(path) == before.size,
            "source-change fixture did not preserve size or change native identity");
    require(!inspection->matches(path), "inspection reused a changed source with restored mtime");
    bool rejected = false;
    try {
        (void)loadSession(session);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "eager session load accepted changed bytes with restored mtime");
    rejected = false;
    try {
        releasePixels(original);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected && !original.pixel_store &&
                correctedFromFingerprint(original) == fingerprint &&
                sourceImage(original).bgr.at<cv::Vec3b>(0, 0)[0] == 245,
            "pixel release rebound old geometry to a replacement file");
    saveSession(session, original);
    rejected = false;
    try {
        (void)loadSession(session);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "saving old geometry adopted a replacement source fingerprint");

    auto unpublished = openDocument(path, options);
    const auto unpublished_stamp = detail::sourceStamp(path);
    for (int attempt = 0; attempt != 100; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        cv::imwrite(path.string(), cv::Mat(64, 64, CV_8UC3, cv::Scalar::all(165)));
        fs::last_write_time(path, unpublished_stamp.modified);
        if (detail::sourceStamp(path) != unpublished_stamp)
            break;
    }
    require(detail::sourceStamp(path) != unpublished_stamp &&
                fs::file_size(path) == unpublished_stamp.size &&
                fs::last_write_time(path) == unpublished_stamp.modified,
            "unverified replacement fixture did not preserve size and mtime");
    rejected = false;
    try {
        releasePixels(unpublished);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected && !unpublished.pixel_store &&
                unpublished.image.source_identity->fingerprint.empty() &&
                sourceImage(unpublished).bgr.at<cv::Vec3b>(0, 0)[0] == 205,
            "deferred verification adopted replacement bytes or discarded original pixels");

    const auto linked_path = folder / "source-hardlink.png";
    const auto alias_path = folder / "source-hardlink-alias.png";
    fs::remove(alias_path);
    cv::Mat linked_pixels(60, 90, CV_8UC3, cv::Scalar(14, 81, 233));
    cv::rectangle(linked_pixels, {12, 8, 20, 17}, cv::Scalar(211, 22, 63), cv::FILLED);
    cv::imwrite(linked_path.string(), linked_pixels);
    auto linked = openDocument(linked_path, options);
    require(linked.image.source_identity->fingerprint.empty(),
            "hard-link fixture already had a fingerprint");
    const auto decoded_stamp = linked.image.source_identity->stamp;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    fs::create_hard_link(linked_path, alias_path);
    require(detail::sourceStamp(linked_path) != decoded_stamp,
            "hard-link fixture did not change the native source stamp");
    releasePixels(linked);
    require(linked.pixel_store && correctedFromFingerprint(linked).has_value(),
            "unchanged hard-linked pixels were not verified before release");
    releaseIdlePixels();
    require(identical(sourceImage(linked).bgr, linked_pixels),
            "verified hard-linked source did not reload the original pixels");

    Document unverified;
    unverified.source_path = path;
    unverified.image.bgr = cv::Mat(64, 64, CV_8UC3, cv::Scalar::all(100));
    unverified.analysis_bgr = unverified.image.bgr;
    cv::cvtColor(unverified.image.bgr, unverified.gray, cv::COLOR_BGR2GRAY);
    releasePixels(unverified);
    require(!unverified.pixel_store && !unverified.image.bgr.empty(),
            "unverified caller-provided pixels became a reloadable source");
}
void idlePixelCleanup(const fs::path &folder) {
    const auto path = folder / "idle-pixels.png";
    const cv::Mat pixels(80, 120, CV_8UC3, cv::Scalar(21, 83, 157));
    cv::imwrite(path.string(), pixels);
    setPixelMemoryBudget(std::size_t(2) << 30);
    const auto baseline = detail::CacheMemory::instance().retainedBytes();
    const auto bytes = pixels.total() * 4;
    Document document;
    document.source_path = path;
    document.image = readImage(path, 0, 0);
    document.analysis_bgr = document.image.bgr;
    cv::cvtColor(document.image.bgr, document.gray, cv::COLOR_BGR2GRAY);
    releasePixels(document);
    std::vector<Document> copies(20, document);
    require(detail::CacheMemory::instance().retainedBytes() == baseline + bytes,
            "document copies duplicated source pixels or double-counted aliased analysis");
    releaseIdlePixels();
    require(analysisPixelsIfLoaded(document).empty() &&
                detail::CacheMemory::instance().retainedBytes() == baseline,
            "idle cleanup retained unreferenced source/analysis/gray pixels");

    auto source = sourceImage(copies.front()).bgr;
    auto analysis = analysisPixels(copies.back());
    auto gray = grayPixels(document);
    const auto *decoded = source.data;
    require(source.data == analysis.data, "unscaled analysis did not share source storage");
    releaseIdlePixels();
    require(analysisPixelsIfLoaded(document).data == decoded &&
                sourceImage(copies.back()).bgr.data == decoded && identical(source, pixels),
            "idle cleanup detached an active decode or corrupted its snapshot");
    source.release();
    analysis.release();
    releaseIdlePixels();
    require(sourceImage(document).bgr.data == decoded,
            "an active grayscale reader caused a duplicate source decode");
    gray.release();
    releaseIdlePixels();
    require(analysisPixelsIfLoaded(copies.front()).empty() &&
                detail::CacheMemory::instance().retainedBytes() == baseline,
            "pixels stayed loaded after their last active reader finished");

    source = sourceImage(document).bgr;
    setPixelMemoryBudget(0);
    releaseIdlePixels();
    require(analysisPixelsIfLoaded(document).empty() && identical(source, pixels) &&
                detail::CacheMemory::instance().retainedBytes() ==
                    baseline + pixels.total() * pixels.elemSize(),
            "retired active pixels were freed or omitted from memory accounting");
    source.release();
    releaseIdlePixels();
    require(detail::CacheMemory::instance().retainedBytes() == baseline,
            "idle cleanup did not release retired pixels after their reader finished");
    setPixelMemoryBudget(std::size_t(2) << 30);
}
void keptPyramid(const fs::path &folder) {
    const auto path = folder / "pyramid.png";
    cv::Mat pixels(900, 1200, CV_8UC3);
    cv::randu(pixels, 0, 256);
    cv::imwrite(path.string(), pixels);
    setPixelMemoryBudget(std::size_t(2) << 30);
    const auto retained = [] { return detail::CacheMemory::instance().retainedBytes(); };
    AnalysisOptions options;
    options.correction = Correction::None;
    options.orientation = 0;
    auto document = openDocument(path, options);
    releasePixels(document);
    const auto loaded = retained();

    auto image = sourceImage(document);
    std::vector<cv::Mat> expected;
    cv::buildPyramid(pixels, expected, 2);
    std::vector<std::future<std::vector<cv::Mat>>> renders;
    for (int render = 0; render < 8; ++render)
        renders.push_back(
            std::async(std::launch::async, [&] { return image.pyramid->levels(image.bgr, 2); }));
    auto levels = renders.front().get();
    for (std::size_t render = 1; render < renders.size(); ++render) {
        const auto other = renders[render].get();
        for (int level = 0; level < 3; ++level)
            require(other[level].data == levels[level].data &&
                        identical(other[level], expected[level]),
                    "concurrent renders halved the photograph twice, or otherwise");
    }
    const auto halved = (expected[1].total() + expected[2].total()) * 3;
    require(retained() == loaded + halved, "the kept halvings are not accounted");
    (void)renderPreview(document, 0, {}, {400, 400});
    require(sourceImage(document).pyramid->levels(image.bgr, 1)[1].data == levels[1].data,
            "a reduced render did not reuse the kept halvings");
    const auto rendered = retained();

    image = {};
    auto on_gpu = levels[1];
    levels.clear();
    releaseIdlePixels();
    require(!analysisPixelsIfLoaded(document).empty(),
            "pixels were freed under a halving the GPU held");
    on_gpu.release();
    releaseIdlePixels();
    require(analysisPixelsIfLoaded(document).empty() &&
                retained() == rendered - halved - pixels.total() * 4,
            "the halvings outlived the document's pixels");

    image = sourceImage(document);
    (void)image.pyramid->levels(image.bgr, 2);
    const auto reloaded = retained();
    setPixelMemoryBudget(0);
    require(retained() + halved <= reloaded &&
                identical(image.pyramid->levels(image.bgr, 1)[1], expected[1]),
            "the cache budget did not free the halvings, or they came back otherwise");
    setPixelMemoryBudget(std::size_t(2) << 30);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-pixel-check";
        fs::create_directories(folder);
        sourceIdentityChecks(folder);
        idlePixelCleanup(folder);
        keptPyramid(folder);
        for (const auto size : {cv::Size(1, 10000), cv::Size(10000, 1)}) {
            const cv::Mat thin(size, CV_8UC3, cv::Scalar::all(235));
            cv::Mat analysis, gray;
            detail::analysisImages(thin, .3, analysis, gray);
            const auto expected = size.width == 1 ? cv::Size(1, 3000) : cv::Size(3000, 1);
            require(analysis.size() == expected && gray.size() == expected,
                    "thin analysis has the wrong dimensions");
            require(findPageFolds(thin).empty(), "a thin scan supplied fold evidence");
            require(assessContent(gray).at("action") == "passthrough",
                    "a one-dimensional scan supplied page geometry");
        }
        cv::Mat page(3600, 2600, CV_8UC3, cv::Scalar::all(245));
        for (int row = 0; row < 30; ++row)
            cv::rectangle(page, {400, 300 + row * 100}, {2200, 318 + row * 100}, {40, 40, 40},
                          cv::FILLED);
        const auto source = folder / "page.png";
        cv::imwrite(source.string(), page);

        AnalysisOptions options;
        options.music = false;
        const auto kept = openDocument(source, options);
        RenderOptions render;
        render.crop = "loose";
        const auto expected = renderPreview(kept, 0, render, {600, 800});

        auto released = kept;
        releasePixels(released);
        require(released.pixel_store && released.image.bgr.empty() &&
                    released.analysis_bgr.empty() && released.gray.empty(),
                "releasePixels kept the pixels in the document");
        require(sourceSize(released) == kept.image.bgr.size() &&
                    analysisSize(released) == kept.analysis_bgr.size(),
                "released document lost its image sizes");

        setPixelMemoryBudget(0);
        require(analysisPixelsIfLoaded(released).empty(), "pixels stayed loaded without budget");
        require(identical(sourceImage(released).bgr, kept.image.bgr) &&
                    identical(analysisPixels(released), kept.analysis_bgr) &&
                    identical(grayPixels(released), kept.gray),
                "reloaded pixels differ from the original decode");
        require(identical(renderPreview(released, 0, render, {600, 800}).bgr, expected.bgr),
                "a preview from reloaded pixels differs");
        const auto from_kept = exportDocument(kept, folder / "kept.tif", render);
        const auto from_released = exportDocument(released, folder / "released.tif", render);
        require(identical(cv::imread(from_kept.front().output.string(), cv::IMREAD_UNCHANGED),
                          cv::imread(from_released.front().output.string(), cv::IMREAD_UNCHANGED)),
                "an export from reloaded pixels differs");

        auto copy = released;
        require(copy.pixel_store == released.pixel_store, "copies did not share the store");
        auto reanalyzed = reanalyzeDocument(released, options);
        require(!reanalyzed.pixel_store && identical(reanalyzed.image.bgr, kept.image.bgr),
                "reanalysis did not start from the source pixels");

        cv::Mat tiny(80, 120, CV_8UC3, cv::Scalar(21, 83, 157));
        const auto tiny_path = folder / "cache-race.png";
        cv::imwrite(tiny_path.string(), tiny);
        std::vector<Document> stores(8);
        for (auto &item : stores) {
            item.source_path = tiny_path;
            item.image = readImage(tiny_path, 0, 0);
            item.analysis_bgr = item.image.bgr;
            item.analysis_scale = 1.;
            cv::cvtColor(tiny, item.gray, cv::COLOR_BGR2GRAY);
            releasePixels(item);
        }
        std::vector<std::future<void>> readers;
        for (int reader = 0; reader < 4; ++reader)
            readers.push_back(std::async(std::launch::async, [&, reader] {
                for (int pass = 0; pass < 80; ++pass) {
                    const auto image = sourceImage(stores[(pass + reader) % stores.size()]).bgr;
                    if (pass % 5 == 0)
                        setPixelMemoryBudget(pass % 10 ? tiny.total() * 4 : 0);
                    if (pass % 7 == 0)
                        releaseIdlePixels();
                    require(identical(image, tiny),
                            "concurrent eviction corrupted returned pixels");
                }
            }));
        for (auto &reader : readers)
            reader.get();

        setPixelMemoryBudget(std::size_t(2) << 30);
        {
            std::ofstream file(source, std::ios::binary | std::ios::app);
            file.put('x');
        }
        setPixelMemoryBudget(0);
        require(identical(sourceImage(released).bgr, kept.image.bgr),
                "a source file whose content was kept was refused");
        setPixelMemoryBudget(std::size_t(2) << 30);
        cv::rectangle(page, {400, 3300}, {2200, 3318}, {40, 40, 40}, cv::FILLED);
        cv::imwrite(source.string(), page);
        setPixelMemoryBudget(0);
        bool refused = false;
        try {
            (void)sourceImage(released);
        } catch (const std::runtime_error &error) {
            refused = std::string(error.what()).find("changed") != std::string::npos;
        }
        require(refused, "a changed source file was decoded");
        std::cout << "pixel store check passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "pixel store check: " << error.what() << '\n';
        return 1;
    }
}
