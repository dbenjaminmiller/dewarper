#include "dewarper/project_batch.hpp"
#include "dewarper/export_policy.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <thread>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#if __has_include(<MagickWand/MagickWand.h>)
#include <MagickWand/MagickWand.h>
#else
#include <wand/MagickWand.h>
#endif

using namespace dewarper;
namespace fs = std::filesystem;
using json = nlohmann::json;
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::string bytes(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
void put(const fs::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    if (!out)
        throw std::runtime_error("fixture write failed");
}

void checkChangingSource(const fs::path &root) {
    const auto path = root / "changing.png";
    require(cv::imwrite(path.string(), cv::Mat(40, 30, CV_8UC3, cv::Scalar::all(200))),
            "the changing source could not be written");
    require(inspectImageSource(path, false)->frames().size() == 1,
            "a still source was not inspected");
#ifndef _WIN32
    std::atomic<bool> stop{false};
    std::atomic<int> toggles{0};
    constexpr int togglers = 4;
    const auto start = fs::last_write_time(path);
    std::vector<std::thread> threads;
    for (int thread = 0; thread < togglers; ++thread)
        threads.emplace_back([&, thread] {
            for (int step = 1; !stop; ++step, ++toggles) {
                std::error_code ignored;
                fs::last_write_time(
                    path, start + std::chrono::microseconds(step * togglers + thread), ignored);
            }
        });
    while (toggles < 2 * togglers)
        std::this_thread::yield();
    bool refused = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!refused && std::chrono::steady_clock::now() < deadline) {
        try {
            inspectImageSource(path, false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } catch (const SourceChanged &) {
            refused = true;
        }
    }
    stop = true;
    for (auto &thread : threads)
        thread.join();
    require(refused, "a source changing throughout its inspection was not refused as changed");
#endif
}

void checkSideLimit(const fs::path &root) {
    const auto wide = [](int width) {
        InputImage image;
        image.bgr = cv::Mat(64, width, CV_8UC3, cv::Scalar::all(255));
        return image;
    };
    const auto renders = [&](int width) {
        auto document = openDocument(wide(width), "wide.png");
        document.pages[0].model.diagnostics["mode"] = "document";
        try {
            (void)renderPreview(document, 0, {}, sourceSize(document));
            return true;
        } catch (const Error &) {
            return false;
        }
    };
    require(renders(32766) && !renders(32767), "the renderer's widest source is not 32766 pixels");
    const auto source = root / "wide.png";
    const auto refusal = [](const auto &load) {
        try {
            load();
        } catch (const Error &error) {
            return std::string(error.what());
        }
        return std::string();
    };
    cv::imwrite(source.string(), wide(32767).bgr);
    const std::string refused = "input image is wider or taller than 32766 pixels";
    require(refusal([&] { (void)readImage(source); }) == refused &&
                refusal([&] { (void)inspectImageSize(source); }) == refused,
            "an image too wide to render was loaded");
    cv::imwrite(source.string(), wide(32766).bgr);
    require(readImage(source).bgr.cols == 32766, "an image as wide as renders was refused");
}

void checkOpenFileLimit() {
    raiseOpenFileLimit();
#ifndef _WIN32
    rlimit limit{};
    require(getrlimit(RLIMIT_NOFILE, &limit) == 0 &&
                limit.rlim_cur >= std::min<rlim_t>(limit.rlim_max, 10240),
            "the open file limit was not raised");
#endif
}

void checkReadCancellation(const fs::path &path, int checkpoints) {
    for (int cancel_at = 1; cancel_at <= checkpoints; ++cancel_at) {
        int calls = 0;
        bool cancelled = false;
        try {
            readImage(path, 0, 0, nullptr, [&] {
                if (++calls == cancel_at)
                    throw OperationCancelled();
            });
        } catch (const OperationCancelled &) {
            cancelled = true;
        }
        require(cancelled, "image metadata cancellation was lost");
    }
}

void checkMalformedMetadata(const fs::path &root, const fs::path &png) {
    const auto truncated = root / "truncated.png";
    const auto header = bytes(png).substr(0, 16);
    put(truncated, header);
    int checkpoints = 0;
    bool refused = false;
    try {
        readImage(truncated, 0, 0, nullptr, [&] { ++checkpoints; });
    } catch (const std::runtime_error &error) {
        refused =
            std::string(error.what()).find("cannot determine input image dimensions safely") !=
            std::string::npos;
    }
    require(refused, "truncated PNG did not fail metadata preflight");
    checkReadCancellation(truncated, checkpoints);
    require(bytes(truncated) == header, "metadata preflight changed its input");
}

void allowFixtureWrites() {
    const std::unique_ptr<ExceptionInfo, decltype(&DestroyExceptionInfo)> exception(
        AcquireExceptionInfo(), DestroyExceptionInfo);
#if MagickLibVersion < 0x700
    PolicyComponentTerminus();
#endif
    require(
        SetMagickSecurityPolicy(
            R"(<policymap><policy domain="coder" rights="read|write" pattern="{MIFF,PNG}"/></policymap>)",
            exception.get()),
        "the fixtures' policy was refused");
}

void checkMagickColor(const fs::path &root) {
    struct ColorCase {
        const char *name;
        ColorspaceType colorspace;
        bool encoded;
        bool gray;
    };
    const ColorCase cases[] = {
        {"ycbcr", YCbCrColorspace, true, false},
        {"rec601", Rec601YCbCrColorspace, true, false},
        {"rec709", Rec709YCbCrColorspace, true, false},
        {"cmyk", CMYKColorspace, true, false},
        {"lab", LabColorspace, true, false},
        {"hsl", HSLColorspace, true, false},
        {"srgb", sRGBColorspace, false, false},
        {"rgb", RGBColorspace, false, false},
        {"gray", GRAYColorspace, false, true},
        {"linear-gray", LinearGRAYColorspace, false, true},
        {"scrgb", scRGBColorspace, false, false},
    };
    for (const auto &item : cases) {
        cv::Mat bgra(2, 6, CV_8UC4);
        const cv::Vec3b colors[] = {{255, 255, 255}, {0, 0, 0},     {40, 70, 210},
                                    {45, 180, 70},   {200, 60, 40}, {128, 128, 128}};
        cv::Mat expected(bgra.size(), CV_8UC3);
        for (int y = 0; y < bgra.rows; ++y)
            for (int x = 0; x < bgra.cols; ++x) {
                const auto color = item.gray ? cv::Vec3b::all(colors[x][0]) : colors[x];
                const int alpha = y == 0 ? 255 : x == 0 ? 0 : 128;
                bgra.at<cv::Vec4b>(y, x) = {color[0], color[1], color[2],
                                            static_cast<unsigned char>(alpha)};
                for (int channel = 0; channel < 3; ++channel)
                    expected.at<cv::Vec3b>(y, x)[channel] = static_cast<unsigned char>(
                        (color[channel] * alpha + 255 * (255 - alpha) + 127) / 255);
            }
        const std::unique_ptr<MagickWand, decltype(&DestroyMagickWand)> wand(NewMagickWand(),
                                                                             DestroyMagickWand);
        require(MagickConstituteImage(wand.get(), bgra.cols, bgra.rows, "BGRA", CharPixel,
                                      bgra.data) != MagickFalse,
                "could not construct the color fixture");
        require(MagickSetImageColorspace(wand.get(), sRGBColorspace) != MagickFalse,
                "could not label the color fixture");
        const auto converted = item.encoded
                                   ? MagickTransformImageColorspace(wand.get(), item.colorspace)
                                   : MagickSetImageColorspace(wand.get(), item.colorspace);
        require(converted != MagickFalse && MagickSetImageDepth(wand.get(), 16) != MagickFalse &&
                    MagickSetImageFormat(wand.get(), "MIFF") != MagickFalse,
                "could not encode the color fixture");
        size_t length = 0;
        auto *blob = MagickGetImageBlob(wand.get(), &length);
        require(blob != nullptr && length > 0, "could not serialize the color fixture");
        const std::string encoded(reinterpret_cast<const char *>(blob), length);
        MagickRelinquishMemory(blob);
        require(encoded.find("id=ImageMagick") == 0, "color fixture is not actual MIFF");
        ClearMagickWand(wand.get());
        require(MagickReadImageBlob(wand.get(), encoded.data(), encoded.size()) != MagickFalse &&
                    MagickGetImageColorspace(wand.get()) == item.colorspace,
                "MIFF did not retain the fixture's color representation");
        const auto path = root / (std::string("color-") + item.name + ".miff");
        put(path, encoded);
        const auto input = readImage(path, 0, 0);
        const auto error = input.bgr.size() == expected.size() && input.bgr.type() == CV_8UC3
                               ? cv::norm(input.bgr, expected, cv::NORM_INF)
                               : std::numeric_limits<double>::infinity();
        if (error > (item.encoded ? 1. : 0.))
            throw std::runtime_error(std::string("color/alpha samples changed for ") + item.name +
                                     ": max error " + std::to_string(error));
    }
    std::cout << "Magick colors: three YCbCr encodings, CMYK, Lab and HSL, and five unchanged "
                 "RGB/gray controls passed\n";
}

void checkMagickResolution(const fs::path &root) {
    struct ResolutionCase {
        const char *name;
        ResolutionType units;
        double resolution, dpi;
    };
    const ResolutionCase cases[] = {{"inch", PixelsPerInchResolution, 300, 300},
                                    {"centimetre", PixelsPerCentimeterResolution, 100, 254},
                                    {"unknown", UndefinedResolution, 72, 0},
                                    {"unknown-1", UndefinedResolution, 1, 0}};
    const cv::Mat white(4, 6, CV_8UC3, cv::Scalar::all(255));
    for (const auto &item : cases) {
        const std::unique_ptr<MagickWand, decltype(&DestroyMagickWand)> wand(NewMagickWand(),
                                                                             DestroyMagickWand);
        require(MagickConstituteImage(wand.get(), white.cols, white.rows, "BGR", CharPixel,
                                      white.data) != MagickFalse &&
                    MagickSetImageUnits(wand.get(), item.units) != MagickFalse &&
                    MagickSetImageResolution(wand.get(), item.resolution, item.resolution) !=
                        MagickFalse &&
                    MagickSetImageFormat(wand.get(), "PNG") != MagickFalse,
                "could not make the resolution fixture");
        size_t length = 0;
        auto *blob = MagickGetImageBlob(wand.get(), &length);
        require(blob != nullptr && length > 0, "could not serialize the resolution fixture");
        const auto path = root / (std::string("resolution-") + item.name + ".png");
        put(path, std::string(reinterpret_cast<const char *>(blob), length));
        MagickRelinquishMemory(blob);
        const auto input = readImage(path, 0, 0);
        require(std::abs(input.metadata.x_dpi - item.dpi) < .01 &&
                    std::abs(input.metadata.y_dpi - item.dpi) < .01,
                (std::string("a PNG's resolution in ") + item.name + " was read as " +
                 std::to_string(input.metadata.x_dpi) + " dpi")
                    .c_str());
    }
}

void checkEmptyRelativePath(const fs::path &root, const cv::Mat &pixels) {
    const auto folder = root / "empty-relative";
    fs::create_directories(folder / "project");
    const auto source = folder / "photo.png", waiting = folder / "waiting.png";
    for (const auto &path : {source, waiting})
        cv::imwrite(path.string(), pixels);
    BatchProject project;
    project.images.emplace_back(std::make_shared<Document>(openDocument(source)));
    PendingImage pending;
    pending.source = waiting;
    project.pending_images.push_back(pending);
    project.storePendingImages();
    const auto path = folder / "project" / "saved.dewarper";
    saveProject(path, project);
    auto saved = readProjectJson(path);
    saved["images"][0]["document"]["source"]["relative_path"] = "";
    for (auto &reference : saved["source_references"])
        reference["relative_path"] = "";
    writeProjectJson(path, saved);
    const auto pendingSource = [](const Project &opened) {
        return fs::u8path(
            opened.gui_state.at("pending_images").at(0).at("source").get<std::string>());
    };
    const auto loaded = loadProject(path);
    require(loaded.images.size() == 1 && loaded.load_warnings.empty() &&
                loaded.images[0].document->source_path == comparablePath(source) &&
                pendingSource(loaded) == comparablePath(waiting),
            "an empty saved relative path took the project's folder for a source");
    saveProject(path, loaded);
    const auto again = loadProject(path);
    require(again.images.size() == 1 &&
                again.images[0].document->source_path == comparablePath(source) &&
                pendingSource(again) == comparablePath(waiting),
            "a project saved again lost the sources of empty relative paths");
}

#ifdef _WIN32
void checkSourceOnAnotherDrive(const fs::path &root, const cv::Mat &pixels) {
    const auto folder =
        uniqueOutputDirectory(fs::temp_directory_path() / "dewarper-io-safety-drive");
    if (fs::absolute(folder).root_name() == fs::absolute(root).root_name()) {
        fs::remove_all(folder);
        std::cout << "A source on another drive than its project: not checked, the temporary "
                     "folder is on the scratch folder's drive\n";
        return;
    }
    const auto source = root / "other-drive.png", waiting = root / "other-drive-waiting.png";
    for (const auto &path : {source, waiting})
        cv::imwrite(path.string(), pixels);
    BatchProject project;
    project.images.emplace_back(std::make_shared<Document>(openDocument(source)));
    PendingImage pending;
    pending.source = waiting;
    project.pending_images.push_back(pending);
    project.storePendingImages();
    const auto path = folder / "saved.dewarper";
    saveProject(path, project);
    const auto saved = readProjectJson(path);
    bool relative = !saved["images"][0]["document"]["source"]["relative_path"].is_null();
    for (const auto &reference : saved["source_references"])
        relative = relative || !reference["relative_path"].is_null();
    require(!relative, "a source on another drive was saved with a relative path");
    for (int round = 0; round < 2; ++round) {
        const auto loaded = loadProject(path);
        require(
            loaded.images.size() == 1 &&
                loaded.images[0].document->source_path == comparablePath(source) &&
                fs::u8path(
                    loaded.gui_state.at("pending_images").at(0).at("source").get<std::string>()) ==
                    comparablePath(waiting),
            "a source on another drive than its project was not found again");
        saveProject(path, loaded);
    }
    fs::remove_all(folder);
}
#endif

#ifndef _WIN32
void checkUnexaminableSource(const fs::path &root, const cv::Mat &pixels) {
    const auto folder = root / "unexaminable", locked = folder / "locked";
    fs::create_directories(locked);
    const auto readable = folder / "readable.png", source = locked / "photo.png",
               waiting = locked / "waiting.png";
    for (const auto &path : {readable, source, waiting})
        cv::imwrite(path.string(), pixels);
    BatchProject project;
    project.images.emplace_back(std::make_shared<Document>(openDocument(readable)));
    ProjectImage image(std::make_shared<Document>(openDocument(source)));
    auto two_pages = std::make_shared<Document>(*image.document);
    two_pages->pages.push_back(two_pages->pages.front());
    image.two_page = PageModeState{two_pages};
    project.images.push_back(image);
    project.active_image = 1;
    PendingImage pending;
    pending.source = waiting;
    project.pending_images.push_back(pending);
    project.storePendingImages();
    const auto path = folder / "locked.dewarper";
    saveProject(path, project);
    require(loadProject(path).load_warnings.empty(), "the locked-source fixture does not open");
    struct Unlock {
        fs::path folder;
        ~Unlock() {
            std::error_code ignored;
            fs::permissions(folder, fs::perms::owner_all, ignored);
        }
    } unlock{locked};
    fs::permissions(locked, fs::perms::none);
    std::error_code status_error;
    (void)fs::status(source, status_error);
    if (!status_error)
        std::cout << "A source that cannot be examined: its folder can be searched all the same "
                     "(as root)\n";
    const auto loaded = loadProject(path);
    require(loaded.images.size() == 2 && loaded.load_warnings.empty() &&
                loaded.images[1].document->source_path == comparablePath(source) &&
                loaded.images[1].two_page && loaded.active_image == 1 &&
                fs::u8path(
                    loaded.gui_state.at("pending_images").at(0).at("source").get<std::string>()) ==
                    comparablePath(waiting),
            "a source that cannot be examined lost its image's correction or place");
    saveProject(path, loaded);
}
#endif

void checkExrMetadata(const fs::path &root) {
    const auto fixture = fs::path(__FILE__).parent_path().parent_path() /
                         "packaging/codec-fixtures/blank.exr.base64";
    const auto encoded = bytes(fixture);
    size_t length = 0;
    auto *decoded = Base64Decode(encoded.c_str(), &length);
    require(decoded != nullptr && length > 8, "pinned EXR fixture could not be decoded");
    const std::string original(reinterpret_cast<const char *>(decoded), length);
    MagickRelinquishMemory(decoded);
    require(original.substr(0, 4) == std::string("\x76\x2f\x31\x01", 4),
            "EXR fixture is not an actual EXR container");
    const auto source = root / "metadata.exr";
    put(source, original);
    int checkpoints = 0;
    const auto input = readImage(source, 0, 0, nullptr, [&] { ++checkpoints; });
    require(input.bgr.size() == cv::Size(160, 240) && input.bgr.type() == CV_8UC3 &&
                cv::norm(input.bgr, cv::Mat(input.bgr.size(), CV_8UC3, cv::Scalar::all(255)),
                         cv::NORM_INF) == 0,
            "EXR metadata preflight did not preserve the decoded pixels");

    checkReadCancellation(source, checkpoints);

    auto oversized = original;
    for (const std::string name : {"dataWindow", "displayWindow"}) {
        const auto marker = name + std::string("\0box2i\0", 7);
        const auto position = oversized.find(marker);
        require(position != std::string::npos, "EXR fixture lacks its image window");
        const auto payload = position + marker.size() + 4;
        require(payload + 16 <= oversized.size() && oversized[payload - 4] == 16,
                "EXR fixture has an unexpected window layout");
        for (const auto offset : {payload + 8, payload + 12})
            for (int byte = 0; byte < 4; ++byte)
                oversized[offset + byte] = static_cast<char>(19999u >> (8 * byte));
    }
    put(source, oversized);
    bool refused = false;
    std::string reason;
    try {
        readImage(source, 0, 0);
    } catch (const std::runtime_error &error) {
        reason = error.what();
        refused =
            reason.find("input image is too large") != std::string::npos ||
            reason.find("cannot determine input image dimensions safely") != std::string::npos;
    }
    require(refused, "oversized EXR reached the pixel decoder instead of metadata rejection");
    std::cout << "Oversized EXR metadata rejection: " << reason << '\n';

    put(source, original.substr(0, 64));
    refused = false;
    try {
        readImage(source, 0, 0);
    } catch (const std::runtime_error &error) {
        refused =
            std::string(error.what()).find("cannot determine input image dimensions safely") !=
            std::string::npos;
    }
    require(refused, "truncated EXR did not fail metadata preflight");
    require(bytes(source) == original.substr(0, 64), "EXR preflight changed its input");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc <= 3 && (argc < 3 || std::string(argv[2]) == "--exr"),
                "usage: dewarper-io-safety-check [scratch-directory] [--exr]");
        const bool check_exr = argc == 3;
        const fs::path parent = argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path();
        fs::create_directories(parent);
        const auto root = uniqueOutputDirectory(parent / "io-safety");
        checkOpenFileLimit();
        checkChangingSource(root);
        checkSideLimit(root);
        const auto saved = root / "saved.txt";
        put(saved, "old file");
        put(root / "saved.txt.saving", "unrelated file");
        try {
            writeOutputFile(saved, [](const auto &temporary) {
                put(temporary, "partial replacement");
                throw std::runtime_error("injected write failure");
            });
        } catch (const std::runtime_error &) {
        }
        require(bytes(saved) == "old file", "failed staging damaged the destination");
        require(!flushToDisk(saved) && bytes(saved) == "old file", "a file did not flush to disk");
        require(static_cast<bool>(flushToDisk(root / "absent.txt")), "an absent file flushed");
        std::vector<std::thread> workers;
        std::atomic<int> errors{0};
        std::vector<std::string> save_errors(8);
        for (int writer = 0; writer < 8; ++writer)
            workers.emplace_back([&, writer] {
                try {
                    for (int iteration = 0; iteration < 12; ++iteration)
                        writeFileWhole(saved, std::string(12000, static_cast<char>('a' + writer)));
                } catch (const std::exception &error) {
                    save_errors[writer] = error.what();
                    ++errors;
                } catch (...) {
                    save_errors[writer] = "unknown write failure";
                    ++errors;
                }
            });
        for (auto &worker : workers)
            worker.join();
        for (const auto &error : save_errors)
            if (!error.empty())
                std::cerr << error << '\n';
        const auto whole = bytes(saved);
        require(errors == 0 && whole.size() == 12000 && whole == std::string(12000, whole.front()),
                "concurrent whole-file saves failed");
        require(bytes(root / "saved.txt.saving") == "unrelated file",
                "save reused unowned staging");
        const auto first = root / "first.txt";
        std::atomic<int> winners{0}, collisions{0};
        workers.clear();
        for (int i = 0; i < 8; ++i)
            workers.emplace_back([&, i] {
                try {
                    writeOutputFile(
                        first, [&](const auto &temporary) { put(temporary, std::to_string(i)); },
                        false);
                    ++winners;
                } catch (const WriteError &) {
                    ++collisions;
                }
            });
        for (auto &worker : workers)
            worker.join();
        require(winners == 1 && collisions == 7 && bytes(first).size() == 1,
                "no-clobber publication did not have exactly one winner");
        const auto alias = root / "alias.txt";
        fs::create_hard_link(saved, alias);
        require(sameFile(saved, alias), "hard-link file identity was missed");
        bool refused = false;
        try {
            writeOutputFile(alias, [](const auto &temporary) { put(temporary, "unsafe"); }, true,
                            {saved});
        } catch (const std::runtime_error &) {
            refused = true;
        }
        require(refused && bytes(saved) == whole && bytes(alias) == whole,
                "protected hardlink was replaced");
        {
            BatchProject empty;
            ExportNames names(empty, false);
            put(root / "case-probe", "probe");
            const bool folds_case = fs::exists(root / "CASE-PROBE");
            const auto upper = names.reserve(root / "Page.tif");
            const auto lower = names.reserve(root / "page.tif");
            require(upper.filename() == "Page.tif" &&
                        lower.filename() == (folds_case ? "page-2.tif" : "page.tif"),
                    "prospective case collision ignored destination filesystem");
            const auto composed = fs::u8path("\xc3\xa9.tif");
            const auto decomposed = fs::u8path("e\xcc\x81.tif");
            put(root / composed, "unicode probe");
            const bool folds_unicode = fs::exists(root / decomposed);
            fs::remove(root / composed);
            names.reserve(root / composed);
            const auto second = names.reserve(root / decomposed);
            require(second.filename() ==
                        (folds_unicode ? fs::u8path("e\xcc\x81-2.tif") : decomposed),
                    "prospective Unicode collision ignored destination filesystem");
        }
        cv::Mat pixels(240, 180, CV_8UC3, cv::Scalar::all(255));
        const auto unicode_folder = root / fs::u8path(u8"été-四季");
        const auto unicode_source = fs::u8path(u8"été-四季.tif");
        const auto diagnostic =
            writeDiagnosticImage(unicode_folder, unicode_source, "full-preview.png", pixels);
        require(diagnostic.filename() == fs::u8path(u8"été-四季.tif.full-preview.png") &&
                    cv::norm(readImage(diagnostic, 0, 0).bgr, pixels, cv::NORM_INF) == 0,
                "Unicode diagnostic path did not preserve pixels and full source prefix");
        checkMalformedMetadata(root, diagnostic);
        allowFixtureWrites();
        checkMagickColor(root);
        checkMagickResolution(root);
        if (check_exr)
            checkExrMetadata(root);
        checkEmptyRelativePath(root, pixels);
#ifdef _WIN32
        checkSourceOnAnotherDrive(root, pixels);
#else
        checkUnexaminableSource(root, pixels);
#endif
        const auto old_folder = root / "old";
        fs::create_directories(old_folder);
        const auto source = old_folder / "photo.png";
        cv::imwrite(source.string(), pixels);
        auto document = std::make_shared<Document>(openDocument(source));
        const auto original_bytes = bytes(source);
        {
            const auto output_alias = root / "source-alias.tif";
            fs::create_hard_link(source, output_alias);
            refused = false;
            try {
                exportDocument(*document, output_alias);
            } catch (const std::runtime_error &) {
                refused = true;
            }
            require(refused && bytes(source) == original_bytes,
                    "direct export overwrote source alias");
            BatchProject project;
            project.images.emplace_back(document);
            ExportNames names(project, true);
            require(names.reserve(output_alias) != output_alias,
                    "overwrite mode reserved imported source alias");
        }
        const auto oversized = root / "oversized.tif";
        writeTiff(oversized, cv::Mat(1, 1, CV_8UC3, cv::Scalar::all(255)), {});
        auto header = bytes(oversized);
        const bool little = header.substr(0, 2) == "II";
        const auto integer = [&](std::size_t offset, int length) {
            std::uint32_t value = 0;
            for (int i = 0; i < length; ++i)
                value |=
                    static_cast<std::uint32_t>(static_cast<unsigned char>(header.at(offset + i)))
                    << (8 * (little ? i : length - i - 1));
            return value;
        };
        const auto directory = integer(4, 4);
        int changed = 0;
        for (std::size_t i = 0; i < integer(directory, 2); ++i) {
            const auto entry = directory + 2 + i * 12;
            const auto tag = integer(entry, 2), type = integer(entry + 2, 2);
            if (tag != 256 && tag != 257)
                continue;
            require(type == 3 || type == 4, "unexpected TIFF dimensions type");
            const int length = type == 3 ? 2 : 4;
            for (int byte = 0; byte < length; ++byte)
                header[entry + 8 + byte] =
                    static_cast<char>(20000u >> (8 * (little ? byte : length - byte - 1)));
            ++changed;
        }
        require(changed == 2, "oversized TIFF fixture lacks dimensions");
        put(oversized, header);
        refused = false;
        try {
            readImage(oversized, 0, 0);
        } catch (const std::runtime_error &error) {
            refused = std::string(error.what()).find("too large") != std::string::npos;
        }
        require(refused, "oversized first-frame TIFF did not fail dimension preflight");
        refused = false;
        try {
            inspectImageSize(oversized);
        } catch (const std::runtime_error &error) {
            refused = std::string(error.what()).find("too large") != std::string::npos;
        }
        require(refused, "metadata-only dimensions bypassed the input pixel limit");
        BatchProject project;
        project.images.emplace_back(document);
        PendingImage pending;
        pending.source = old_folder / "waiting.png";
        cv::imwrite(pending.source.string(), pixels);
        pending.draft = SettingsDraft{};
        pending.draft->width = "170";
        project.pending_images.push_back(pending);
        project.storePendingImages();
        const auto source_key = cropModeKey(project.images[0], 0);
        project.gui_state["settings_drafts"] = json::array({{{"source", source.generic_u8string()},
                                                             {"frame", 0},
                                                             {"image", 0},
                                                             {"mode", 1},
                                                             {"page", 0},
                                                             {"width", "123"}}});
        project.gui_state["processing_warnings"][source_key] = json::array({"kept warning"});
        markCropReviewed(project, source_key);
        project.gui_state["custom_crop_modes"][source_key] = 4;
        project.gui_state["selected_pending_image"] = {
            {"source", pending.source.generic_u8string()}, {"frame", 0}};
        const auto project_path = old_folder / "saved.dewarper";
        workers.clear();
        errors = 0;
        save_errors.assign(6, {});
        for (int i = 0; i < 6; ++i)
            workers.emplace_back([&, i] {
                try {
                    Project copy = project;
                    copy.gui_state["writer"] = i;
                    for (int j = 0; j < 3; ++j)
                        saveProject(project_path, copy);
                } catch (const std::exception &error) {
                    save_errors[i] = error.what();
                    ++errors;
                } catch (...) {
                    save_errors[i] = "unknown project save failure";
                    ++errors;
                }
            });
        for (auto &worker : workers)
            worker.join();
        for (const auto &error : save_errors)
            if (!error.empty())
                std::cerr << error << '\n';
        require(errors == 0, "concurrent project saves collided");
        auto legacy_json = readProjectJson(project_path);
        legacy_json.erase("source_references");
        writeProjectJson(old_folder / "legacy.dewarper", legacy_json);
        const auto moved_folder = root / "moved";
        fs::rename(old_folder, moved_folder);
        auto loaded = loadProject(moved_folder / "saved.dewarper");
        const auto moved_source = fs::weakly_canonical(moved_folder / "photo.png");
        const auto moved_pending = fs::weakly_canonical(moved_folder / "waiting.png");
        require(loaded.images.size() == 1 && loaded.images[0].document->source_path == moved_source,
                "completed image did not relocate");
        require(loaded.gui_state["settings_drafts"][0]["source"] ==
                        moved_source.generic_u8string() &&
                    loaded.gui_state["pending_images"][0]["source"] ==
                        moved_pending.generic_u8string() &&
                    loaded.gui_state["selected_pending_image"]["source"] ==
                        moved_pending.generic_u8string(),
                "source metadata did not relocate with images");
        const auto moved_key = cropModeKey(loaded.images[0], 0);
        require(loaded.gui_state["processing_warnings"].contains(moved_key) &&
                    cropReviewed(loaded, moved_key) &&
                    loaded.gui_state["custom_crop_modes"].contains(moved_key),
                "source-keyed warning/crop metadata did not relocate");
        BatchProject loaded_batch(loaded);
        require(loaded_batch.pending_images[0].draft->width == "170",
                "pending draft was lost relocating");
        const auto legacy = loadProject(moved_folder / "legacy.dewarper");
        require(
            legacy.gui_state["pending_images"][0]["source"] == moved_pending.generic_u8string() &&
                legacy.gui_state["settings_drafts"][0]["source"] == moved_source.generic_u8string(),
            "legacy sibling pending/draft paths did not follow completed source relocation");
        auto ambiguous = legacy_json;
        ambiguous["images"].push_back(ambiguous["images"][0]);
        for (int i = 0; i < 2; ++i) {
            const auto folder = root / ("ambiguous-" + std::to_string(i));
            fs::create_directories(folder);
            const auto filename = i ? "photo2.png" : "photo.png";
            cv::imwrite((folder / filename).string(), pixels);
            cv::imwrite((folder / "waiting.png").string(), pixels);
            auto &reference = ambiguous["images"][i]["document"]["source"];
            reference["absolute_path"] = (old_folder / filename).generic_u8string();
            reference["relative_path"] =
                fs::relative(folder / filename, moved_folder).generic_u8string();
        }
        writeProjectJson(moved_folder / "ambiguous.dewarper", ambiguous);
        const auto uncertain = loadProject(moved_folder / "ambiguous.dewarper");
        require(uncertain.gui_state["pending_images"][0]["source"] ==
                    pending.source.generic_u8string(),
                "ambiguous legacy pending path was silently relinked");
        const auto pending_folder = root / "pending-only";
        fs::create_directories(pending_folder);
        BatchProject waiting_only;
        PendingImage waiting;
        waiting.source = pending_folder / "pending.png";
        cv::imwrite(waiting.source.string(), pixels);
        waiting_only.pending_images.push_back(waiting);
        waiting_only.storePendingImages();
        saveProject(pending_folder / "waiting.dewarper", waiting_only);
        const auto waiting_moved = root / "waiting-moved";
        fs::rename(pending_folder, waiting_moved);
        const auto reloaded_waiting = loadProject(waiting_moved / "waiting.dewarper");
        require(reloaded_waiting.gui_state["pending_images"][0]["source"] ==
                    fs::weakly_canonical(waiting_moved / "pending.png").generic_u8string(),
                "pending-only project did not relocate");
        const auto other_folder = root / "other";
        fs::create_directories(other_folder);
        cv::imwrite((other_folder / "photo.png").string(), pixels);
        loaded_batch.images.emplace_back(
            std::make_shared<Document>(openDocument(other_folder / "photo.png")));
        loaded_batch.gui_state["export_destination"] =
            static_cast<int>(ExportDestination::SelectedFolder);
        loaded_batch.output_directory = root / "exports";
        loaded_batch.diagnostics_directory = root / "diagnostics";
        const auto everything = [](const auto &) { return true; };
        auto plan = planExport(loaded_batch, everything, {});
        require(plan.jobs.size() == 2 && !fs::exists(loaded_batch.diagnostics_directory),
                "planning an export made diagnostics folders");
        PipelineCallbacks cancelled;
        cancelled.cancelled = [] { return true; };
        require(exportPlannedImage(loaded_batch, plan, plan.jobs[0], {}).skipped &&
                    exportPlannedImage(loaded_batch, plan, plan.jobs[1], cancelled).cancelled &&
                    !fs::exists(loaded_batch.diagnostics_directory),
                "an image skipped or cancelled made a diagnostics folder");
        loaded_batch.gui_state["export_despite_warnings"] = true;
        plan = planExport(loaded_batch, everything, {});
        for (const auto &job : plan.jobs)
            require(!exportPlannedImage(loaded_batch, plan, job, {}).skipped,
                    "an image exported with diagnostics was skipped");
        std::vector<fs::path> groups;
        for (const auto &entry : fs::directory_iterator(loaded_batch.diagnostics_directory))
            groups.push_back(fs::is_empty(entry.path()) ? fs::path() : entry.path().filename());
        std::sort(groups.begin(), groups.end());
        require(groups == std::vector<fs::path>{"photo-2.png", "photo.png"},
                "same-basename images share diagnostic group, or left one empty");
        for (int failure = 0; failure < 5; ++failure) {
            BatchProject dual;
            auto two = std::make_shared<Document>(*loaded.images[0].document);
            two->pages.push_back(two->pages.front());
            for (auto &page : two->pages)
                page.model.diagnostics["mode"] = "document";
            dual.images.emplace_back(two);
            dual.gui_state["export_destination"] =
                static_cast<int>(ExportDestination::SelectedFolder);
            dual.output_directory = root / ("partial-" + std::to_string(failure));
            if (failure == 3)
                dual.images[0].renderOptions(1).width = maximum_export_side + 1;
            if (failure == 4)
                dual.diagnostics_directory = root / "two-page-diagnostics";
            auto attempt = planExport(dual, [](const auto &) { return true; }, {});
            PipelineCallbacks callbacks;
            callbacks.progress = [failure](const Message &message) {
                if (message.english().find("Rendering right") != std::string::npos) {
                    if (failure == 0)
                        throw std::runtime_error("injected second-page processing failure");
                    if (failure == 1)
                        throw WriteError(WriteError::Reason::NoPermission,
                                         Message::verbatim("injected write failure"));
                    if (failure == 2)
                        throw OperationCancelled();
                }
            };
            const auto outcome = exportPlannedImage(dual, attempt, attempt.jobs[0], callbacks);
            if (failure == 4) {
                require(!outcome.skipped && outcome.files.size() == 2 &&
                            fs::is_directory(attempt.jobs[0].diagnostics / "page-1") &&
                            fs::is_directory(attempt.jobs[0].diagnostics / "page-2"),
                        "two-page diagnostic groups collided");
                continue;
            }
            require(outcome.skipped && outcome.partial && outcome.files.size() == 1 &&
                        outcome.pages.size() == 2 && fs::is_regular_file(outcome.files[0]) &&
                        outcome.pages[0].status == ExportPageOutcome::Status::Written &&
                        outcome.pages[1].status == ExportPageOutcome::Status::Failed,
                    "partial export lost written path or claimed complete success");
            require(failure != 1 || outcome.write_failure.has_value(),
                    "write failure category was lost");
            require(failure != 2 || outcome.cancelled, "cancellation category was lost");
            require(failure != 3 || outcome.too_large, "oversized second page category was lost");
        }
        using State = SourceCheck::State;
        require(checkSource(moved_source).present() &&
                    checkSourceReadable(moved_source).present() &&
                    checkSource(root / "absent-source.tif").state == State::Missing &&
                    checkSourceReadable(root / "absent-source.tif").state == State::Missing,
                "source existence check misclassified a regular or missing file");
#ifndef _WIN32
        const auto inaccessible = root / "source-with-no-directory-access";
        fs::create_directories(inaccessible);
        put(inaccessible / "image.tif", "fixture");
        const auto unreadable = root / "source-with-no-read-access.tif";
        put(unreadable, "fixture");
        fs::permissions(inaccessible, fs::perms::none);
        fs::permissions(unreadable, fs::perms::none);
        const bool privileged = std::ifstream(unreadable).good();
        std::error_code status_error;
        (void)fs::status(inaccessible / "image.tif", status_error);
        const auto denied = checkSource(inaccessible / "image.tif");
        const auto stated = checkSource(unreadable);
        const auto read = checkSourceReadable(unreadable);
        fs::permissions(inaccessible, fs::perms::owner_all);
        fs::permissions(unreadable, fs::perms::owner_all);
        const auto permission = [](const SourceCheck &check) {
            return check.state == State::Unexaminable &&
                   (check.error == std::errc::permission_denied ||
                    check.error == std::errc::operation_not_permitted);
        };
        require(!status_error || permission(denied),
                "an inaccessible source was reported as missing instead of denied");
        require(!status_error ||
                    examinationReason(denied.error).english() == "permission was denied",
                "an inaccessible source's reason was not given in the program's words");
        require(privileged || (stated.present() && permission(read)),
                "a source that cannot be read was reported as readable, or missing");
        require(unavailableSourceWarning(inaccessible / "image.tif", denied).subject() ==
                        "image.tif" &&
                    unavailableSourceWarning(root / "absent-source.tif",
                                             checkSource(root / "absent-source.tif"))
                            .english()
                            .find("can no longer be found") != std::string::npos,
                "an unavailable source's warning did not name it, or its reason");
#endif
        require(bytes(moved_source) == original_bytes, "source changed during safety checks");
        std::cout << "IO safety: concurrent saves, atomic publication, file aliases, filesystem "
                     "names, relocation and partial exports passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
