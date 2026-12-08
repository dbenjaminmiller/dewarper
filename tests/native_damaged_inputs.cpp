#include "dewarper/layer_separation.hpp"
#include "dewarper/paper_detection.hpp"
#include "dewarper/project_batch.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <zstd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dewarper;
namespace fs = std::filesystem;
using json = nlohmann::json;
namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
void put(const fs::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    if (!out)
        throw std::runtime_error("fixture write failed");
}
std::string thrown(const std::function<void()> &action) {
    try {
        action();
    } catch (const std::exception &error) {
        return describe(error).english();
    }
    return {};
}
std::string compressed(const std::string &text) {
    std::string out(ZSTD_compressBound(text.size()), '\0');
    const auto size = ZSTD_compress(out.data(), out.size(), text.data(), text.size(), 1);
    require(!ZSTD_isError(size), "zstd could not compress a fixture");
    out.resize(size);
    return out;
}

std::string directoryFirstTiff(const cv::Mat &gray, int rows_per_strip,
                               std::uint32_t strip_offset = 0) {
    const int strips = (gray.rows + rows_per_strip - 1) / rows_per_strip;
    const std::uint32_t entries = 10, arrays = 8 + 2 + 12 * entries + 4,
                        data = arrays + 8 * static_cast<std::uint32_t>(strips);
    std::string out = "II";
    const auto u16 = [&](std::uint32_t value) {
        out.push_back(static_cast<char>(value & 255));
        out.push_back(static_cast<char>(value >> 8 & 255));
    };
    const auto u32 = [&](std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8)
            out.push_back(static_cast<char>(value >> shift & 255));
    };
    const auto entry = [&](int tag, int type, std::uint32_t count, std::uint32_t value) {
        u16(tag);
        u16(type);
        u32(count);
        if (type == 3) {
            u16(value);
            u16(0);
        } else
            u32(value);
    };
    u16(42);
    u32(8);
    u16(entries);
    entry(256, 4, 1, gray.cols);
    entry(257, 4, 1, gray.rows);
    entry(258, 3, 1, 8);
    entry(259, 3, 1, 1);
    entry(262, 3, 1, 1);
    entry(273, 4, strips, arrays);
    entry(277, 3, 1, 1);
    entry(278, 4, 1, rows_per_strip);
    entry(279, 4, strips, arrays + 4 * strips);
    entry(284, 3, 1, 1);
    u32(0);
    for (int strip = 0; strip < strips; ++strip)
        u32(strip_offset + data + strip * rows_per_strip * gray.cols);
    for (int strip = 0; strip < strips; ++strip)
        u32(std::min(rows_per_strip, gray.rows - strip * rows_per_strip) * gray.cols);
    for (int y = 0; y < gray.rows; ++y)
        out.append(gray.ptr<char>(y), gray.cols);
    return out;
}

void checkImage(const fs::path &path, bool damaged, const fs::path &folder) {
    const auto name = path.filename().u8string();
    const auto image = readImage(path, 0, 0);
    require(!image.bgr.empty() && image.damaged == damaged,
            name + (damaged ? " was not found damaged" : " was found damaged"));
    std::vector<Message> warnings;
    PipelineCallbacks callbacks;
    callbacks.warning = [&](const Message &warning) { warnings.push_back(warning); };
    AnalysisOptions options;
    options.analysis_size = 512;
    const auto document = openDocument(image, path, options, callbacks);
    const auto written = exportDocument(document, folder / (name + ".out.tif"), {}, {}, callbacks);
    require(!written.empty() && fs::is_regular_file(written.front().output),
            name + " was not exported");
    const auto corrupted =
        std::count_if(warnings.begin(), warnings.end(), [&](const auto &warning) {
            return warning.english() == "Image appears corrupted." && warning.subject() == name;
        });
    require(corrupted == (damaged ? 1 : 0),
            name + (damaged ? " was exported without its warning" : " was said to be corrupted"));
}

void checkDamagedImages(const fs::path &root) {
    const auto folder = root / "images";
    fs::create_directories(folder);
    cv::Mat gray(320, 240, CV_8U);
    for (int y = 0; y < gray.rows; ++y)
        gray.row(y).setTo(cv::Scalar(40 + y * 200 / gray.rows));
    const auto whole = directoryFirstTiff(gray, 8);
    const auto data = whole.size() - static_cast<std::size_t>(gray.total());
    put(folder / "whole.tif", whole);
    put(folder / "truncated.tif", whole.substr(0, data + gray.total() * 6 / 10));
    put(folder / "dangling.tif", directoryFirstTiff(gray, 8, 10000000).substr(0, data));
    cv::Mat photo(400, 300, CV_8UC3, cv::Scalar(235, 240, 245));
    for (int line = 0; line < 12; ++line)
        cv::line(photo, {30, 40 + line * 28}, {270, 40 + line * 28}, cv::Scalar::all(30), 2);
    std::vector<unsigned char> jpeg, progressive;
    require(cv::imencode(".jpg", photo, jpeg), "the JPEG fixture could not be encoded");
    require(cv::imencode(".jpg", photo, progressive, {cv::IMWRITE_JPEG_PROGRESSIVE, 1}),
            "the progressive JPEG fixture could not be encoded");
    put(folder / "whole.jpg", std::string(jpeg.begin(), jpeg.end()));
    put(folder / "truncated.jpg", std::string(jpeg.begin(), jpeg.begin() + jpeg.size() * 6 / 10));
    put(folder / "truncated-progressive.jpg",
        std::string(progressive.begin(), progressive.begin() + progressive.size() * 6 / 10));
    put(folder / "trailer.jpg", std::string(jpeg.begin(), jpeg.end()) + std::string(4096, 'x'));
    checkImage(folder / "whole.tif", false, folder);
    checkImage(folder / "truncated.tif", true, folder);
    checkImage(folder / "dangling.tif", true, folder);
    checkImage(folder / "whole.jpg", false, folder);
    checkImage(folder / "truncated.jpg", true, folder);
    checkImage(folder / "truncated-progressive.jpg", true, folder);
    checkImage(folder / "trailer.jpg", false, folder);
}

void checkRefusedFormats(const fs::path &root) {
    const auto folder = root / "refused", programs = folder / "programs";
    fs::create_directories(programs);
    const char *renderers[] = {"gs", "inkscape", "rsvg-convert"};
#ifndef _WIN32
    for (const auto *renderer : renderers) {
        put(programs / renderer, "#!/bin/sh\ntouch \"$0.ran\"\n");
        fs::permissions(programs / renderer, fs::perms::owner_all);
    }
    setenv("PATH", (programs.string() + ":" + std::getenv("PATH")).c_str(), 1);
    put(folder / "policy.xml",
        R"(<policymap>
  <policy domain="resource" name="disk" value="1GiB"/>
  <policy domain="delegate" rights="read|write|execute" pattern="*"/>
  <policy domain="coder" rights="read|write" pattern="*"/>
</policymap>)");
    setenv("MAGICK_CONFIGURE_PATH", folder.c_str(), 1);
#endif
    const std::pair<const char *, const char *> probes[] = {
        {"postscript.jpg", "%!PS\n0 0 moveto 72 72 lineto stroke showpage\n"},
        {"vector.jpg", "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"96\" height=\"64\">"
                       "<rect width=\"96\" height=\"64\"/></svg>\n"},
    };
    for (const auto &[name, text] : probes) {
        const auto path = folder / name;
        put(path, text);
        const auto refusal = thrown([&] { readImage(path, 0, 0); });
        require(refusal == "not an image format Dewarper reads: " + path.u8string(),
                std::string(name) + " was not refused: " + refusal);
    }
    for (const auto *renderer : renderers)
        require(!fs::exists(programs / (std::string(renderer) + ".ran")),
                std::string(renderer) + " was started");
}

const std::string kEmptyProject = R"({"format":"dewarper-project","version":3,"images":[])";

void checkInvalidProjects(const fs::path &root) {
    const auto folder = root / "invalid";
    fs::create_directories(folder);
    const std::string invalid = "Project file appears invalid.";
    const auto opened = [&](const std::string &name, const std::string &content) {
        put(folder / name, content);
        return thrown([&] { const BatchProject project(loadProject(folder / name)); });
    };
    const auto deep = [&](int levels) {
        return kEmptyProject + R"(,"gui_state":{"deep":)" + std::string(levels, '[') +
               std::string(levels, ']') + "}}";
    };
    require(opened("deep.dewarper", deep(200000)) == invalid,
            "a project nested 200,000 deep was not refused as invalid");
    require(opened("deep-compressed.dewarper", compressed(deep(200000))) == invalid,
            "a compressed project nested 200,000 deep was not refused as invalid");
    require(opened("deep-64.dewarper", compressed(deep(62))).empty(),
            "a project nested 64 deep did not open");
    require(opened("deep-65.dewarper", compressed(deep(63))) == invalid,
            "a project nested 65 deep was not refused");
    for (const auto &[name, content] : std::vector<std::pair<std::string, std::string>>{
             {"garbage.dewarper", compressed(std::string("\x00\x01\x02 not json", 15))},
             {"zero-byte-first.dewarper", compressed(std::string(1, '\0') + kEmptyProject + "}")},
             {"plain-garbage.dewarper", "not a project at all"},
             {"cut.dewarper", kEmptyProject},
             {"no-images.dewarper", compressed(R"({"format":"dewarper-project","version":3})")},
             {"images-number.dewarper",
              compressed(R"({"format":"dewarper-project","version":3,"images":5})")},
             {"gui-state-number.dewarper", compressed(kEmptyProject + R"(,"gui_state":7})")},
             {"array.dewarper", compressed("[1,2,3]")},
             {"version-text.dewarper",
              compressed(R"({"format":"dewarper-project","version":"three","images":[]})")},
             {"pending-without-source.dewarper",
              compressed(kEmptyProject + R"(,"gui_state":{"pending_images":[{"frame":0}]}})")}}) {
        const auto said = opened(name, content);
        require(said == invalid, name + " was refused as \"" + said + "\"");
        bool typed = false;
        try {
            const BatchProject project(loadProject(folder / name));
        } catch (const InvalidProject &) {
            typed = true;
        } catch (const std::exception &) {
        }
        require(typed, name + " was not refused as an invalid project");
    }
    put(folder / "record.dewarper",
        compressed(R"({"format":"dewarper-project","version":3,"images":[{"document":)"
                   R"({"format":"dewarper-session","version":3,"source":{"absolute_path":5}}}]})"));
    const auto project = loadProject(folder / "record.dewarper");
    require(project.images.empty() && project.load_warnings.size() == 1 &&
                project.load_warnings.front().english().find(invalid) != std::string::npos,
            "an image record of another shape was not said to be invalid");
    const auto bomb = folder / "bomb.dewarper";
    {
        std::ofstream out(bomb, std::ios::binary);
        const std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> context(ZSTD_createCCtx(),
                                                                           ZSTD_freeCCtx);
        const std::string spaces(1 << 20, ' ');
        std::vector<char> buffer(ZSTD_CStreamOutSize());
        for (int megabyte = 0; megabyte <= 1100; ++megabyte) {
            const bool last = megabyte == 1100;
            ZSTD_inBuffer input{spaces.data(), last ? 0 : spaces.size(), 0};
            std::size_t remaining;
            do {
                ZSTD_outBuffer output{buffer.data(), buffer.size(), 0};
                remaining = ZSTD_compressStream2(context.get(), &output, &input,
                                                 last ? ZSTD_e_end : ZSTD_e_continue);
                require(!ZSTD_isError(remaining), "zstd could not compress the bomb");
                out.write(buffer.data(), static_cast<std::streamsize>(output.pos));
            } while (last ? remaining != 0 : input.pos < input.size);
        }
    }
    require(fs::file_size(bomb) < 1 << 20, "the bomb fixture is not small");
    const auto started = std::chrono::steady_clock::now();
    const auto said = thrown([&] { loadProject(bomb); });
    require(said == "the project file is too large when decompressed",
            "a project decompressing to over a gigabyte was refused as \"" + said + "\"");
    std::cout << "a " << fs::file_size(bomb) << "-byte bomb was refused after "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
              << " s\n";
}

cv::Mat sheet(bool music) {
    cv::Mat image(1300, 1000, CV_8UC3, cv::Scalar::all(40));
    cv::rectangle(image, {60, 50}, {940, 1250}, cv::Scalar(225, 230, 232), cv::FILLED);
    for (int staff = 0; music && staff < 8; ++staff)
        for (int line = 0; line < 5; ++line) {
            const int y = 200 + staff * 120 + line * 11;
            cv::line(image, {150, y}, {850, y}, cv::Scalar::all(30), 2);
        }
    return image;
}
bool usable(const std::array<double, 4> &bounds) {
    return std::all_of(bounds.begin(), bounds.end(), [](double v) { return std::isfinite(v); }) &&
           bounds[2] > bounds[0] && bounds[3] > bounds[1];
}
double distance(const std::array<double, 4> &a, const std::array<double, 4> &b) {
    double largest = 0.;
    for (int i = 0; i < 4; ++i)
        largest = std::max(largest, std::abs(a[i] - b[i]));
    return largest;
}
const ProjectImage &image(const Project &project, const std::string &name) {
    for (const auto &item : project.images)
        if (item.document->source_path.filename() == name)
            return item;
    throw std::runtime_error(name + " did not open");
}
std::size_t restored(const Project &project, const std::string &name) {
    return std::count_if(
        project.load_warnings.begin(), project.load_warnings.end(), [&](const Message &warning) {
            return warning.english() == "Default bounds restored due to invalid bounds." &&
                   warning.subject() == name;
        });
}

void checkSavedGeometry(const fs::path &root) {
    const auto folder = root / "geometry";
    fs::create_directories(folder);
    require(cv::imwrite((folder / "music.png").string(), sheet(true)) &&
                cv::imwrite((folder / "blank.png").string(), sheet(false)),
            "the sheets could not be written");
    BatchProject project;
    for (const char *name : {"music.png", "blank.png"})
        project.images.emplace_back(std::make_shared<Document>(openDocument(folder / name)));
    const auto music_bounds = project.images[0].document->pages[0].model.music_bounds;
    const auto blank_bounds = project.images[1].document->pages[0].model.music_bounds;
    require(project.images[0].document->pages[0].staves.size() >= 3 &&
                project.images[1].document->pages[0].staves.empty(),
            "the sheets were not fitted as music and as a blank page");
    const auto saved = folder / "saved.dewarper";
    saveProject(saved, project);
    const auto original = readProjectJson(saved);
    const auto edited = [&](const char *name, const std::function<void(json &)> &edit) {
        auto text = original;
        edit(text);
        const auto path = folder / name;
        writeProjectJson(path, text);
        return BatchProject(loadProject(path));
    };
    const auto page = [](json &text, int index) -> json & {
        return text["images"][index]["document"]["pages"][0];
    };

    {
        const auto reopened = edited("flat.dewarper", [&](json &text) {
            page(text, 0)["model"]["music_bounds"] = {music_bounds[0], music_bounds[1],
                                                      music_bounds[2], music_bounds[1]};
        });
        const auto &bounds = image(reopened, "music.png").document->pages[0].model.music_bounds;
        require(reopened.images.size() == 2 && restored(reopened, "music.png") == 1 &&
                    reopened.load_warnings.size() == 1,
                "bounds of no height did not open as the default bounds, with their warning");
        require(usable(bounds) && distance(bounds, music_bounds) < .02,
                "a music page's default bounds are not those of its staves");
        RenderOptions tight;
        tight.crop = "tight";
        const auto canvas = planCanvas(*image(reopened, "music.png").document, 0, tight);
        require(canvas.crop_failure_code.empty(), "the page with default bounds did not crop");
        const auto missing = edited("missing.dewarper", [&](json &text) {
            page(text, 0)["model"].erase("music_bounds");
            page(text, 1)["model"]["music_bounds"] = "everywhere";
        });
        require(missing.images.size() == 2 && restored(missing, "music.png") == 1 &&
                    restored(missing, "blank.png") == 1 &&
                    distance(image(missing, "blank.png").document->pages[0].model.music_bounds,
                             blank_bounds) == 0.,
                "missing or unreadable bounds did not open as the default bounds");
    }
    {
        auto model = image(BatchProject(loadProject(saved)), "blank.png").document->pages[0].model;
        model.music_bounds[3] = model.music_bounds[1];
        std::string failure;
        try {
            const auto paper = detectPhysicalPage(sheet(false), model);
            require(paper.boundary.size() >= 3, "no paper was found with a reference of no height");
        } catch (const PaperAreaNotFound &) {
        } catch (const std::exception &error) {
            failure = error.what();
        }
        require(failure.empty(), "paper detection with a reference of no height threw " + failure);
    }
    {
        const auto reopened = edited("off.dewarper", [&](json &text) {
            const double width = blank_bounds[2] - blank_bounds[0];
            page(text, 1)["model"]["music_bounds"] = {blank_bounds[0] + 20 * width, blank_bounds[1],
                                                      blank_bounds[2] + 20 * width,
                                                      blank_bounds[3]};
        });
        require(restored(reopened, "blank.png") == 1 &&
                    image(reopened, "blank.png").document->pages[0].model.music_bounds ==
                        blank_bounds,
                "bounds off the photograph did not open as the blank page's own");
        auto document = *image(reopened, "blank.png").document;
        auto &bounds = document.pages[0].model.music_bounds;
        const double width = bounds[2] - bounds[0];
        bounds = {bounds[0] + 20 * width, bounds[1], bounds[2] + 20 * width, bounds[3]};
        require(!separateLayers(document, 0).labels.empty(),
                "the layers of a page whose bounds lie off the photograph were not separated");
    }
    {
        const auto reopened = edited("folds.dewarper", [&](json &text) {
            page(text,
                 0)["folds"] = {{{"points", {{1e300, 0.}, {1e300, 1299.}}}, {"page_side", -1}}};
            page(text, 1)["folds"] = {{{"points", {{500., 900.}, {500., 100.}}}, {"page_side", 1}}};
        });
        require(reopened.images.size() == 2 && restored(reopened, "music.png") == 1 &&
                    restored(reopened, "blank.png") == 1 &&
                    !image(reopened, "music.png").document->pages[0].folds &&
                    !image(reopened, "blank.png").document->pages[0].folds,
                "unusable folds did not open as the default folds, with the warning");
        auto document = *image(reopened, "music.png").document;
        BoundingFold far;
        far.fold.points = {{1e12, 0.}, {1e12, 1299.}};
        far.page_side = -1;
        setPageFolds(document, 0, std::vector<BoundingFold>{far});
        RenderOptions tight;
        tight.crop = "tight";
        (void)planCanvas(document, 0, tight);
    }
    {
        const auto controls =
            image(BatchProject(loadProject(saved)), "music.png").document->pages[0].controls;
        require(controls.size() >= 3, "the music page has too few handles to damage");
        const auto reopened = edited("roles.dewarper", [&](json &text) {
            auto saved_controls = json::array();
            for (const auto &control : controls)
                saved_controls.push_back({{"id", control.id},
                                          {"anchor", {control.anchor.x, control.anchor.y}},
                                          {"position", {control.position.x, control.position.y}},
                                          {"music_corner", control.music_corner},
                                          {"guide_id", control.guide_id},
                                          {"guide_axis", control.guide_axis},
                                          {"rectangle_side", control.rectangle_side},
                                          {"edited", control.edited},
                                          {"marker", control.marker},
                                          {"local", control.local}});
            saved_controls[0]["music_corner"] = 7;
            saved_controls[1]["guide_axis"] = 5;
            saved_controls[2]["rectangle_side"] = -9;
            page(text, 0).erase("automatic_controls");
            page(text, 0)["controls"] = saved_controls;
        });
        const auto &read = image(reopened, "music.png").document->pages[0].controls;
        const auto plain = [](const ControlPoint &control) {
            return control.music_corner == -1 && control.guide_id == -1 &&
                   control.guide_axis == -1 && control.rectangle_side == -1;
        };
        require(read.size() == controls.size() && plain(read[0]) && plain(read[1]) &&
                    plain(read[2]) && restored(reopened, "music.png") == 1,
                "handles of an unknown corner, axis or side did not open as plain points, with "
                "the warning");
        RenderOptions tight;
        tight.crop = "tight";
        (void)planCanvas(*image(reopened, "music.png").document, 0, tight);
    }
    {
        const auto reopened = edited("assessment.dewarper", [&](json &text) {
            text["images"][0]["document"]["assessment"] = nullptr;
            page(text, 0)["model"]["diagnostics"]["content_assessment"] = "unknown";
        });
        const auto &document = *image(reopened, "music.png").document;
        for (const bool layers : {false, true}) {
            RenderOptions content;
            content.crop = "content";
            content.layer_crops = layers;
            const auto canvas = planCanvas(document, 0, content);
            require(canvas.crop_failure_code == "NO_PAGE_AREA" &&
                        std::any_of(canvas.warnings.begin(), canvas.warnings.end(),
                                    [](const Message &warning) {
                                        return warning.english() ==
                                               "No page area could be identified for auto-crop.";
                                    }),
                    "a page with an unreadable assessment was not shown uncropped");
        }
    }
    require(BatchProject(loadProject(saved)).load_warnings.empty(),
            "a sound project opened with a warning");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path parent = argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path();
        fs::create_directories(parent);
        const auto root = uniqueOutputDirectory(parent / "damaged-inputs");
        checkRefusedFormats(root);
        checkDamagedImages(root);
        checkInvalidProjects(root);
        checkSavedGeometry(root);
        std::cout << "damaged inputs passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "damaged inputs check: " << error.what() << '\n';
        return 1;
    }
}
