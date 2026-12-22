#include "dewarper/pipeline.hpp"
#include "dewarper/staff_detection.hpp"
#include "../src/page_boundary.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#if __has_include(<execinfo.h>)
#include <execinfo.h>
#endif

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
std::atomic<std::uint64_t> largest_request{0};
constexpr std::uint64_t kRefused = std::uint64_t(2) << 30;
#if __has_include(<execinfo.h>)
std::mutex largest_mutex;
void *largest_frames[48];
int largest_depth = 0;
#endif
void noteRequest(std::uint64_t bytes) {
    auto seen = largest_request.load();
    while (bytes > seen && !largest_request.compare_exchange_weak(seen, bytes)) {
    }
#if __has_include(<execinfo.h>)
    if (bytes >= seen && bytes > (std::uint64_t(16) << 20)) {
        std::lock_guard<std::mutex> lock(largest_mutex);
        if (bytes >= largest_request.load())
            largest_depth = backtrace(largest_frames, 48);
    }
#endif
}
std::string largestWhere() {
    std::string where;
#if __has_include(<execinfo.h>)
    std::lock_guard<std::mutex> lock(largest_mutex);
    if (char **names = backtrace_symbols(largest_frames, largest_depth)) {
        for (int i = 2; i < largest_depth && i < 16; ++i)
            where += std::string("        ") + names[i] + "\n";
        std::free(names);
    }
    largest_depth = 0;
#endif
    return where;
}
class GuardedAllocator : public cv::MatAllocator {
  public:
    cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *step,
                           cv::AccessFlag flags, cv::UMatUsageFlags usage) const override {
        if (!data) {
            double bytes = CV_ELEM_SIZE(type);
            for (int i = 0; i < dims; ++i)
                bytes *= sizes[i];
            const auto requested = bytes >= 1.8e19 ? UINT64_MAX : std::uint64_t(bytes);
            noteRequest(requested);
            if (requested > kRefused)
                CV_Error_(cv::Error::StsNoMem,
                          ("Failed to allocate %llu bytes", (unsigned long long)requested));
        }
        return cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags, usage);
    }
    bool allocate(cv::UMatData *data, cv::AccessFlag flags,
                  cv::UMatUsageFlags usage) const override {
        return cv::Mat::getStdAllocator()->allocate(data, flags, usage);
    }
    void deallocate(cv::UMatData *data) const override {
        cv::Mat::getStdAllocator()->deallocate(data);
    }
};
} // namespace

void *operator new(std::size_t bytes) {
    noteRequest(bytes);
    if (bytes > kRefused)
        throw std::bad_alloc();
    if (void *memory = std::malloc(bytes ? bytes : 1))
        return memory;
    throw std::bad_alloc();
}
void *operator new[](std::size_t bytes) { return operator new(bytes); }
void *operator new(std::size_t bytes, const std::nothrow_t &) noexcept {
    try {
        return operator new(bytes);
    } catch (...) {
        return nullptr;
    }
}
void *operator new[](std::size_t bytes, const std::nothrow_t &) noexcept {
    return operator new(bytes, std::nothrow);
}
void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete[](void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void *memory, std::size_t) noexcept { std::free(memory); }
void operator delete(void *memory, const std::nothrow_t &) noexcept { std::free(memory); }
void operator delete[](void *memory, const std::nothrow_t &) noexcept { std::free(memory); }

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
std::string sizeText(cv::Size size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}
std::string bytesText(std::uint64_t bytes) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(1);
    if (bytes >= (std::uint64_t(1) << 30))
        text << bytes / double(std::uint64_t(1) << 30) << " GiB";
    else
        text << bytes / double(1 << 20) << " MiB";
    return text.str();
}
double pixels(cv::Size size) { return double(size.width) * size.height; }

struct Step {
    std::string name, outcome;
    bool failed = false;
    std::uint64_t largest = 0;
    std::string where;
    cv::Size planned;
    cv::Rect2d extent;
};
Step runStep(const std::string &name, double seconds,
             const std::function<std::string(const PipelineCallbacks &, Step &)> &work) {
    Step step;
    step.name = name;
    largest_request = 0;
    (void)largestWhere();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    PipelineCallbacks callbacks;
    callbacks.cancelled = [deadline] { return std::chrono::steady_clock::now() > deadline; };
    try {
        step.outcome = work(callbacks, step);
    } catch (const OperationCancelled &) {
        step.failed = true;
        step.outcome = "gave up after " + std::to_string(int(seconds)) + " s";
    } catch (const std::exception &error) {
        step.failed = true;
        step.outcome = std::string("failed: ") + error.what();
    }
    step.largest = largest_request;
    if (step.largest > (std::uint64_t(16) << 20))
        step.where = largestWhere();
    return step;
}

std::array<std::uint64_t, 4> cornerIds(const Document &document) {
    std::array<std::uint64_t, 4> ids{};
    for (const auto &control : document.pages[0].controls)
        if (control.music_corner >= 0)
            ids.at(control.music_corner) = control.id;
    return ids;
}
std::array<cv::Point2d, 4> cornerPlaces(const Document &document) {
    std::array<cv::Point2d, 4> places{};
    for (const auto &control : document.pages[0].controls)
        if (control.music_corner >= 0)
            places.at(control.music_corner) = control.position;
    return places;
}

std::vector<Step> editorSteps(const Document &document, const fs::path &folder, double seconds,
                              double largest_plan, const std::string &kept = {}) {
    std::vector<Step> steps;
    std::map<std::string, cv::Size> plans;
    const auto label = [](const std::string &crop) {
        return crop.empty() ? std::string("uncropped") : crop;
    };
    for (const std::string crop : {"", "tight", "loose", "content", "content-layer"}) {
        RenderOptions options;
        options.crop = crop;
        steps.push_back(runStep(
            "plan " + label(crop), seconds, [&](const PipelineCallbacks &callbacks, Step &step) {
                const auto canvas = planCanvas(document, 0, options, callbacks);
                step.planned = canvas.size;
                step.extent = cv::Rect2d(canvas.origin,
                                         canvas.origin +
                                             cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                         (canvas.size.height - 1.) / canvas.yppu));
                plans[crop] = canvas.size;
                std::ostringstream text;
                text << sizeText(canvas.size) << ", " << std::setprecision(3)
                     << pixels(canvas.size) / pixels(sourceSize(document)) << "x the photograph";
                if (!canvas.crop_failure_code.empty())
                    text << ", " << canvas.crop_failure_code;
                return text.str();
            }));
        if (steps.back().failed || pixels(plans[crop]) > largest_plan)
            continue;
        steps.push_back(runStep(
            "preview " + label(crop), seconds, [&](const PipelineCallbacks &callbacks, Step &) {
                const auto shown = renderPreview(document, 0, options, {1400, 1700}, callbacks);
                return sizeText(shown.bgr.size()) + " of " + sizeText(shown.output_size);
            }));
    }
    if (plans.count("") && pixels(plans[""]) <= largest_plan)
        steps.push_back(
            runStep("editor preview", seconds, [&](const PipelineCallbacks &callbacks, Step &) {
                auto whole = document;
                const auto uncropped = planCanvas(whole, 0, {}, callbacks);
                const auto size =
                    uncropped.unrotated_size.empty() ? uncropped.size : uncropped.unrotated_size;
                setCustomCrop(
                    whole, 0,
                    std::array<double, 4>{uncropped.origin.x, uncropped.origin.y,
                                          uncropped.origin.x + (size.width - 1) / uncropped.ppu,
                                          uncropped.origin.y + (size.height - 1) / uncropped.yppu});
                const auto shown = renderPreview(whole, 0, {}, {2200, 2400}, callbacks);
                return sizeText(shown.bgr.size()) + " of " + sizeText(shown.output_size);
            }));
    for (const std::string crop : {"", "tight"}) {
        if (!plans.count(crop) || pixels(plans[crop]) > largest_plan)
            continue;
        steps.push_back(runStep(
            "export " + label(crop), seconds, [&](const PipelineCallbacks &callbacks, Step &) {
                RenderOptions options;
                options.crop = crop;
                const auto path =
                    folder / ((kept.empty() ? "extent" : kept) + "-" + label(crop) + ".tif");
                const auto written = exportDocument(document, path, options, {}, callbacks);
                std::error_code ignored;
                const auto bytes = fs::file_size(path, ignored);
                if (kept.empty())
                    fs::remove(path, ignored);
                return sizeText(written.at(0).size) + ", " + bytesText(bytes) + " written";
            }));
    }
    return steps;
}

struct Adjustment {
    std::string label;
    std::function<void(Document &)> apply;
};
void moveCorner(Document &document, int corner, cv::Point2d place) {
    moveControlPoint(document, 0, cornerIds(document)[corner], place);
}
void dragCorner(Document &document, int corner, double reach) {
    const auto places = cornerPlaces(document);
    const cv::Point2d middle = (places[0] + places[2]) * .5;
    moveCorner(document, corner, places[corner] + (places[corner] - middle) * reach);
}
void bendSide(Document &document, int side, double reach) {
    const auto places = cornerPlaces(document);
    const cv::Point2d first = places[side], second = places[(side + 1) % 4];
    const cv::Point2d middle = (first + second) * .5, centre = (places[0] + places[2]) * .5;
    bendMusicSide(document, 0, side, middle, middle + (middle - centre) * (2. * reach));
}

std::vector<Adjustment> checkedAdjustments() {
    return {
        {"top-right corner out x5", [](Document &d) { dragCorner(d, 1, 5.); }},
        {"top-right corner out x100", [](Document &d) { dragCorner(d, 1, 100.); }},
        {"bottom-left corner out x6", [](Document &d) { dragCorner(d, 3, 6.); }},
        {"top-right corner in x0.9", [](Document &d) { dragCorner(d, 1, -.9); }},
        {"top-right corner across the page", [](Document &d) { dragCorner(d, 1, -1.5); }},
        {"top-right corner onto top-left",
         [](Document &d) {
             const auto places = cornerPlaces(d);
             moveCorner(d, 1, places[0] + (places[1] - places[0]) * .001);
         }},
        {"all corners in x0.25",
         [](Document &d) {
             for (int corner = 0; corner < 4; ++corner)
                 dragCorner(d, corner, -.75);
         }},
        {"top side bent out x2", [](Document &d) { bendSide(d, 0, 2.); }},
    };
}

std::vector<Adjustment> surveyedAdjustments() {
    std::vector<Adjustment> all{{"unadjusted", [](Document &) {}}};
    for (const double reach : {.25, .5, 1., 2., 5., 20., 100.})
        all.push_back({"top-right out x" + std::to_string(reach).substr(0, 5),
                       [=](Document &d) { dragCorner(d, 1, reach); }});
    for (int corner = 0; corner < 4; ++corner)
        for (const auto &[name, along] : std::vector<std::pair<std::string, cv::Point2d>>{
                 {"up/down", {0., 1.}}, {"sideways", {1., 0.}}, {"diagonal", {1., 1.}}}) {
            const cv::Point2d direction = along;
            all.push_back({"corner " + std::to_string(corner) + " " + name, [=](Document &d) {
                               const auto places = cornerPlaces(d);
                               const cv::Point2d middle = (places[0] + places[2]) * .5;
                               const cv::Point2d out = places[corner] - middle;
                               moveCorner(d, corner,
                                          places[corner] + cv::Point2d(direction.x * out.x * 6.,
                                                                       direction.y * out.y * 6.));
                           }});
        }
    for (const double share : {.9, .99, 1.5, 2.})
        all.push_back({"top-right in x" + std::to_string(share).substr(0, 4),
                       [=](Document &d) { dragCorner(d, 1, -share); }});
    all.push_back({"top-right onto top-left", [](Document &d) {
                       const auto places = cornerPlaces(d);
                       moveCorner(d, 1, places[0] + (places[1] - places[0]) * .001);
                   }});
    all.push_back({"top corners up", [](Document &d) {
                       const auto places = cornerPlaces(d);
                       const double height = cv::norm(places[3] - places[0]);
                       moveCorner(d, 0, places[0] + cv::Point2d(0, -2 * height));
                       moveCorner(d, 1, cornerPlaces(d)[1] + cv::Point2d(0, -2 * height));
                   }});
    all.push_back({"diagonal apart", [](Document &d) {
                       dragCorner(d, 1, 3.);
                       dragCorner(d, 3, 3.);
                   }});
    for (const double factor : {4., .25, .05})
        all.push_back({"all corners x" + std::to_string(factor).substr(0, 4), [=](Document &d) {
                           for (int corner = 0; corner < 4; ++corner)
                               dragCorner(d, corner, factor - 1.);
                       }});
    all.push_back({"top-right out, five drags", [](Document &d) {
                       for (int drag = 0; drag < 5; ++drag)
                           dragCorner(d, 1, 2.);
                   }});
    for (const double bend : {2., -.45})
        all.push_back({"top side bent x" + std::to_string(bend).substr(0, 5),
                       [=](Document &d) { bendSide(d, 0, bend); }});
    return all;
}

std::optional<Document> adjusted(const Document &automatic, const Adjustment &adjustment,
                                 std::string &refusal) {
    auto document = automatic;
    try {
        adjustment.apply(document);
        return document;
    } catch (const Error &error) {
        refusal = error.what();
        return std::nullopt;
    } catch (const std::invalid_argument &error) {
        refusal = error.what();
        return std::nullopt;
    }
}

void survey(const fs::path &photograph, const fs::path &folder) {
    largest_request = 0;
    auto automatic = openDocument(photograph);
    std::cout << "Opened " << photograph.u8string() << " (" << sizeText(sourceSize(automatic))
              << ", largest allocation " << bytesText(largest_request) << ")\n";
    if (!perspectiveRectangleShown(automatic, 0))
        addPerspectiveRectangle(automatic, 0);
    const char *only = std::getenv("DEWARPER_SURVEY_ONLY");
    std::uint64_t worst = 0;
    std::string worst_where;
    for (const auto &adjustment : surveyedAdjustments()) {
        if (only && *only) {
            bool chosen = false;
            std::istringstream names(only);
            for (std::string name; std::getline(names, name, '|');)
                chosen = chosen || adjustment.label.find(name) != std::string::npos;
            if (!chosen)
                continue;
        }
        std::cout << "== " << adjustment.label << "\n";
        std::string refusal;
        const auto document = adjusted(automatic, adjustment, refusal);
        if (!document) {
            std::cout << "   refused: " << refusal << "\n";
            continue;
        }
        std::string kept;
        if (const char *keep = std::getenv("DEWARPER_SURVEY_KEEP"); keep && *keep)
            for (const char c : adjustment.label)
                kept += std::isalnum(static_cast<unsigned char>(c)) ? c : '-';
        for (const auto &step : editorSteps(*document, folder, 120., 1e300, kept)) {
            std::cout << "   " << std::left << std::setw(22) << step.name << std::setw(12)
                      << bytesText(step.largest) << step.outcome << "\n";
            if (step.largest > (std::uint64_t(64) << 20))
                std::cout << step.where;
            if (step.largest > worst) {
                worst = step.largest;
                worst_where = adjustment.label + ", " + step.name;
            }
        }
        std::cout.flush();
    }
    std::cout << "Largest allocation asked for: " << bytesText(worst) << " (" << worst_where
              << ")\n";
}

Document photographedPage(const fs::path &folder) {
    cv::Mat image(1000, 760, CV_8UC3, cv::Scalar(40, 45, 50));
    const std::vector<cv::Point> paper{{92, 70}, {684, 58}, {700, 948}, {74, 936}};
    cv::fillConvexPoly(image, paper, cv::Scalar(200, 220, 235), cv::LINE_AA);
    for (int row = 0; row < 15; ++row)
        cv::putText(image, "PERSPECTIVE TEXT " + std::to_string(row), {140, 150 + row * 52},
                    cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(25), 2, cv::LINE_AA);
    const auto source = folder / "perspective-extent.tif";
    writeTiff(source, image, {});
    AnalysisOptions analysis;
    analysis.page_count = 1;
    analysis.music = false;
    analysis.crinkled = false;
    auto document = openDocument(source, analysis);
    if (!perspectiveRectangleShown(document, 0))
        addPerspectiveRectangle(document, 0);
    return document;
}

constexpr double kPixels = 16., kSides = 8., kBytes = 96.;

void checkAdjustments(const Document &automatic, const fs::path &folder) {
    const auto source = sourceSize(automatic);
    const double photograph = pixels(source);
    const double longest = std::max(source.width, source.height);
    const double most_pixels = kPixels * photograph * 1.01;
    std::vector<std::string> failures;
    const auto checkSteps = [&](const std::string &label, const Document &document,
                                std::uint64_t most_bytes) {
        const auto &bounds = detail::preparedProjection(document, 0)->music_bounds;
        const cv::Rect2d reference(cv::Point2d(bounds[0], bounds[1]),
                                   cv::Point2d(bounds[2], bounds[3]));
        std::uint64_t largest = 0;
        for (const auto &step : editorSteps(document, folder, 90., most_pixels)) {
            largest = std::max(largest, step.largest);
            const auto fail = [&](const std::string &why) {
                failures.push_back(label + ", " + step.name + ": " + why);
            };
            if (step.failed)
                fail(step.outcome);
            if (!step.planned.empty() &&
                (pixels(step.planned) > most_pixels ||
                 std::max(step.planned.width, step.planned.height) > kSides * longest + 8))
                fail("planned " + step.outcome);
            if (most_bytes && step.largest > most_bytes)
                fail("asked for " + bytesText(step.largest) + " at once\n" + step.where);
            if (step.name == "plan uncropped" && !step.failed && (step.extent & reference).empty())
                fail("the canvas from " + std::to_string(step.extent.x) + ", " +
                     std::to_string(step.extent.y) + " to " + std::to_string(step.extent.br().x) +
                     ", " + std::to_string(step.extent.br().y) + " misses the page");
        }
        std::cout << label << ": largest allocation " << bytesText(largest) << "\n";
        return largest;
    };
    const auto most_bytes =
        std::max(2 * checkSteps("unadjusted", automatic, 0), std::uint64_t(kBytes * photograph));
    std::uint64_t worst = 0;
    for (const auto &adjustment : checkedAdjustments()) {
        std::string refusal;
        const auto document = adjusted(automatic, adjustment, refusal);
        if (document)
            worst = std::max(worst, checkSteps(adjustment.label, *document, most_bytes));
        else
            std::cout << adjustment.label << ": refused (" << refusal << ")\n";
    }
    std::cout << "Largest allocation of every adjustment: " << bytesText(worst) << " (at most "
              << bytesText(most_bytes) << ")\n";
    if (!failures.empty()) {
        std::string message = "extreme perspective rectangles broke the page:";
        for (const auto &failure : failures)
            message += "\n  " + failure;
        throw std::runtime_error(message);
    }
}

std::optional<fs::path> manifestPhotograph(const char *key, std::size_t file = 0) {
    std::ifstream manifest_file(fs::u8path(DEWARPER_REAL_IMAGES));
    if (!manifest_file)
        return std::nullopt;
    const auto manifest = nlohmann::json::parse(manifest_file);
    const auto entry = manifest.find(key);
    if (entry == manifest.end())
        return std::nullopt;
    if (file >= entry->at("files").size())
        return std::nullopt;
    const auto photograph = fs::u8path(entry->at("root").get<std::string>()) /
                            fs::u8path(entry->at("files").at(file).get<std::string>());
    if (!fs::exists(photograph))
        return std::nullopt;
    return photograph;
}

Document openedAt(const fs::path &photograph, int analysis_size) {
    AnalysisOptions options;
    options.analysis_size = analysis_size;
    return openDocument(photograph, options);
}

void checkEdgeOnMargin() {
    const auto photograph = manifestPhotograph("edge-on-margin");
    if (!photograph)
        return;
    const auto document = openDocument(*photograph);
    const auto source = sourceSize(document);
    const auto canvas = planCanvas(document, 0, {});
    if (double(canvas.size.width) * canvas.size.height > 2. * source.width * source.height)
        throw std::runtime_error("an edge-on margin widened the canvas of " +
                                 photograph->u8string());
    const auto geometry = detail::measureCanvasGeometry(*detail::preparedProjection(document, 0),
                                                        source, document.analysis_scale);
    if (geometry.bounded)
        throw std::runtime_error("the fitted surface of " + photograph->u8string() +
                                 " turns edge-on within the photograph");
}

void checkAnalysisSizes() {
    const auto photograph = manifestPhotograph("analysis-sizes");
    if (!photograph)
        return;
    std::optional<cv::Matx33d> first;
    for (const int size : {5000, 3000, 4500, 2000}) {
        const auto rotation = openedAt(*photograph, size).pages.at(0).model.rotation;
        if (!first)
            first = rotation;
        const auto turn = first->t() * rotation;
        const double angle = std::acos(std::clamp((cv::trace(turn) - 1.) / 2., -1., 1.));
        if (angle > .15)
            throw std::runtime_error("the camera fitted to " + photograph->u8string() + " turned " +
                                     std::to_string(angle) +
                                     " radians between analysis sizes 5000 and " +
                                     std::to_string(size));
    }
}

void checkDocumentLeaves() {
    for (const int size : {5000, 4500, 2000}) {
        const auto at = " at analysis size " + std::to_string(size);
        for (std::size_t file = 0; file < 3; ++file) {
            const auto photograph = manifestPhotograph("document-leaves", file);
            if (!photograph)
                continue;
            const auto document = openedAt(*photograph, size);
            if (document.pages.size() != 2)
                throw std::runtime_error("the two leaves of " + photograph->u8string() +
                                         " were not kept" + at);
            if (file == 2 && document.pages[0].model.diagnostics.value("mode", "") != "document")
                throw std::runtime_error("the small print of " + photograph->u8string() +
                                         " was not fitted" + at);
        }
    }
}

void checkRendersAtSizes(const char *key, std::initializer_list<int> sizes) {
    const auto photograph = manifestPhotograph(key);
    if (!photograph)
        return;
    for (const int size : sizes) {
        const auto document = openedAt(*photograph, size);
        for (std::size_t page = 0; page < document.pages.size(); ++page)
            try {
                (void)planCanvas(document, page, {});
            } catch (const std::exception &error) {
                throw std::runtime_error(photograph->u8string() + " at analysis size " +
                                         std::to_string(size) +
                                         " was fitted but not rendered: " + error.what());
            }
    }
}

void checkStavesAtSizes(const char *key, std::initializer_list<int> sizes) {
    const auto photograph = manifestPhotograph(key);
    if (!photograph)
        return;
    RenderOptions tight;
    tight.crop = "tight";
    int staves = 0;
    double shape = 0., bend = 0.;
    for (const int size : sizes) {
        const auto document = openedAt(*photograph, size);
        const auto &model = document.pages.at(0).model;
        const std::string at = photograph->u8string() + " at analysis size " + std::to_string(size);
        if (model.diagnostics.value("planar_visibility_recovery", false))
            throw std::runtime_error("only a plane was fitted to " + at);
        const int count = model.diagnostics.value("staff_count", 0);
        const auto canvas = planCanvas(document, 0, tight).size;
        const double aspect = double(canvas.width) / canvas.height;
        if (count == 0)
            throw std::runtime_error("no staves were fitted to " + at);
        if (staves == 0) {
            staves = count;
            shape = aspect;
            bend = model.curvature;
        }
        if (count != staves)
            throw std::runtime_error(std::to_string(count) + " staves instead of " +
                                     std::to_string(staves) + " were fitted to " + at);
        if (std::abs(model.curvature - bend) > .25)
            throw std::runtime_error("the page bends by " + std::to_string(model.curvature) +
                                     " instead of " + std::to_string(bend) + " when fitted to " +
                                     at);
        if (std::abs(aspect / shape - 1.) > .05)
            throw std::runtime_error("the Tight crop is " + std::to_string(aspect / shape) +
                                     " times as wide for its height on " + at);
    }
}

void checkOffStaffText() {
    const auto photograph = manifestPhotograph("off-staff-text");
    if (!photograph)
        return;
    const auto model = openDocument(*photograph).pages.at(0).model;
    const auto refinement =
        model.diagnostics.value("text_row_refinement", nlohmann::json::object());
    const double before = refinement.value("text_before_px", 0.),
                 after = refinement.value("text_after_px", 0.);
    if (!refinement.value("selected", false) || !(after < before * .75))
        throw std::runtime_error("the text beside and above the staves of " +
                                 photograph->u8string() +
                                 " was left bent: " + std::to_string(before) + " to " +
                                 std::to_string(after) + " pixels");
}

void checkBarlinesWithText() {
    const auto photograph = manifestPhotograph("barlines-and-text");
    if (!photograph)
        return;
    for (const int size : {5000, 3000, 4500}) {
        const auto diagnostics = openedAt(*photograph, size).pages.at(0).model.diagnostics;
        const auto selected = [&](const char *refinement) {
            return diagnostics.value(refinement, nlohmann::json::object()).value("selected", false);
        };
        if (!selected("vertical_rule_refinement") || !selected("text_row_refinement"))
            throw std::runtime_error("the barlines and the text off the staves did not refine " +
                                     photograph->u8string() + " together at analysis size " +
                                     std::to_string(size));
    }
}

void checkGentleBend() {
    const auto photograph = manifestPhotograph("off-staff-text");
    if (!photograph)
        return;
    for (const int size : {5000, 3000, 4500, 2000}) {
        const auto model = openedAt(*photograph, size).pages.at(0).model;
        const auto choice = model.diagnostics.value("gentle_bend", nlohmann::json::object());
        if (!choice.value("selected", false) || !(choice.value("off_staff_gain", 0.) >= 2.))
            throw std::runtime_error("the surface that curls at the staves' ends was kept for " +
                                     photograph->u8string() + " at analysis size " +
                                     std::to_string(size));
    }
}

void checkFailedGentleRefit(const fs::path &photograph) {
    AnalysisOptions options;
    options.analysis_size = 3000;
    options.page_count = 1;
    options.music = true;
    std::atomic<int> checks{0};
    PipelineCallbacks counted;
    counted.cancelled = [&] { return ++checks < 0; };
    const auto steep = openDocument(photograph, options, counted).pages.at(0).model;
    PipelineCallbacks failing;
    failing.cancelled = [&] {
        if (--checks == 1)
            throw Error("could not find a visible, non-folding page surface");
        return false;
    };
    const std::string at = photograph.u8string() + " at analysis size 3000";
    try {
        const auto model = openDocument(photograph, options, failing).pages.at(0).model;
        const auto choice = model.diagnostics.value("gentle_bend", nlohmann::json::object());
        if (!choice.contains("failure") || choice.value("selected", true) ||
            model.rotation != steep.rotation || model.curvature != steep.curvature)
            throw std::runtime_error("the steep fit of " + at +
                                     " did not stand when the gentle refit failed");
    } catch (const Error &error) {
        throw std::runtime_error("a failed gentle refit ended " + at + ": " + error.what());
    }
}

double staffLengthInPitches(const fs::path &photograph) {
    const auto page = openedAt(photograph, 5000).pages.at(0);
    std::vector<double> lengths, heights, pitches;
    for (const auto &staff : page.staves) {
        if (staff.left && staff.right)
            lengths.push_back(page.model.inverse(*staff.right).x -
                              page.model.inverse(*staff.left).x);
        const auto middle = staff.x.size() / 2;
        heights.push_back(page.model.inverse({staff.x.at(middle), staff.y.at(middle)[2]}).y);
    }
    for (std::size_t staff = 1; staff < heights.size(); ++staff)
        pitches.push_back(heights[staff] - heights[staff - 1]);
    if (lengths.size() < 3 || pitches.size() < 3)
        throw std::runtime_error("too few staves were measured on " + photograph.u8string());
    const auto median = [](std::vector<double> values) {
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return values[values.size() / 2];
    };
    return median(lengths) / (median(pitches) * page.model.height_scale);
}
void checkRuledProportions() {
    for (const int pair : {0, 2}) {
        const auto curled = manifestPhotograph("ruled-leaves", pair),
                   flat = manifestPhotograph("ruled-leaves", pair + 1);
        if (!curled || !flat)
            return;
        const double ratio = staffLengthInPitches(*curled) / staffLengthInPitches(*flat);
        if (std::abs(ratio - 1.) > .05)
            throw std::runtime_error("the staves of " + curled->u8string() + " are " +
                                     std::to_string(ratio) +
                                     " times as long for their pitch as on " + flat->u8string() +
                                     ", a leaf of the same ruled paper");
    }
}

void checkPastedSlipHeight() {
    const auto photograph = manifestPhotograph("pasted-slip");
    if (!photograph)
        return;
    const double height = openedAt(*photograph, 5000).pages.at(0).model.height_scale;
    if (!(height > 1.05 && height < 1.12))
        throw std::runtime_error("the page of " + photograph->u8string() + " is made " +
                                 std::to_string(height) +
                                 " times as tall, not by what its staves' rectangle shows");
}

void checkCurlAtStaffEnds() {
    const auto photograph = manifestPhotograph("curl-at-staff-ends");
    if (!photograph)
        return;
    for (const int size : {5000, 3000}) {
        const auto model = openedAt(*photograph, size).pages.at(0).model;
        const auto choice = model.diagnostics.value("gentle_bend", nlohmann::json::object());
        if (choice.value("selected", false))
            throw std::runtime_error("the curl at the staves' ends of " + photograph->u8string() +
                                     " was taken for a gentle bend at analysis size " +
                                     std::to_string(size));
    }
    checkFailedGentleRefit(*photograph);
}

void checkCurlBesideText() {
    const auto photograph = manifestPhotograph("curl-beside-text");
    if (!photograph)
        return;
    for (const int size : {5000, 3000, 4500, 2000}) {
        const auto model = openedAt(*photograph, size).pages.at(0).model;
        const auto choice = model.diagnostics.value("gentle_bend", nlohmann::json::object());
        if (choice.value("selected", false))
            throw std::runtime_error("the curl at the staves' ends of " + photograph->u8string() +
                                     " was taken for a gentle bend at analysis size " +
                                     std::to_string(size));
    }
}

double titleWave(const cv::Mat &page) {
    cv::Mat gray, ink, labels, stats, centres;
    cv::cvtColor(page, gray, cv::COLOR_BGR2GRAY);
    const int top = gray.rows / 10;
    cv::compare(gray.rowRange(top, gray.rows * 4 / 25), 120, ink, cv::CMP_LT);
    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centres);
    const auto height = [&](int label) { return stats.at<int>(label, cv::CC_STAT_HEIGHT); };
    int tallest = 0;
    for (int label = 1; label < count; ++label)
        tallest = std::max(tallest, height(label));
    std::vector<int> letters, heights;
    for (int label = 1; label < count; ++label)
        if (2 * height(label) > tallest && stats.at<int>(label, cv::CC_STAT_AREA) > 50) {
            letters.push_back(label);
            heights.push_back(height(label));
        }
    if (heights.size() < 3)
        return INFINITY;
    std::nth_element(heights.begin(), heights.begin() + heights.size() / 2, heights.end());
    const double cap = heights[heights.size() / 2];
    std::vector<cv::Point2f> bottoms;
    for (const int label : letters)
        if (std::abs(height(label) - cap) < .12 * cap)
            bottoms.emplace_back(stats.at<int>(label, cv::CC_STAT_LEFT) +
                                     stats.at<int>(label, cv::CC_STAT_WIDTH) / 2.f,
                                 top + stats.at<int>(label, cv::CC_STAT_TOP) + height(label));
    cv::Vec4f line;
    cv::fitLine(bottoms, line, cv::DIST_L2, 0, .01, .01);
    std::vector<double> offsets;
    for (const auto &bottom : bottoms)
        offsets.push_back((bottom.y - line[3]) * line[0] - (bottom.x - line[2]) * line[1]);
    const auto [lowest, highest] = std::minmax_element(offsets.begin(), offsets.end());
    return (*highest - *lowest) / cap;
}

void checkStraightTitle() {
    const auto photograph = manifestPhotograph("straight-title");
    if (!photograph)
        return;
    for (const int size : {3000, 4500, 5000}) {
        const auto document = openedAt(*photograph, size);
        const auto wave =
            titleWave(renderPreview(document, 0, {}, planCanvas(document, 0).size).bgr);
        if (wave > .13)
            throw std::runtime_error(
                "the title of " + photograph->u8string() + " waves by " + std::to_string(wave) +
                " of its capitals' height at analysis size " + std::to_string(size));
    }
}

void checkSplitAtFold() {
    const auto photograph = manifestPhotograph("split-at-fold");
    if (!photograph)
        return;
    const auto document = openDocument(*photograph);
    constexpr double kFold = 838. / 3000.;
    const auto &pages = document.pages;
    const auto region =
        pages.back().model.diagnostics.value("source_region", std::vector<double>{});
    if (pages.size() != 2 || region.size() != 4 ||
        std::abs(region[0] / grayPixels(document).cols - kFold) > .002)
        throw std::runtime_error("the pages of " + photograph->u8string() +
                                 " are not divided at their fold");
}

using Marks = std::vector<cv::Point2d>;

void checkPagesMeetBetween(const char *key, const Marks &left, const Marks &right) {
    const auto photograph = manifestPhotograph(key);
    if (!photograph)
        return;
    const auto document = openDocument(*photograph);
    const cv::Size size = grayPixels(document).size();
    if (document.pages.size() != 2)
        throw std::runtime_error(photograph->u8string() + " is not two pages");
    const auto line = detail::meetingLine(document, 0);
    const auto beyond = [&](const Marks &marks, int side) {
        return std::any_of(marks.begin(), marks.end(), [&](cv::Point2d mark) {
            return side * line.offset({mark.x * size.width, mark.y * size.height}) > 0.;
        });
    };
    if (beyond(left, 1) || beyond(right, -1))
        throw std::runtime_error("print of one page of " + photograph->u8string() +
                                 " lies on the other's side of their boundary");
}

void checkPagesMeetClearOfLabels() {
    checkPagesMeetBetween(
        "labels-in-the-gutter",
        {{.4643, .1971}, {.4723, .3644}, {.4837, .5661}, {.4889, .7270}, {.4955, .8697}},
        {{.4795, .1496}, {.4869, .3078}, {.4975, .5210}, {.4989, .6621}, {.5123, .8608}});
}

void checkPagesMeetInTheirGutter() {
    checkPagesMeetBetween(
        "turned-gutter",
        {{.4505, .1634}, {.4590, .3364}, {.4659, .4894}, {.4747, .6842}, {.4829, .8550}},
        {{.4687, .1717}, {.4735, .3207}, {.4821, .4767}, {.4940, .6954}, {.4949, .8275}});
}

void checkStripBesidePage() {
    const auto photograph = manifestPhotograph("split-at-fold");
    if (!photograph)
        return;
    const auto strip = openedAt(*photograph, 3000).pages.at(0).model;
    if (strip.diagnostics.value("planar_visibility_recovery", false))
        throw std::runtime_error("only a plane was fitted to the facing page's strip on " +
                                 photograph->u8string() + " at analysis size 3000");
}

void checkLinesIntoFold() {
    const auto photograph = manifestPhotograph("lines-into-fold");
    if (!photograph)
        return;
    const auto gray = grayPixels(openDocument(*photograph));
    if (detectStaves(gray).front().x.back() < .92 * gray.cols)
        throw std::runtime_error("the top staff of " + photograph->u8string() +
                                 " was not followed into the fold");
}

void checkFollowedLinesWeighed() {
    const auto photograph = manifestPhotograph("followed-lines-weighed");
    if (!photograph)
        return;
    for (const int size : {5000, 3000}) {
        const auto model = openedAt(*photograph, size).pages.at(0).model;
        if (model.diagnostics.value("followed_lines", nlohmann::json::object())
                .value("selected", true))
            throw std::runtime_error("a staff followed to its end turned " +
                                     photograph->u8string() + " at analysis size " +
                                     std::to_string(size));
    }
}

void checkStaffEndsAtBinding() {
    const auto photograph = manifestPhotograph("staff-ends-at-binding");
    if (!photograph)
        return;
    const auto document = openedAt(*photograph, 5000);
    const auto &page = document.pages.at(0);
    double worst = 0.;
    for (const auto &staff : page.staves) {
        if (!staff.left || !staff.right)
            continue;
        const double short_of_end =
            std::max(staff.x.front() - staff.left->x, staff.right->x - staff.x.back());
        if (short_of_end > staff.spacing())
            throw std::runtime_error("a staff of " + photograph->u8string() +
                                     " is traced only to " + std::to_string(short_of_end) +
                                     " px from its end");
        std::vector<cv::Point2d> line;
        for (std::size_t column = 0; column < staff.x.size(); ++column)
            if (std::isfinite(staff.y[column][2]))
                line.emplace_back(staff.x[column], staff.y[column][2]);
        if (line.size() < 20)
            continue;
        const auto flat = page.model.inverse(line);
        const double first = line.front().x, width = line.back().x - first;
        std::vector<double> middle;
        std::array<std::vector<double>, 2> ends;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const double along = (line[i].x - first) / width;
            if (along > .2 && along < .8)
                middle.push_back(flat[i].y);
            else if (along < .05 || along > .95)
                ends[along > .5].push_back(flat[i].y);
        }
        std::sort(middle.begin(), middle.end());
        const double level = middle[middle.size() / 2];
        for (const auto &end : ends) {
            if (end.empty())
                continue;
            double sum = 0.;
            for (const double y : end)
                sum += std::abs(y - level);
            worst = std::max(worst, sum / end.size() * page.model.pixel_scale);
        }
    }
    if (worst > 2.5)
        throw std::runtime_error("a staff's end at the binding of " + photograph->u8string() +
                                 " departs " + std::to_string(worst) +
                                 " px from its line at analysis size 5000");
}

void checkMixedPageText() {
    const auto photograph = manifestPhotograph("mixed-text-crop");
    if (!photograph)
        return;
    const auto document = openDocument(*photograph);
    const auto &fit = document.pages.at(0);
    auto text = detail::mixedTextEnds(fit.model);
    if (fit.evidence)
        for (const auto &row : fit.evidence->text_baselines)
            text.insert(text.end(), row.begin(), row.end());
    if (text.empty())
        throw std::runtime_error("no text rows were measured on " + photograph->u8string());
    RenderOptions tight;
    tight.crop = "tight";
    const auto canvas = planCanvas(document, 0, tight);
    const auto bounds = canvas.crop.at("bounds_flat");
    const cv::Rect2d crop(cv::Point2d(bounds[0][0].get<double>(), bounds[0][1].get<double>()),
                          cv::Point2d(bounds[1][0].get<double>(), bounds[1][1].get<double>()));
    const double slack = .01 * std::max(crop.width, crop.height);
    for (const auto &point : fit.model.inverse(text))
        if (point.x < crop.x - slack || point.y < crop.y - slack || point.x > crop.br().x + slack ||
            point.y > crop.br().y + slack)
            throw std::runtime_error("the Tight crop of " + photograph->u8string() +
                                     " cut a row of its text");
}

void checkGutterLabels() {
    const auto photograph = manifestPhotograph("gutter-labels");
    if (!photograph)
        return;
    for (const int size : {5000, 3000, 4500}) {
        const auto document = openedAt(*photograph, size);
        RenderOptions tight;
        tight.crop = "tight";
        const auto canvas = planCanvas(document, 0, tight);
        const auto photo = grayPixels(document).size();
        const cv::Point2d label_foot(photo.width * .2349, photo.height * .3891);
        const double left = canvas.crop.at("bounds_flat")[0][0].get<double>();
        if (!(left <= document.pages[0].model.inverse(label_foot).x))
            throw std::runtime_error("the Tight crop of " + photograph->u8string() +
                                     " cut the labels at the gutter at analysis size " +
                                     std::to_string(size));
    }
}

void checkDocumentCameras() {
    const auto photograph = manifestPhotograph("title-spread");
    if (!photograph)
        return;
    std::vector<cv::Matx33d> first;
    for (const int size : {3000, 5000}) {
        const auto document = openedAt(*photograph, size);
        if (document.pages.size() != 2)
            throw std::runtime_error("the two leaves of " + photograph->u8string() +
                                     " were not found at analysis size " + std::to_string(size));
        for (std::size_t page = 0; page < 2; ++page) {
            const auto &rotation = document.pages[page].model.rotation;
            if (size == 3000)
                first.push_back(rotation);
            else if (cv::norm(first[page] - rotation) > .2)
                throw std::runtime_error("the camera fitted to a leaf of " +
                                         photograph->u8string() +
                                         " turned between analysis sizes 3000 and 5000");
        }
    }
}

void checkFrameBesideGutter() {
    const auto photograph = manifestPhotograph("title-spread");
    if (!photograph)
        return;
    const auto document = openedAt(*photograph, 5000);
    RenderOptions tight;
    tight.crop = "tight";
    const auto canvas = planCanvas(document, 1, tight);
    const auto photo = grayPixels(document).size();
    const cv::Point2d frame(photo.width * .5717, photo.height * .4941);
    const double left = canvas.crop.at("bounds_flat")[0][0].get<double>();
    if (!(left <= document.pages[1].model.inverse(frame).x))
        throw std::runtime_error("the Tight crop of " + photograph->u8string() +
                                 " cut the right page's frame at the gutter");
}

void checkSpreadTopOrnaments() {
    const auto photograph = manifestPhotograph("spread-top-ornaments");
    if (!photograph)
        return;
    const cv::Point2d plume(4676., 692.);
    for (const int size : {5000, 3000, 4500, 2000}) {
        const auto document = openedAt(*photograph, size);
        RenderOptions tight;
        tight.crop = "tight";
        const auto canvas = planCanvas(document, 1, tight);
        const auto &bounds = canvas.crop.at("bounds_flat");
        const auto &check = canvas.crop.at("layer_page_check");
        const auto &page = check.at("layer_outline_bounds_flat");
        const double top = bounds[0][1].get<double>(),
                     print = check.at("robust_content_bounds_flat")[0][1].get<double>();
        if (top > print)
            throw std::runtime_error("the Tight crop of " + photograph->u8string() +
                                     " cut the ornaments at the right page's top at analysis "
                                     "size " +
                                     std::to_string(size));
        if (bounds[0][0].get<double>() < page[0][0].get<double>() ||
            bounds[1][0].get<double>() > page[1][0].get<double>() ||
            bounds[1][1].get<double>() > page[1][1].get<double>())
            throw std::runtime_error("the Tight crop of " + photograph->u8string() +
                                     " took in the gutter, the page stack or the desk beside the "
                                     "right page at analysis size " +
                                     std::to_string(size));
        const auto tip = plume * document.analysis_scale;
        const auto paper = detail::measureCropPaper(document, 1).observed_mask;
        if (!paper.at<unsigned char>(cv::Point(tip)))
            throw std::runtime_error("the paper outline of " + photograph->u8string() +
                                     " cut the plume at the right page's top-left corner at "
                                     "analysis size " +
                                     std::to_string(size));
        const auto &model = document.pages.at(1).model;
        const auto at = model.inverse(tip);
        const auto opposite = model.inverse(cv::Point2d(7003., 763.) * document.analysis_scale);
        if (!(std::abs(opposite.y - at.y) < .01 * (opposite.x - at.x)))
            throw std::runtime_error("the two top ornaments of " + photograph->u8string() +
                                     " are not level at analysis size " + std::to_string(size));
        RenderOptions content;
        content.crop = "content";
        const auto box = planCanvas(document, 1, content).crop.at("bounds_flat");
        for (const auto &[crop, low] :
             {std::pair{"Tight crop", bounds[0]}, std::pair{"Content Box", box[0]}})
            if (at.x < low[0].get<double>() || std::min(at.y, opposite.y) < low[1].get<double>())
                throw std::runtime_error(std::string("the ") + crop + " of " +
                                         photograph->u8string() +
                                         " cut the ornaments at the right page's top at "
                                         "analysis size " +
                                         std::to_string(size));
    }
}

void checkGutterDirt() {
    const auto photograph = manifestPhotograph("gutter-dirt");
    if (!photograph)
        return;
    for (const int size : {3000, 4500, 5000}) {
        const auto document = openedAt(*photograph, size);
        RenderOptions content;
        content.crop = "content";
        if (!planCanvas(document, 1, content).crop.value("blank", false))
            throw std::runtime_error("the blank right page of " + photograph->u8string() +
                                     " has content at analysis size " + std::to_string(size));
    }
}

void checkGutterShadow() {
    const auto photograph = manifestPhotograph("gutter-shadow");
    if (!photograph)
        return;
    for (const int size : {5000, 3000, 2000}) {
        const auto document = openedAt(*photograph, size);
        RenderOptions tight;
        tight.crop = "tight";
        if (planCanvas(document, 0, tight).crop.value("physical_page_area_retained", 0.) > 1.)
            throw std::runtime_error("the Tight crop of " + photograph->u8string() +
                                     " at analysis size " + std::to_string(size) +
                                     " reaches beyond the page for a fleck of the gutter's shadow");
    }
}
void checkUncorrectedScanContent() {
    for (std::size_t file = 0;; ++file) {
        const auto scan = manifestPhotograph("uncorrected-scan-content", file);
        if (!scan)
            return;
        for (const int size : {5000, 3000, 4500, 2000}) {
            AnalysisOptions options;
            options.correction = Correction::None;
            options.analysis_size = size;
            const auto document = openDocument(*scan, options);
            RenderOptions content;
            content.crop = "content";
            const auto canvas = planCanvas(document, 0, content);
            if (canvas.crop.value("blank", true))
                throw std::runtime_error("the content box of " + scan->u8string() + " is blank");
            const auto bounds = canvas.crop.at("bounds_flat");
            const cv::Size whole = analysisSize(document);
            const double slack = .01 * std::max(whole.width, whole.height);
            if (bounds[0][0].get<double>() > -.5 * whole.width + slack ||
                bounds[0][1].get<double>() > -.5 * whole.height + slack ||
                bounds[1][0].get<double>() < .5 * whole.width - slack ||
                bounds[1][1].get<double>() < .5 * whole.height - slack)
                throw std::runtime_error("the content box of " + scan->u8string() +
                                         ", a scan cropped to its ink and not corrected, left " +
                                         "out part of it at analysis size " + std::to_string(size));
        }
    }
}

void checkTallRenders(const Document &document) {
    const auto projection = detail::preparedProjection(document, 0);
    const auto canvas = planCanvas(document, 0, {});
    Canvas tall = canvas;
    tall.crop = nullptr;
    tall.page_mask.release();
    tall.unrotated_size = {};
    tall.size = {3, 40000};
    tall.yppu = canvas.yppu * 40000. / canvas.size.height;
    const auto source = sourceImage(document).bgr;
    cv::Mat whole;
    try {
        whole = detail::renderRows(source, *projection, document.analysis_scale, tall, 0,
                                   tall.size.height);
    } catch (const cv::Exception &error) {
        throw std::runtime_error(std::string("a tall render reached OpenCV's limits: ") +
                                 error.what());
    }
    for (int row = 0; row < tall.size.height; row += 9973) {
        const int count = std::min(32, tall.size.height - row);
        const auto band =
            detail::renderRows(source, *projection, document.analysis_scale, tall, row, count);
        require(cv::norm(band, whole.rowRange(row, row + count), cv::NORM_INF) == 0,
                "a tall render differs from its rows rendered in bands");
    }
}
} // namespace

int main(int argc, char **argv) {
    static GuardedAllocator guarded;
    cv::Mat::setDefaultAllocator(&guarded);
    try {
        const fs::path folder = argc > 1
                                    ? fs::u8path(argv[1])
                                    : fs::temp_directory_path() / "dewarper-perspective-extent";
        fs::create_directories(folder);
        if (argc > 2) {
            for (int i = 2; i < argc; ++i)
                survey(fs::u8path(argv[i]), folder);
            return 0;
        }
        const auto document = photographedPage(folder);
        std::string failures;
        for (const auto &check : std::vector<std::function<void()>>{
                 [&] { checkTallRenders(document); },
                 [&] { checkAdjustments(document, folder); },
                 [] { checkEdgeOnMargin(); },
                 [] { checkAnalysisSizes(); },
                 [] { checkStavesAtSizes("facing-staves-sizes", {5000, 3000, 2500, 4500}); },
                 [] { checkStavesAtSizes("ragged-staff-ends", {5000, 4500, 3000, 2000}); },
                 [] { checkStavesAtSizes("labelled-staff-ends", {5000, 3000, 4500, 2000}); },
                 [] { checkRendersAtSizes("fold-between-probes", {2500, 1500}); },
                 [] { checkStavesAtSizes("fold-between-probes", {5000, 4250, 1500}); },
                 [] { checkMixedPageText(); },
                 [] { checkGutterLabels(); },
                 [] { checkGutterShadow(); },
                 [] { checkGutterDirt(); },
                 [] { checkSpreadTopOrnaments(); },
                 [] { checkDocumentCameras(); },
                 [] { checkFrameBesideGutter(); },
                 [] { checkUncorrectedScanContent(); },
                 [] { checkOffStaffText(); },
                 [] { checkBarlinesWithText(); },
                 [] { checkGentleBend(); },
                 [] { checkCurlAtStaffEnds(); },
                 [] { checkRuledProportions(); },
                 [] { checkPastedSlipHeight(); },
                 [] { checkCurlBesideText(); },
                 [] { checkStraightTitle(); },
                 [] { checkDocumentLeaves(); },
                 [] { checkSplitAtFold(); },
                 [] { checkPagesMeetClearOfLabels(); },
                 [] { checkPagesMeetInTheirGutter(); },
                 [] { checkStripBesidePage(); },
                 [] { checkLinesIntoFold(); },
                 [] { checkFollowedLinesWeighed(); },
                 [] { checkStaffEndsAtBinding(); }})
            try {
                check();
            } catch (const std::exception &error) {
                failures += std::string(error.what()) + "\n";
            }
        if (!failures.empty())
            throw std::runtime_error(failures);
        std::cout << "Extreme perspective rectangle checks passed.\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
