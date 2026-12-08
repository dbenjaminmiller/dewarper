#include "dewarper/page_geometry.hpp"
#include "dewarper/pipeline.hpp"
#include "dewarper/page_folds.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace dewarper;
namespace {
using Json = nlohmann::json;
double number(const Json &value) {
    const auto word = std::stoull(value.get<std::string>(), nullptr, 16);
    static_assert(sizeof(word) == sizeof(double));
    double result;
    std::memcpy(&result, &word, sizeof(result));
    return result;
}
cv::Point2d point(const Json &value) { return {number(value.at(0)), number(value.at(1))}; }
std::vector<StaffTrace> staves(const Json &values) {
    std::vector<StaffTrace> result;
    for (const auto &value : values) {
        StaffTrace staff;
        for (const auto &x : value.at("x"))
            staff.x.push_back(number(x));
        for (const auto &row : value.at("y")) {
            if (row.size() != 5)
                throw std::runtime_error("fixture staff must have five lines");
            std::array<double, 5> ys;
            for (int i = 0; i < 5; ++i)
                ys[i] = number(row.at(i));
            staff.y.push_back(ys);
        }
        if (staff.x.size() != staff.y.size())
            throw std::runtime_error("fixture samples disagree");
        if (!value.at("left").is_null())
            staff.left = point(value.at("left"));
        if (!value.at("right").is_null())
            staff.right = point(value.at("right"));
        staff.confidence = number(value.at("confidence"));
        result.push_back(std::move(staff));
    }
    return result;
}
void check(const Json &fixture) {
    const auto name = fixture.at("name").get<std::string>();
    const auto shape = fixture.at("shape");
    const cv::Size size(shape.at(1).get<int>(), shape.at(0).get<int>());
    const auto model = fitPage(staves(fixture.at("staves")), size, false);
    if (!model.diagnostics.at("fit_success").get<bool>())
        throw std::runtime_error(name + ": fit failed");
    std::vector<cv::Point2d> actual, reference;
    cv::Point2d actualCenter{}, referenceCenter{};
    const auto &samples = fixture.at("probe");
    if (samples.size() != fixture.at("reference_inverse").size() || samples.empty())
        throw std::runtime_error(name + ": invalid reference samples");
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto image = point(samples.at(i));
        const auto flat = model.inverse(image);
        const auto roundtrip = model.forward(flat);
        if (!std::isfinite(flat.x) || !std::isfinite(flat.y) || !std::isfinite(roundtrip.x) ||
            !std::isfinite(roundtrip.y) || cv::norm(roundtrip - image) > 1e-5)
            throw std::runtime_error(name + ": invalid projection round trip");
        actual.push_back(flat);
        reference.push_back(point(fixture.at("reference_inverse").at(i)));
        actualCenter += flat;
        referenceCenter += reference.back();
    }
    const auto translation = (actualCenter - referenceCenter) / double(actual.size());
    const double scale = number(fixture.at("reference_pixels_per_unit"));
    double maximum = 0.;
    for (std::size_t i = 0; i < actual.size(); ++i)
        maximum = std::max(maximum, cv::norm(actual[i] - reference[i] - translation) * scale);
    std::cout << name << ": maximum reference displacement " << maximum << " pixels\n";
    if (!(maximum <= fixture.at("maximum_displacement_pixels").get<double>()))
        throw std::runtime_error(name + ": changed original ARM64 fit geometry");
}
Document manualDocument() {
    Document document;
    document.image.bgr = cv::Mat(800, 600, CV_8UC3, cv::Scalar::all(245));
    document.analysis_bgr = document.image.bgr;
    cv::cvtColor(document.analysis_bgr, document.gray, cv::COLOR_BGR2GRAY);
    document.analysis_scale = 1.;
    document.pages.resize(1);
    auto &page = document.pages.front();
    page.model = PageModel(cv::Matx33d::eye(), {0, 0, 1}, 900., {300., 400.}, .17, .045, 600., .87);
    const auto from = page.model.inverse(cv::Point2d(80, 80)),
               to = page.model.inverse(cv::Point2d(520, 720));
    page.model.music_bounds = {from.x, from.y, to.x, to.y};
    page.folds = std::vector<BoundingFold>{};
    return document;
}
Json manualObservations() {
    const auto original = manualDocument();
    const std::vector<cv::Point2d> source{{90, 100},  {290, 110}, {510, 130},
                                          {110, 390}, {300, 410}, {490, 400},
                                          {100, 710}, {310, 690}, {500, 700}};
    std::vector<cv::Point2d> page;
    for (const auto &position : source)
        page.push_back(sourceToPage(original, 0, position));
    Json result = Json::array();
    const auto observe = [&](Document &document, const char *name) {
        Json entry = {{"name", name},
                      {"inverse", Json::array()},
                      {"forward", Json::array()},
                      {"fold", Json::array()}};
        for (std::size_t index = 0; index != source.size(); ++index) {
            const auto inverse = sourceToPage(document, 0, source[index]);
            const auto forward = pageToSource(document, 0, page[index]);
            entry["inverse"].push_back({inverse.x, inverse.y});
            entry["forward"].push_back({forward.x, forward.y});
        }
        setCustomCrop(document, 0, document.pages[0].model.music_bounds);
        RenderOptions options;
        options.width = 1200;
        options.extra_crop_margin = 7;
        const auto canvas = planCanvas(document, 0, options);
        entry["canvas"] = {canvas.origin.x, canvas.origin.y,   canvas.ppu,
                           canvas.yppu,     canvas.size.width, canvas.size.height};
        const auto folds = pageFolds(document, 0);
        for (const auto &line : pageFoldLines(document, 0, folds)) {
            for (const auto index : {std::size_t(0), line.size() / 4, line.size() / 2,
                                     3 * line.size() / 4, line.size() - 1}) {
                const auto point = line.at(index);
                entry["fold"].push_back({point.x, point.y});
            }
        }
        result.push_back(std::move(entry));
    };
    for (int axis = 0; axis != 2; ++axis) {
        auto document = original;
        const auto a = axis == 0 ? cv::Point2d(170, 130) : cv::Point2d(90, 300);
        const auto b = axis == 0 ? cv::Point2d(200, 680) : cv::Point2d(510, 330);
        const auto from = sourceToPage(document, 0, a), to = sourceToPage(document, 0, b);
        const auto guide = addGuide(document, 0, from, to, axis);
        observe(document, axis == 0 ? "vertical-guide" : "horizontal-guide");
        const auto middle = sourceToPage(document, 0, (a + b) * .5);
        const auto handle = addGuidePoint(document, 0, guide, middle);
        moveControlPoint(document, 0, handle,
                         sourceToPage(document, 0, (a + b) * .5 + cv::Point2d(19, -13)));
        observe(document,
                axis == 0 ? "vertical-guide-moved-middle" : "horizontal-guide-moved-middle");
    }
    {
        auto document = original;
        addPerspectiveRectangle(document, 0);
        const auto controls = document.pages[0].controls;
        for (const auto &control : controls) {
            if (control.music_corner != 0 && control.music_corner != 2)
                continue;
            const auto position =
                pageToSource(document, 0, control.position) +
                (control.music_corner == 0 ? cv::Point2d(14, -9) : cv::Point2d(-11, 16));
            moveControlPoint(document, 0, control.id, sourceToPage(document, 0, position));
        }
        observe(document, "perspective-rectangle");
    }
    {
        auto document = original;
        addPageFold(document, 0, sourceToPage(document, 0, {240, 400}));
        for (double y : {150., 400., 650.})
            addPageFoldPoint(document, 0, 0, sourceToPage(document, 0, {240, y}));
        const auto handles = pageFolds(document, 0).front().fold.editable_points;
        if (handles.size() != 3)
            throw std::runtime_error("manual fold fixture did not create three handles");
        movePageFoldPoint(document, 0, 0, handles[1], sourceToPage(document, 0, {285, 415}));
        observe(document, "curved-page-fold");
    }
    return result;
}
void checkManual(const Json &fixture) {
    const auto observed = manualObservations();
    const auto &reference = fixture.at("cases");
    if (observed.size() != 6 || observed.size() != reference.size())
        throw std::runtime_error("incomplete manual geometry fixtures");
    const double tolerance = fixture.at("maximum_displacement_pixels");
    for (std::size_t i = 0; i != observed.size(); ++i) {
        const auto &actual = observed[i], &expected = reference[i];
        const auto name = actual.at("name").get<std::string>();
        if (actual.at("name") != expected.at("name"))
            throw std::runtime_error("manual geometry fixture order changed");
        const double ppu = std::max(expected.at("canvas")[2].get<double>(),
                                    expected.at("canvas")[3].get<double>());
        double maximum = 0.;
        for (const auto *field : {"inverse", "forward", "fold"}) {
            const auto &a = actual.at(field), &b = expected.at(field);
            if (a.size() != b.size())
                throw std::runtime_error(name + ": sample count changed");
            for (std::size_t index = 0; index != a.size(); ++index) {
                const cv::Point2d delta(a[index][0].get<double>() - b[index][0].get<double>(),
                                        a[index][1].get<double>() - b[index][1].get<double>());
                const double distance =
                    cv::norm(delta) * (std::string(field) == "forward" ? 1. : ppu);
                if (!std::isfinite(distance))
                    throw std::runtime_error(name + ": invalid manual geometry");
                maximum = std::max(maximum, distance);
            }
        }
        for (int component = 0; component != 6; ++component) {
            const double delta = std::abs(actual.at("canvas")[component].get<double>() -
                                          expected.at("canvas")[component].get<double>());
            if (!std::isfinite(delta) || delta * (component < 2 ? ppu : 1.) > tolerance)
                throw std::runtime_error(name + ": manual crop canvas changed");
        }
        std::cout << name << ": maximum ARM64 reference displacement " << maximum << " pixels\n";
        if (maximum > tolerance)
            throw std::runtime_error(name + ": manual geometry differs from ARM64 reference");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("expected the fixed-observation fixture path");
        std::ifstream input(argv[1]);
        Json fixtures;
        input >> fixtures;
        if (fixtures.at("cases").size() != 2)
            throw std::runtime_error("incomplete fit fixtures");
        for (const auto &fixture : fixtures.at("cases"))
            check(fixture);
        std::ifstream manual(std::filesystem::path(argv[1]).parent_path() /
                             "manual-fit-consistency.json");
        Json manual_fixture;
        manual >> manual_fixture;
        checkManual(manual_fixture);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "fit consistency: " << error.what() << '\n';
        return 1;
    }
}
