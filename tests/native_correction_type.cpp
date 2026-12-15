#include "dewarper/flat_page.hpp"
#include "dewarper/pipeline.hpp"
#include "dewarper/project_batch.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;
using json = nlohmann::json;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

constexpr int kWidth = 1000, kHeight = 1400;

struct Photograph {
    fs::path path;
    cv::Mat homography;
    std::array<cv::Point2d, 4> corners;
};

cv::Mat score() {
    cv::Mat page(kHeight, kWidth, CV_8UC3, cv::Scalar(236, 242, 244));
    const cv::Scalar ink(28, 28, 28);
    for (int y = 140; y < kHeight - 160; y += 150) {
        for (int line = 0; line < 5; ++line)
            cv::line(page, {90, y + line * 14}, {910, y + line * 14}, ink, 2, cv::LINE_AA);
        for (int x : {90, 500, 910})
            cv::line(page, {x, y}, {x, y + 56}, ink, 3);
        for (int x = 140, step = 0; x < 880; x += 52, ++step) {
            const int head = y + 7 * (step % 8);
            cv::ellipse(page, {x, head}, {8, 6}, -20, 0, 360, ink, cv::FILLED, cv::LINE_AA);
            cv::line(page, {x + 7, head}, {x + 7, head - 44}, ink, 2, cv::LINE_AA);
        }
        cv::putText(page, "The little birds fly above the old field.", {110, y + 100},
                    cv::FONT_HERSHEY_SIMPLEX, .8, ink, 2, cv::LINE_AA);
    }
    return page;
}

cv::Matx33d turned(double x, double y, double z) {
    const cv::Matx33d about_x(1, 0, 0, 0, std::cos(x), -std::sin(x), 0, std::sin(x), std::cos(x)),
        about_y(std::cos(y), 0, std::sin(y), 0, 1, 0, -std::sin(y), 0, std::cos(y)),
        about_z(std::cos(z), -std::sin(z), 0, std::sin(z), std::cos(z), 0, 0, 0, 1);
    return about_z * about_y * about_x;
}

Photograph photographed(const fs::path &path, const cv::Mat &page, const cv::Matx33d &rotation,
                        double distance, double focal, cv::Size size) {
    const cv::Matx33d camera(focal, 0, size.width / 2., 0, focal, size.height / 2., 0, 0, 1),
        centred(1, 0, -page.cols / 2., 0, 1, -page.rows / 2., 0, 0, 1);
    const cv::Matx33d plane(rotation(0, 0), rotation(0, 1), 0, rotation(1, 0), rotation(1, 1), 0,
                            rotation(2, 0), rotation(2, 1), distance);
    const cv::Matx33d homography = camera * plane * centred;
    Photograph photo{path, cv::Mat(homography), {}};
    cv::Mat pixels(size, CV_8UC3, cv::Scalar(52, 60, 74));
    cv::warpPerspective(page, pixels, photo.homography, pixels.size(), cv::INTER_AREA,
                        cv::BORDER_TRANSPARENT);
    cv::imwrite(path.string(), pixels);
    const std::array<cv::Point2d, 4> corners{cv::Point2d(0, 0),
                                             {page.cols - 1., 0},
                                             {page.cols - 1., page.rows - 1.},
                                             {0, page.rows - 1.}};
    std::vector<cv::Point2d> mapped;
    cv::perspectiveTransform(std::vector<cv::Point2d>(corners.begin(), corners.end()), mapped,
                             photo.homography);
    for (std::size_t corner = 0; corner < 4; ++corner)
        photo.corners[corner] = mapped[corner];
    return photo;
}

Photograph tiltedScore(const fs::path &path) {
    return photographed(path, score(), turned(.42, -.26, .07), 2300, 1800, {1600, 2000});
}

AnalysisOptions chosen(Correction correction) {
    AnalysisOptions options;
    options.orientation = 0;
    options.correction = correction;
    return options;
}

bool flat(const PageModel &model) {
    return model.curvature == 0 && model.skew == 0 && model.bend_rate == 0 && model.twist == 0 &&
           model.taper == 0 && model.radial == 0 && model.height_grid.empty() &&
           model.offset_grid.empty();
}

cv::Point2d photographedPoint(const Photograph &photo, cv::Point2d point) {
    std::vector<cv::Point2d> mapped;
    cv::perspectiveTransform(std::vector<cv::Point2d>{point}, mapped, photo.homography);
    return mapped.front();
}

double angle(cv::Point2d a, cv::Point2d b) { return std::atan2(b.y - a.y, b.x - a.x); }

void requireRectangle(const Document &document, const Photograph &photo, const std::string &what) {
    std::array<cv::Point2d, 4> corner;
    for (std::size_t i = 0; i < 4; ++i)
        corner[i] = sourceToPage(document, 0, photo.corners[i]);
    const double top = cv::norm(corner[1] - corner[0]), bottom = cv::norm(corner[2] - corner[3]),
                 left = cv::norm(corner[3] - corner[0]), right = cv::norm(corner[2] - corner[1]);
    const double aspect = (top + bottom) / (left + right), expected = double(kWidth) / kHeight;
    require(std::abs(aspect / expected - 1) < .015, what + " is not the page's shape: aspect " +
                                                        std::to_string(aspect) + " for " +
                                                        std::to_string(expected));
    for (std::size_t i = 0; i < 4; ++i) {
        const auto before = corner[(i + 3) % 4], at = corner[i], after = corner[(i + 1) % 4];
        double turn = std::abs(angle(at, after) - angle(before, at));
        turn = std::abs(std::remainder(turn, 2 * M_PI));
        require(std::abs(turn - M_PI / 2) < .006,
                what + " has a corner of " + std::to_string(turn * 180 / M_PI) + " degrees");
    }
    for (int y = 140; y < kHeight - 160; y += 450) {
        std::vector<cv::Point2d> line;
        for (int x = 100; x <= 900; x += 100)
            line.push_back(sourceToPage(document, 0, photographedPoint(photo, cv::Point2d(x, y))));
        const auto first = line.front(), last = line.back();
        const auto direction = (last - first) * (1. / cv::norm(last - first));
        for (const auto &point : line) {
            const auto offset = point - first;
            require(std::abs(offset.x * direction.y - offset.y * direction.x) < .002 * top,
                    what + " bends a staff line");
        }
    }
}

void checkFlatPage(const fs::path &folder) {
    const auto photo = tiltedScore(folder / "tilted-score.png");
    const auto document = openDocument(photo.path, chosen(Correction::Perspective));
    require(document.pages.size() == 1, "a tilted score with Perspective Only is not one page");
    const auto &model = document.pages[0].model;
    require(flat(model), "a page with Perspective Only is not flat");
    require(model.diagnostics.value("correction", "") == "perspective" &&
                model.diagnostics.value("staff_count", 0) >= 3,
            "a page with Perspective Only was not fitted from its staves");
    require(!document.pages[0].controls.empty(),
            "a page with Perspective Only has no control points");
    requireRectangle(document, photo, "a tilted score with Perspective Only");
    require(document.options.correction == Correction::Perspective && !document.options.crinkled,
            "a document did not keep the Correction type it was asked for");

    const auto full = openDocument(photo.path, chosen(Correction::Full));
    require(full.options.correction == Correction::Full,
            "a document did not keep Correction type Full");
    require(full.pages[0].model.diagnostics.value("correction", "") != "perspective",
            "a page with Correction type Full was flattened");

    auto edited = document;
    const auto middle = sourceToPage(edited, 0, photographedPoint(photo, {500., 700.}));
    const double width = cv::norm(sourceToPage(edited, 0, photo.corners[1]) -
                                  sourceToPage(edited, 0, photo.corners[0]));
    const auto added = addControlPoint(edited, 0, middle);
    moveControlPoint(edited, 0, added, middle + cv::Point2d(.012, -.008) * width);
    require(cv::norm(sourceToPage(edited, 0, photographedPoint(photo, {500., 700.})) - middle) >
                .005 * width,
            "a control point did not move a page with Perspective Only");
    resetControlPoints(edited, 0);
    require(flat(edited.pages[0].model) &&
                cv::norm(sourceToPage(edited, 0, photo.corners[2]) -
                         sourceToPage(document, 0, photo.corners[2])) < 1e-6,
            "Reset Staff Points did not return a page with Perspective Only to its flat fit");
    if (!perspectiveRectangleShown(edited, 0))
        addPerspectiveRectangle(edited, 0);
    require(perspectiveRectangleShown(edited, 0),
            "a page with Perspective Only did not take a perspective rectangle");

    const auto rendered = renderPreview(document, 0, RenderOptions{}, {600, 800});
    require(!rendered.bgr.empty(), "a page with Perspective Only did not render");
}

bool turnedOnly(const PageModel &model) {
    return model.rotation(0, 2) == 0 && model.rotation(1, 2) == 0 && model.rotation(2, 0) == 0 &&
           model.rotation(2, 1) == 0;
}

cv::Mat bowed(const cv::Mat &page, double sagitta) {
    cv::Mat across(page.size(), CV_32F), down(page.size(), CV_32F), result;
    const double half = page.cols / 2.;
    for (int y = 0; y < page.rows; ++y)
        for (int x = 0; x < page.cols; ++x) {
            const double t = (x - half) / half;
            across.at<float>(y, x) = float(x);
            down.at<float>(y, x) = float(y + sagitta * (t * t - 1));
        }
    cv::remap(page, result, across, down, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return result;
}

void checkFlatFit(const fs::path &folder) {
    const auto facing = photographed(folder / "facing-score.png", score(), turned(0, 0, .09), 2300,
                                     1800, {1600, 2000});
    const auto upright = openDocument(facing.path, chosen(Correction::Perspective));
    const auto &model = upright.pages.at(0).model;
    require(turnedOnly(model) && !model.diagnostics.at("flat_fit").value("perspective", true),
            "a score facing the camera was not corrected by a rotation alone");
    requireRectangle(upright, facing, "a turned score with Perspective Only");
    require(pageFlatness(model).verdict == Flatness::Verdict::Flat,
            "a flat score facing the camera is not found flat");

    const auto tilted = tiltedScore(folder / "flat-score.png");
    const auto perspective = openDocument(tilted.path, chosen(Correction::Perspective));
    const auto &fit = perspective.pages.at(0).model;
    require(fit.diagnostics.at("flat_fit").value("perspective", false) && !turnedOnly(fit),
            "a tilted score was not corrected for perspective");
    require(pageFlatness(fit).verdict == Flatness::Verdict::Flat,
            "a flat tilted score is not found flat");

    const auto rotated = openDocument(tilted.path, chosen(Correction::Rotation));
    require(turnedOnly(rotated.pages.at(0).model) &&
                rotated.pages[0].model.diagnostics.value("correction", "") == "rotation",
            "Rotation corrected more than the page's rotation");
    const auto session = folder / "rotation.dewarper";
    saveSession(session, rotated);
    require(readProjectJson(session).at("analysis").value("correction", "") == "rotation" &&
                loadSession(session).options.correction == Correction::Rotation,
            "a session did not keep Rotation");

    const auto curved = photographed(folder / "curved-score.png", bowed(score(), 14),
                                     turned(.2, -.1, .03), 2300, 1800, {1600, 2000});
    const auto bent = openDocument(curved.path, chosen(Correction::Perspective));
    const auto flatness = pageFlatness(bent.pages.at(0).model);
    require(flat(bent.pages[0].model) && flatness.verdict == Flatness::Verdict::Curved &&
                flatness.bend > 3 * flatness.bend_error,
            "a curved score with Perspective Only is not found curved");
}

std::vector<unsigned char> withExif(std::vector<unsigned char> jpeg, double millimetres,
                                    double per_inch, int equivalent) {
    std::vector<unsigned char> tiff{'I', 'I', 42, 0};
    const auto u16 = [&](unsigned value) {
        tiff.push_back(value & 255);
        tiff.push_back((value >> 8) & 255);
    };
    const auto u32 = [&](unsigned value) {
        u16(value & 65535);
        u16(value >> 16);
    };
    const unsigned entries = millimetres > 0 ? 4 : 1, values = 26 + 2 + 12 * entries + 4;
    u32(8);
    u16(1);
    u16(0x8769);
    u16(4);
    u32(1);
    u32(26);
    u32(0);
    u16(entries);
    if (millimetres > 0) {
        for (const unsigned tag : {0x920A, 0xA20E}) {
            u16(tag);
            u16(5);
            u32(1);
            u32(values + (tag == 0x920A ? 0 : 8));
        }
        u16(0xA210);
        u16(3);
        u32(1);
        u32(2);
    }
    u16(0xA405);
    u16(3);
    u32(1);
    u32(equivalent);
    u32(0);
    for (const double value : {millimetres, per_inch})
        if (millimetres > 0) {
            u32(unsigned(std::lround(value * 1000)));
            u32(1000);
        }
    std::vector<unsigned char> segment{0xFF, 0xE1, 0, 0, 'E', 'x', 'i', 'f', 0, 0};
    segment.insert(segment.end(), tiff.begin(), tiff.end());
    segment[2] = (segment.size() - 2) >> 8;
    segment[3] = (segment.size() - 2) & 255;
    jpeg.insert(jpeg.begin() + 2, segment.begin(), segment.end());
    return jpeg;
}

void checkFocalLength(const fs::path &folder) {
    std::vector<unsigned char> encoded;
    cv::imencode(".jpg", cv::Mat(400, 300, CV_8UC3, cv::Scalar(200, 210, 220)), encoded);
    const auto written = [&](const std::string &name, const std::vector<unsigned char> &bytes) {
        const auto path = folder / name;
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
        return readImage(path, 0, 0).metadata.focal_length;
    };
    const auto camera = written("camera.jpg", withExif(encoded, 4.2, 2540, 50));
    require(camera && std::abs(*camera - 420) < .01,
            "the focal length of a camera's photograph was not read");
    const auto phone = written("phone.jpg", withExif(encoded, 0, 0, 26));
    require(phone && std::abs(*phone - 26 * 500 / std::hypot(36., 24.)) < .01,
            "the 35 mm focal length of a phone's photograph was not read");
    require(!written("plain.jpg", encoded), "a photograph without EXIF has a focal length");
}

void checkChanges(const fs::path &folder) {
    const auto photo = tiltedScore(folder / "changed-score.png");
    const auto full = openDocument(photo.path, chosen(Correction::Full));
    ProjectImage image(std::make_shared<Document>(full));
    const auto same = [&](const Document &a, const Document &b) {
        for (const cv::Point2d source : {cv::Point2d(400., 400.), cv::Point2d(900., 1300.)})
            if (cv::norm(sourceToPage(a, 0, source) - sourceToPage(b, 0, source)) > 1e-6)
                return false;
        return true;
    };
    require(!correctsWholeImage(image, 0, chosen(Correction::Perspective)),
            "Perspective Only for a corrected page is the whole image's");
    reanalyzeProjectPage(image, 0, chosen(Correction::Perspective));
    require(image.document->pages.size() == 1 && flat(image.document->pages[0].model) &&
                image.analysisOptions(0).correction == Correction::Perspective,
            "a page given Perspective Only is not flat");
    requireRectangle(*image.document, photo, "a page given Perspective Only");
    reanalyzeProjectPage(image, 0, chosen(Correction::Full));
    require(image.analysisOptions(0).correction == Correction::Full && same(*image.document, full),
            "a page given Full again is not as its analysis corrects it");
    reanalyzeProjectPage(image, 0, chosen(Correction::None));
    require(detail::withoutAutoCorrection(image.document->pages[0]) &&
                !corrects(image.analysisOptions(0)),
            "a page given None is not the photograph");
    require(correctsWholeImage(image, 0, chosen(Correction::Perspective)),
            "Perspective Only for an uncorrected image is not the whole image's");
    reanalyzeProjectPage(image, 0, chosen(Correction::Perspective));
    require(flat(image.document->pages[0].model) &&
                !detail::withoutAutoCorrection(image.document->pages[0]),
            "an uncorrected image given Perspective Only is not corrected as a flat page");
    requireRectangle(*image.document, photo, "an uncorrected image given Perspective Only");
}

void checkSaved(const fs::path &folder) {
    const auto photo = tiltedScore(folder / "saved-score.png");
    const auto document = openDocument(photo.path, chosen(Correction::Perspective));
    const auto session = folder / "perspective.dewarper";
    saveSession(session, document);
    const auto saved = readProjectJson(session);
    require(saved.value("version", 0) == 6 &&
                saved.at("analysis").value("correction", "") == "perspective",
            "a session did not record Perspective Only");
    const auto restored = loadSession(session);
    require(restored.options.correction == Correction::Perspective &&
                flat(restored.pages.at(0).model),
            "a session did not keep a page with Perspective Only");
    requireRectangle(restored, photo, "a restored page with Perspective Only");

    auto draft = settingsDraftOf(chosen(Correction::Perspective), RenderOptions{});
    require(draft.correction == 1 && draftAnalysis(draft).correction == Correction::Perspective,
            "Perspective Only is not the Correction choice 1");
    require(settingsJson(draft).value("correction", -1) == 1 &&
                settingsFromJson(settingsJson(draft)).correction == 1,
            "a settings draft did not keep Perspective Only");
    const auto legacy = settingsFromJson({{"music", 3}});
    require(legacy.correction == 2 && legacy.music == 0,
            "a draft's Content No Auto-Correction is not Correction type None, Content Automatic");
    AnalysisOptions old;
    setContentChoice(old, kUncorrectedContent);
    require(old.correction == Correction::None && !old.music,
            "the Content number of No Auto-Correction is not Correction type None");

    BatchProject project;
    project.images.emplace_back(std::make_shared<Document>(document), RenderOptions{});
    ProjectDefaults defaults;
    defaults.analysis = chosen(Correction::Perspective);
    initializeProjectDefaults(project, defaults);
    require(project.gui_state.at("import_defaults").value("correction", -1) == 1,
            "the import defaults did not record Perspective Only");
    const auto file = folder / "perspective-project.dewarper";
    saveProject(file, project);
    const BatchProject loaded(loadProject(file));
    require(loaded.images.at(0).analysisOptions(0).correction == Correction::Perspective &&
                loaded.images[0].document->options.correction == Correction::Perspective &&
                flat(loaded.images[0].document->pages.at(0).model),
            "a project did not keep its image's Perspective Only");
    PendingImage plain;
    plain.source = fs::absolute(photo.path);
    require(importSettings(loaded, plain).analysis.correction == Correction::Perspective,
            "the import defaults' Perspective Only is not taken");

    auto newer = readProjectJson(file);
    newer["version"] = 7;
    writeProjectJson(folder / "newer.dewarper", newer);
    bool refused = false;
    try {
        loadProject(folder / "newer.dewarper");
    } catch (const NewerProject &) {
        refused = true;
    }
    require(refused, "a later release's project was opened");
}

void checkSpread(const fs::path &folder) {
    cv::Mat pixels(1400, 2000, CV_8UC3, cv::Scalar(45, 42, 40));
    auto page = score();
    cv::Mat half;
    cv::resize(page, half, {}, .62, .62, cv::INTER_AREA);
    half.copyTo(pixels(cv::Rect(150, 120, half.cols, half.rows)));
    half.copyTo(pixels(cv::Rect(1000, 120, half.cols, half.rows)));
    const auto path = folder / "spread.png";
    cv::imwrite(path.string(), pixels);
    auto options = chosen(Correction::Perspective);
    options.page_count = 2;
    const auto document = openDocument(path, options);
    require(document.pages.size() == 2, "a spread with Perspective Only is not two pages");
    for (const auto &fitted : document.pages)
        require(flat(fitted.model), "a page of a spread with Perspective Only is not flat");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-correction-type";
        fs::create_directories(folder);
        checkFlatPage(folder);
        checkChanges(folder);
        checkSaved(folder);
        checkSpread(folder);
        checkFlatFit(folder);
        checkFocalLength(folder);
        std::cout << "Correction type checks passed.\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Correction type check failed: " << error.what() << '\n';
        return 1;
    }
}
