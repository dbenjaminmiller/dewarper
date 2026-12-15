#include "dewarper/layer_separation.hpp"
#include "dewarper/leaf_outline.hpp"
#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

cv::Mat grained(cv::Mat photo, int seed) {
    cv::Mat grain(photo.size(), CV_16SC3), noisy;
    cv::RNG random(seed);
    random.fill(grain, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2.5));
    photo.convertTo(noisy, CV_16SC3);
    noisy += grain;
    noisy.convertTo(photo, CV_8UC3);
    return photo;
}

cv::Mat text(cv::Size size, cv::Rect area, int rows) {
    cv::Mat print = cv::Mat::zeros(size, CV_8U);
    const int pitch = area.height / rows;
    for (int row = 0; row < rows; ++row)
        cv::putText(print,
                    row % 2 ? "quand le jour se leve sur la mer" : "Sonate pour violon et piano",
                    {area.x, area.y + pitch * row + pitch / 2}, cv::FONT_HERSHEY_COMPLEX, 1.1, 255,
                    3, cv::LINE_AA);
    cv::threshold(print, print, 127, 255, cv::THRESH_BINARY);
    return print;
}

double inside(const cv::Mat &mask, const cv::Mat &region) {
    return double(cv::countNonZero(mask & region)) / std::max(1, cv::countNonZero(region));
}

cv::Mat rectangle(cv::Size size, cv::Rect area) {
    cv::Mat mask = cv::Mat::zeros(size, CV_8U);
    mask(area & cv::Rect({}, size)).setTo(255);
    return mask;
}

fs::path written(const fs::path &folder, const char *name, const cv::Mat &photo) {
    const auto path = folder / name;
    cv::imwrite(path.string(), photo);
    return path;
}

void stackedLeaves(const fs::path &folder) {
    cv::Mat photo(1600, 1400, CV_8UC3, cv::Scalar(70, 120, 170));
    const cv::Rect leaf(150, 100, 1000, 1400);
    for (int k = 2; k >= 1; --k) {
        const cv::Rect below = leaf + cv::Point(30 * k, 6 * k);
        photo(below).setTo(cv::Scalar(200 - 8 * k, 210 - 8 * k, 218 - 8 * k));
        cv::line(photo, below.tl() + cv::Point(below.width - 1, 0), below.br() - cv::Point(1, 1),
                 cv::Scalar(150, 158, 165), 3);
    }
    photo(leaf).setTo(cv::Scalar(205, 216, 225));
    cv::line(photo, leaf.tl() + cv::Point(leaf.width - 1, 0), leaf.br() - cv::Point(1, 1),
             cv::Scalar(160, 168, 175), 3);
    cv::GaussianBlur(photo, photo, {0, 0}, .8);
    photo.setTo(cv::Scalar(40, 42, 46), text(photo.size(), {260, 260, 800, 1100}, 12));
    const auto document = openDocument(written(folder, "stacked-leaves.png", grained(photo, 3)));
    const auto found = leafOutline(document, 0);
    const cv::Rect bounds = cv::boundingRect(found.mask);
    require(std::abs(bounds.br().x - leaf.br().x) <= 12,
            "the leaf took in the leaves stacked beneath it: right edge " +
                std::to_string(bounds.br().x) + " instead of " + std::to_string(leaf.br().x));
    require(inside(found.mask, rectangle(photo.size(), {260, 260, 800, 1100})) > .999,
            "the leaf left out print");
    require(found.edges[1].beyond == LeafBeyond::Sheet ||
                found.edges[1].beyond == LeafBeyond::Facing,
            "the leaf's right edge must be known to have another leaf beyond");
    const auto canvas = planCanvas(document, 0);
    const auto output = leafOutline(document, 0, canvas);
    require(output.mask.size() == canvas.size && output.fill.size() == canvas.size &&
                output.outline.size() >= 3,
            "the output leaf must cover the corrected page's canvas");
    require(cv::countNonZero(output.mask & output.fill) < .01 * output.mask.total(),
            "the output leaf must lie on the photograph");
    const double share = cv::countNonZero(output.mask) / double(output.mask.total()),
                 source_share = cv::countNonZero(found.mask) / double(found.mask.total());
    require(std::abs(share - source_share) < .15,
            "the output leaf must keep the source leaf's share of the page");
    RenderOptions turned;
    turned.quarter_turns = 1;
    const auto turned_canvas = planCanvas(document, 0, turned);
    const auto turned_leaf = leafOutline(document, 0, turned_canvas);
    require(turned_leaf.mask.size() == turned_canvas.size &&
                std::abs(cv::countNonZero(turned_leaf.mask) / double(turned_leaf.mask.total()) -
                         share) < .01,
            "a turned canvas must hold the same leaf");
}

void scannerBorders(const fs::path &folder) {
    cv::Mat photo(1500, 1100, CV_8UC3, cv::Scalar(196, 210, 220));
    const cv::Rect print(30, 120, 1000, 1200);
    photo.colRange(0, 18).setTo(cv::Scalar(20, 22, 24));
    photo.rowRange(1480, 1500).setTo(cv::Scalar(20, 22, 24));
    photo.setTo(cv::Scalar(40, 42, 46), text(photo.size(), print, 14));
    const auto image = grained(photo, 5);
    const auto document = openDocument(written(folder, "scanner-borders.png", image));
    const auto found = leafOutline(document, 0);
    require(inside(found.mask, rectangle(photo.size(), {0, 0, 18, 1500})) < .1 &&
                inside(found.mask, rectangle(photo.size(), {0, 1480, 1100, 20})) < .1,
            "the leaf took in the scanner's border bars");
    require(inside(found.mask, rectangle(photo.size(), {30, 120, 900, 1150})) > .999,
            "the leaf left out print beside a scanner border");
    require(found.edges[0].beyond == LeafBeyond::Background,
            "a scanner border must be known as background");
    const auto plain = leafOutline(image);
    require(cv::norm(plain.mask, found.mask, cv::NORM_L1) / 255. < .02 * found.mask.total(),
            "a plain image must give the leaf its document gives");
}

void labelOnSheet(const fs::path &folder) {
    cv::Mat photo(1600, 1300, CV_8UC3, cv::Scalar(46, 40, 36));
    const cv::Rect sheet(100, 80, 1100, 1440), label(400, 1050, 460, 170);
    photo(sheet).setTo(cv::Scalar(196, 214, 228));
    photo(label).setTo(cv::Scalar(246, 246, 244));
    photo.setTo(cv::Scalar(40, 42, 46), text(photo.size(), {415, 1065, 420, 140}, 3));
    const auto document = openDocument(written(folder, "label-on-sheet.png", grained(photo, 9)));
    const auto found = leafOutline(document, 0);
    require(inside(found.mask, rectangle(photo.size(), sheet)) > .9,
            "a label stuck on the sheet was taken for the leaf");
}

void croppedPage(const fs::path &folder) {
    cv::Mat photo(1500, 1100, CV_8UC3, cv::Scalar(176, 194, 210));
    photo.setTo(cv::Scalar(40, 42, 46), text(photo.size(), {20, 30, 1060, 1440}, 16));
    AnalysisOptions options;
    options.correction = Correction::None;
    const auto document =
        openDocument(written(folder, "cropped-page.png", grained(photo, 13)), options);
    const auto layers = separateLayers(document, 0);
    const auto &fractions = layers.diagnostics.at("fractions");
    require(fractions.at("foreground").get<double>() < .02,
            "an already cropped page was taken for a foreign object: " + fractions.dump());
    require(cv::countNonZero(leafOutline(document, 0).mask) > .95 * photo.total(),
            "an already cropped page must be leaf throughout");
}

std::optional<fs::path> manifestPhotograph(const char *key, std::size_t file) {
    std::ifstream manifest_file(fs::u8path(DEWARPER_REAL_IMAGES));
    if (!manifest_file)
        return std::nullopt;
    const auto manifest = nlohmann::json::parse(manifest_file);
    const auto entry = manifest.find(key);
    if (entry == manifest.end() || file >= entry->at("files").size())
        return std::nullopt;
    const auto photograph = fs::u8path(entry->at("root").get<std::string>()) /
                            fs::u8path(entry->at("files").at(file).get<std::string>());
    return fs::exists(photograph) ? std::optional<fs::path>(photograph) : std::nullopt;
}

void realLeaves() {
    if (const auto photograph = manifestPhotograph("leaf-outlines", 0)) {
        const auto document = openDocument(*photograph);
        const auto found = leafOutline(document, 0);
        const cv::Rect middle = cv::boundingRect(found.mask.row(found.mask.rows / 2));
        require(middle.br().x < .93 * found.mask.cols,
                "the leaves stacked beside " + photograph->u8string() + " were taken for its leaf");
    }
    if (const auto photograph = manifestPhotograph("leaf-outlines", 1)) {
        const auto document = openDocument(*photograph);
        const auto found = leafOutline(document, 0);
        require(cv::countNonZero(found.mask) > .5 * found.mask.total(),
                "the label on " + photograph->u8string() + " was taken for its leaf");
    }
    if (const auto photograph = manifestPhotograph("leaf-outlines", 2)) {
        AnalysisOptions options;
        options.correction = Correction::None;
        const auto document = openDocument(*photograph, options);
        const auto layers = separateLayers(document, 0);
        require(layers.diagnostics.at("fractions").at("foreground").get<double>() < .05,
                "the cropped page " + photograph->u8string() + " was taken for a foreign object");
    }
    if (const auto photograph = manifestPhotograph("leaf-outlines", 3)) {
        const auto document = openDocument(*photograph);
        const auto found = leafOutline(document, 0);
        const cv::Rect middle = cv::boundingRect(found.mask.row(found.mask.rows / 2));
        require(middle.x < .03 * found.mask.cols && middle.br().x > .95 * found.mask.cols,
                "the part pasted on " + photograph->u8string() + " was taken for its leaf");
    }
}
void ruledCover() {
    if (const auto photograph = manifestPhotograph("ruled-cover", 0)) {
        const auto found = leafOutline(openDocument(*photograph), 0);
        require(cv::countNonZero(found.mask) > .5 * found.mask.total(),
                "the leaf of " + photograph->u8string() + " was cut to the band of its imprint");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-leaf-check";
        fs::create_directories(folder);
        stackedLeaves(folder);
        scannerBorders(folder);
        labelOnSheet(folder);
        croppedPage(folder);
        realLeaves();
        ruledCover();
        std::cout << "leaf outline checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
