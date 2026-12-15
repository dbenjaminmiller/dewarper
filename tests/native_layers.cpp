#include "dewarper/layer_separation.hpp"
#include "dewarper/pipeline.hpp"
#include "../src/layer_crop.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
void handwritingFallback(const fs::path &folder) {
    LayerMeasurements layers;
    layers.labels = cv::Mat(240, 200, CV_8U, cv::Scalar(static_cast<int>(Layer::Page)));
    layers.printed = cv::Mat::zeros(layers.labels.size(), CV_8U);
    layers.handwriting = layers.printed.clone();
    cv::rectangle(layers.printed, {60, 50}, {62, 52}, 255, cv::FILLED);
    cv::putText(layers.handwriting, "Notes", {35, 130}, cv::FONT_HERSHEY_SCRIPT_SIMPLEX, 1.2, 255,
                3);
    const auto without_hint = detail::layerContentMask(layers, false, false);
    require(cv::norm(without_hint, layers.printed, cv::NORM_INF) == 0,
            "ordinary print preference changed without a blank assessment");
    const auto fallback = detail::layerContentMask(layers, false, true);
    require(cv::norm(fallback, layers.handwriting, cv::NORM_INF) == 0,
            "discarded print speck suppressed the handwriting fallback");
    cv::imwrite((folder / "handwriting-fallback-print.png").string(), layers.printed);
    cv::imwrite((folder / "handwriting-fallback-result.png").string(), fallback);
    cv::rectangle(layers.printed, {40, 40}, {110, 60}, 255, cv::FILLED);
    const auto with_print = detail::layerContentMask(layers, false, true);
    require(cv::countNonZero(with_print & layers.handwriting) == 0,
            "usable print did not exclude optional handwriting");
    const auto included = detail::layerContentMask(layers, true, true);
    require(cv::norm(included, with_print | layers.handwriting, cv::NORM_INF) == 0,
            "explicit handwriting inclusion changed");
    bool canceled = false;
    try {
        PipelineCallbacks callbacks;
        callbacks.cancelled = [] { return true; };
        (void)detail::layerContentMask(layers, false, true, callbacks);
    } catch (const OperationCancelled &) {
        canceled = true;
    }
    require(canceled, "layer content-mask cleanup ignored cancellation");
}
void brownFrame(const fs::path &folder) {
    cv::Mat photo(1600, 1300, CV_8UC3, cv::Scalar(60, 60, 60));
    photo(cv::Rect(100, 80, 1100, 1440)).setTo(cv::Scalar(195, 215, 228));
    for (int row = 0; row < 12; ++row)
        cv::putText(photo, "Sonate pour violon et piano", {260, 320 + row * 80},
                    cv::FONT_HERSHEY_COMPLEX, 1.25, cv::Scalar(38, 40, 46), 3, cv::LINE_AA);
    cv::GaussianBlur(photo, photo, {0, 0}, 1.4);
    cv::Mat frame = cv::Mat::zeros(photo.size(), CV_8U);
    cv::rectangle(frame, {200, 200}, {1100, 1400}, 255);
    photo.setTo(cv::Scalar(85, 115, 145), frame);
    cv::Mat grain(photo.size(), CV_8UC3);
    cv::RNG(7).fill(grain, cv::RNG::UNIFORM, 0, 6);
    photo += grain;
    const auto path = folder / "brown-frame.png";
    cv::imwrite(path.string(), photo);
    const auto layers = separateLayers(openDocument(path), 0);
    const double kept = double(cv::countNonZero(layers.printed & frame)) / cv::countNonZero(frame);
    require(kept > .9, "a printed brown frame was taken for discoloured paper: " +
                           std::to_string(kept) + " kept");
}
void compactContentMeasurement(const Document &document, const LayerMeasurements &layers) {
    const auto &fit = document.pages.front();
    const auto prepared = detail::preparedPage(*document.render_cache, document, 0);
    prepared->layers = std::make_shared<const LayerMeasurements>(layers);
    for (const bool handwriting : {false, true}) {
        auto mask = layers.printed.clone();
        if (handwriting || !cv::countNonZero(mask))
            mask |= layers.handwriting;
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        PrintedContent original;
        for (const auto &contour : contours)
            for (const auto &point : contour)
                original.boundary.emplace_back(cv::Point2d(point) / document.analysis_scale);
        const auto expected =
            detail::measureContentCrop(original, *prepared->projection, document.analysis_scale);
        for (const double scale : {.5, 1., 1.5}) {
            RenderOptions options;
            options.crop = "content";
            options.layer_crops = true;
            options.content_handwriting = handwriting;
            options.scale = scale;
            options.extra_crop_margin = 7;
            const auto canvas = planCanvas(document, 0, options);
            const auto &compact = prepared->layer_content[handwriting ? 1 : 0];
            require(compact && compact->content.boundary.empty() && compact->geometry &&
                        compact->geometry->low == expected.low &&
                        compact->geometry->high == expected.high,
                    "compact layer-content extrema differ from the original contour projection");
            const auto first = compact;
            const auto repeated = planCanvas(document, 0, options);
            require(first == compact && canvas.origin == repeated.origin &&
                        canvas.size == repeated.size && canvas.crop == repeated.crop,
                    "a repeated layer crop lost its compact measurement or changed its canvas");
        }
    }
}
template <typename Test> double share(const cv::Mat &mask, const cv::Mat &labels, Test test) {
    int total = 0, passing = 0;
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            if (mask.at<std::uint8_t>(y, x)) {
                ++total;
                passing += test(y, x, static_cast<Layer>(labels.at<std::uint8_t>(y, x))) ? 1 : 0;
            }
    return total ? double(passing) / total : 0.;
}

cv::Mat printedSheet(cv::Mat &print) {
    cv::Mat photo(1600, 1300, CV_8UC3, cv::Scalar(176, 196, 214));
    print = cv::Mat::zeros(photo.size(), CV_8U);
    for (int row = 0; row < 14; ++row)
        cv::putText(print,
                    row % 2 ? "quand le jour se leve sur la mer" : "Sonate pour violon et piano",
                    {120, 260 + row * 80}, cv::FONT_HERSHEY_COMPLEX, 1.25, 255, 3, cv::LINE_AA);
    cv::threshold(print, print, 127, 255, cv::THRESH_BINARY);
    photo.setTo(cv::Scalar(38, 40, 46), print);
    return photo;
}

void blend(cv::Mat &photo, const cv::Mat &mask, const cv::Vec3d &ink, double sigma,
           double strength) {
    cv::Mat soft;
    cv::GaussianBlur(mask, soft, {0, 0}, sigma);
    for (int y = 0; y < photo.rows; ++y)
        for (int x = 0; x < photo.cols; ++x)
            if (const double a = soft.at<std::uint8_t>(y, x) / 255. * strength) {
                auto &pixel = photo.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] = cv::saturate_cast<std::uint8_t>(pixel[c] * (1 - a) + ink[c] * a);
            }
}

void finish(cv::Mat &photo) {
    cv::GaussianBlur(photo, photo, {0, 0}, .8);
    cv::Mat grain(photo.size(), CV_16SC3), noisy;
    cv::RNG(5).fill(grain, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2));
    photo.convertTo(noisy, CV_16SC3);
    noisy += grain;
    noisy.convertTo(photo, CV_8UC3);
}

void colouredPrint(const fs::path &folder) {
    cv::Mat print;
    cv::Mat photo = printedSheet(print);
    cv::Mat red = cv::Mat::zeros(photo.size(), CV_8U);
    cv::putText(red, "ALLEGRO MODERATO", {200, 150}, cv::FONT_HERSHEY_COMPLEX, 2.2, 255, 5,
                cv::LINE_AA);
    for (int row = 0; row < 14; row += 3)
        cv::putText(red, "dolce", {900, 300 + row * 80}, cv::FONT_HERSHEY_COMPLEX, 1.25, 255, 3,
                    cv::LINE_AA);
    cv::threshold(red, red, 127, 255, cv::THRESH_BINARY);
    red &= ~print;
    photo.setTo(cv::Scalar(40, 45, 175), red);
    cv::Mat crayon = cv::Mat::zeros(photo.size(), CV_8U);
    std::vector<cv::Point> curve;
    for (int t = 0; t <= 60; ++t)
        curve.emplace_back(150 + t * 4, 1450 + static_cast<int>(40 * std::sin(t / 5.)));
    cv::polylines(crayon, curve, false, 255, 12);
    blend(photo, crayon, {180, 110, 60}, 2., .7);
    finish(photo);
    const auto path = folder / "coloured-print.png";
    cv::imwrite(path.string(), photo);
    const auto layers = separateLayers(openDocument(path), 0);
    cv::Mat red_core;
    cv::erode(red, red_core, cv::Mat::ones(3, 3, CV_8U));
    const double red_lost = share(red_core, layers.labels, [&](int y, int x, Layer) {
        return !layers.printed.at<std::uint8_t>(y, x) &&
               (layers.handwriting.at<std::uint8_t>(y, x) || layers.stamps.at<std::uint8_t>(y, x));
    });
    require(red_lost < .001, "coloured print taken for a mark: " + std::to_string(red_lost));
    cv::Mat crayon_core;
    cv::erode(crayon, crayon_core, cv::Mat::ones(5, 5, CV_8U));
    const double crayon_found = share(crayon_core, layers.labels, [](int, int, Layer layer) {
        return layer == Layer::Handwriting;
    });
    require(crayon_found > .6,
            "blue crayon beside coloured print found: " + std::to_string(crayon_found));
}

void libraryStamp(const fs::path &folder) {
    cv::Mat print;
    cv::Mat photo = printedSheet(print);
    cv::Mat stamp = cv::Mat::zeros(photo.size(), CV_8U);
    const cv::Point centre(900, 1380);
    cv::ellipse(stamp, centre, {230, 120}, 0, 0, 360, 255, 4, cv::LINE_AA);
    cv::ellipse(stamp, centre, {214, 106}, 0, 0, 360, 255, 2, cv::LINE_AA);
    cv::putText(stamp, "BIBLIOTHEK DER", {730, 1350}, cv::FONT_HERSHEY_SIMPLEX, .85, 255, 2,
                cv::LINE_AA);
    cv::putText(stamp, "STAATSOPER WIEN", {725, 1395}, cv::FONT_HERSHEY_SIMPLEX, .85, 255, 2,
                cv::LINE_AA);
    cv::putText(stamp, "INV. NR. 1927", {760, 1440}, cv::FONT_HERSHEY_SIMPLEX, .85, 255, 2,
                cv::LINE_AA);
    stamp &= ~print;
    blend(photo, stamp, {150, 50, 120}, 1., .85);
    finish(photo);
    const auto path = folder / "library-stamp.png";
    cv::imwrite(path.string(), photo);
    const auto layers = separateLayers(openDocument(path), 0);
    cv::Mat ink;
    cv::threshold(stamp, ink, 127, 255, cv::THRESH_BINARY);
    cv::erode(ink, ink, cv::Mat::ones(3, 3, CV_8U));
    const double stamped =
        share(ink, layers.labels, [](int, int, Layer layer) { return layer == Layer::Stamp; });
    const double written = share(ink, layers.labels,
                                 [](int, int, Layer layer) { return layer == Layer::Handwriting; });
    require(stamped > .6 && written < .1,
            "library stamp labelled stamp: " + std::to_string(stamped) + ", handwriting " +
                std::to_string(written));
    require(layers.stamp_list.size() == 1 && layers.stamp_list.front().box.contains(centre),
            "library stamp listed once");
    require(layers.stamp_list.front().colour_name == "violet" ||
                layers.stamp_list.front().colour_name == "purple",
            "stamp colour named " + layers.stamp_list.front().colour_name);
    cv::Mat print_core;
    cv::erode(print, print_core, cv::Mat::ones(3, 3, CV_8U));
    const double print_kept = share(print_core, layers.labels, [&](int y, int x, Layer) {
        return layers.printed.at<std::uint8_t>(y, x) != 0;
    });
    require(print_kept > .99, "print beside a stamp kept: " + std::to_string(print_kept));
}
void accentsUnderPencil(const fs::path &folder) {
    cv::Mat print;
    cv::Mat photo = printedSheet(print);
    cv::Mat accents = cv::Mat::zeros(photo.size(), CV_8U);
    for (int x = 260; x < 900; x += 130) {
        cv::line(accents, {x, 1405}, {x + 80, 1420}, 255, 2, cv::LINE_AA);
        cv::line(accents, {x + 80, 1420}, {x, 1435}, 255, 2, cv::LINE_AA);
    }
    cv::threshold(accents, accents, 100, 255, cv::THRESH_BINARY);
    photo.setTo(cv::Scalar(38, 40, 46), accents);
    cv::Mat pencil = cv::Mat::zeros(photo.size(), CV_8U);
    cv::line(pencil, {300, 1330}, {420, 1520}, 255, 10);
    cv::line(pencil, {420, 1520}, {560, 1330}, 255, 10);
    blend(photo, pencil, {95, 98, 102}, 1.5, .5);
    finish(photo);
    const auto path = folder / "accents-under-pencil.png";
    cv::imwrite(path.string(), photo);
    const auto layers = separateLayers(openDocument(path), 0);
    cv::Mat crossed;
    cv::dilate(pencil, crossed, cv::Mat::ones(9, 9, CV_8U));
    const double kept = share(accents & ~crossed, layers.labels, [&](int y, int x, Layer) {
        return layers.printed.at<std::uint8_t>(y, x) != 0;
    });
    require(kept > .99, "printed accents crossed by pencil kept: " + std::to_string(kept));
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-layers-check";
        fs::create_directories(folder);
        handwritingFallback(folder);
        brownFrame(folder);
        colouredPrint(folder);
        libraryStamp(folder);
        accentsUnderPencil(folder);
        cv::Mat photo(1600, 1300, CV_8UC3, cv::Scalar(196, 188, 176));
        const cv::Rect paper(150, 100, 1000, 1400);
        photo(paper).setTo(cv::Scalar(150, 190, 222));
        cv::Mat grain(photo.size(), CV_16SC3);
        cv::RNG random(7);
        random.fill(grain, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2.5));
        cv::Mat noisy;
        photo.convertTo(noisy, CV_16SC3);
        noisy += grain;
        noisy.convertTo(photo, CV_8UC3);
        cv::Mat print = cv::Mat::zeros(photo.size(), CV_8U);
        for (int row = 0; row < 12; ++row)
            cv::putText(
                print, row % 2 ? "quand le jour se leve sur la mer" : "Sonate pour violon et piano",
                {260, 320 + row * 80}, cv::FONT_HERSHEY_COMPLEX, 1.25, 255, 3, cv::LINE_AA);
        cv::line(print, {260, 1300}, {1040, 1300}, 255, 2);
        cv::threshold(print, print, 127, 255, cv::THRESH_BINARY);
        photo.setTo(cv::Scalar(38, 40, 46), print);
        cv::Mat pencil = cv::Mat::zeros(photo.size(), CV_8U);
        std::vector<cv::Point> curve;
        for (int t = 0; t <= 40; ++t)
            curve.emplace_back(200 + t * 2, 700 + static_cast<int>(60 * std::sin(t / 6.)));
        cv::polylines(pencil, curve, false, 255, 6);
        cv::line(pencil, {600, 530}, {700, 650}, 255, 6);
        cv::Mat soft;
        cv::GaussianBlur(pencil, soft, {0, 0}, 1.2);
        for (int y = 0; y < photo.rows; ++y)
            for (int x = 0; x < photo.cols; ++x) {
                const double amount = soft.at<std::uint8_t>(y, x) / 255. * .45;
                auto &pixel = photo.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] =
                        cv::saturate_cast<std::uint8_t>(pixel[c] * (1 - amount) + 95 * amount);
            }
        cv::Mat graphite = cv::Mat::zeros(photo.size(), CV_8U);
        cv::line(graphite, {880, 690}, {990, 900}, 255, 7);
        cv::Mat graphite_soft;
        cv::GaussianBlur(graphite, graphite_soft, {0, 0}, 1.);
        const cv::Vec3d lead(84, 100, 113);
        for (int y = 0; y < photo.rows; ++y)
            for (int x = 0; x < photo.cols; ++x) {
                const double amount = graphite_soft.at<std::uint8_t>(y, x) / 255.;
                auto &pixel = photo.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] =
                        cv::saturate_cast<std::uint8_t>(pixel[c] * (1 - amount) + lead[c] * amount);
            }
        cv::Mat ink = cv::Mat::zeros(photo.size(), CV_8U),
                stain = cv::Mat::zeros(photo.size(), CV_8U);
        cv::line(ink, {820, 270}, {1110, 460}, 255, 5);
        cv::line(stain, {300, 1380}, {1000, 1400}, 255, 3);
        cv::Mat ink_soft, stain_soft;
        cv::GaussianBlur(ink, ink_soft, {0, 0}, .8);
        cv::GaussianBlur(stain, stain_soft, {0, 0}, .8);
        const cv::Vec3d blue_ink(.75, .4, .15), yellowing(.55, .7, .85);
        for (int y = 0; y < photo.rows; ++y)
            for (int x = 0; x < photo.cols; ++x) {
                const double a = ink_soft.at<std::uint8_t>(y, x) / 255. * .9,
                             s = stain_soft.at<std::uint8_t>(y, x) / 255. * .6;
                auto &pixel = photo.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] = cv::saturate_cast<std::uint8_t>(
                        pixel[c] * (1 - a * (1 - blue_ink[c])) * (1 - s * (1 - yellowing[c])));
            }
        const cv::Rect tape(160, 860, 90, 380);
        {
            cv::Mat blots = cv::Mat::zeros(photo.size(), CV_8U);
            cv::RNG scatter(11);
            for (int k = 0; k < 160; ++k)
                cv::circle(blots,
                           {tape.x + scatter.uniform(0, tape.width),
                            tape.y + scatter.uniform(0, tape.height)},
                           scatter.uniform(2, 6), 255, cv::FILLED, cv::LINE_AA);
            for (int k = 0; k < 25; ++k) {
                const cv::Point from(tape.x + scatter.uniform(0, tape.width),
                                     tape.y + scatter.uniform(0, tape.height));
                cv::line(blots, from,
                         from + cv::Point(scatter.uniform(-25, 25), scatter.uniform(-40, 40)), 255,
                         scatter.uniform(2, 5), cv::LINE_AA);
            }
            cv::GaussianBlur(blots, blots, {0, 0}, 1.);
            const cv::Vec3d film(.62, .78, .92);
            for (int y = tape.y; y < tape.br().y; ++y)
                for (int x = tape.x; x < tape.br().x; ++x) {
                    const double blot = blots.at<std::uint8_t>(y, x) / 255. * .35;
                    auto &pixel = photo.at<cv::Vec3b>(y, x);
                    for (int c = 0; c < 3; ++c)
                        pixel[c] = cv::saturate_cast<std::uint8_t>(pixel[c] * film[c] *
                                                                   (1 - blot * (1 - film[c])));
                }
        }
        photo(cv::Rect(1180, 1300, 120, 300)).setTo(cv::Scalar(30, 28, 25));
        const auto path = folder / "layers-page.png";
        cv::imwrite(path.string(), photo);
        const auto document = openDocument(path);
        const auto layers = separateLayers(document, 0);
        require(layers.labels.size() == photo.size(), "the layers must cover the analysis image");
        const auto measured = measureLayers(document, 0);
        require(cv::norm(measured.labels, layers.labels, cv::NORM_INF) == 0 &&
                    cv::norm(measured.printed, layers.printed, cv::NORM_INF) == 0 &&
                    cv::norm(measured.handwriting, layers.handwriting, cv::NORM_INF) == 0 &&
                    measured.outline == layers.outline &&
                    measured.diagnostics == layers.diagnostics,
                "crop measurements differ from the complete layer separation");
        compactContentMeasurement(document, measured);
        PipelineCallbacks cancellation;
        int checkpoints = 0;
        cancellation.cancelled = [&] { return ++checkpoints >= 32; };
        bool cancelled = false;
        try {
            (void)measureLayers(document, 0, {}, cancellation);
        } catch (const OperationCancelled &) {
            cancelled = true;
        }
        require(cancelled, "layer classification did not observe cancellation while working");

        cv::Mat pencil_alone = pencil & ~print;
        cv::erode(pencil_alone, pencil_alone, cv::Mat::ones(3, 3, CV_8U));
        const double pencil_found = share(pencil_alone, layers.labels, [](int, int, Layer layer) {
            return layer == Layer::Handwriting;
        });
        require(pencil_found > .8, "pencil taken for handwriting: " + std::to_string(pencil_found));
        cv::Mat near_print, graphite_alone;
        cv::dilate(print, near_print, cv::Mat::ones(5, 5, CV_8U));
        cv::erode(graphite & ~near_print, graphite_alone, cv::Mat::ones(3, 3, CV_8U));
        const double graphite_found =
            share(graphite_alone, layers.labels,
                  [](int, int, Layer layer) { return layer == Layer::Handwriting; });
        require(graphite_found > .8,
                "heavy pencil taken for handwriting: " + std::to_string(graphite_found));
        cv::Mat ink_alone;
        cv::erode(ink & ~near_print, ink_alone, cv::Mat::ones(3, 3, CV_8U));
        const double ink_found = share(ink_alone, layers.labels, [](int, int, Layer layer) {
            return layer == Layer::Handwriting;
        });
        require(ink_found > .8, "blue ink taken for handwriting: " + std::to_string(ink_found));
        const double stain_taken = share(stain, layers.labels, [](int, int, Layer layer) {
            return layer == Layer::Handwriting;
        });
        require(stain_taken < .1, "stain taken for handwriting: " + std::to_string(stain_taken));
        cv::Mat taped = cv::Mat::zeros(photo.size(), CV_8U);
        taped(tape).setTo(255);
        const double tape_taken = share(taped, layers.labels, [](int, int, Layer layer) {
            return layer == Layer::Handwriting;
        });
        require(tape_taken < .005, "tape taken for handwriting: " + std::to_string(tape_taken));
        cv::Mat print_core;
        cv::erode(print, print_core, cv::Mat::ones(3, 3, CV_8U));
        const double print_kept = share(print_core, layers.labels, [&](int y, int x, Layer) {
            return layers.printed.at<std::uint8_t>(y, x) != 0;
        });
        require(print_kept > .99, "print kept as print: " + std::to_string(print_kept));
        const double print_alone =
            share(print_core & ~pencil & ~graphite & ~ink, layers.labels,
                  [](int, int, Layer layer) { return layer == Layer::Printed; });
        require(print_alone > .99,
                "print without pencil labelled print: " + std::to_string(print_alone));
        cv::Mat blank = cv::Mat::zeros(photo.size(), CV_8U);
        blank(cv::Rect(1050, 150, 60, 1300)).setTo(255);
        const double page_found =
            share(blank, layers.labels, [](int, int, Layer layer) { return layer == Layer::Page; });
        require(page_found > .98, "blank paper labelled page: " + std::to_string(page_found));
        cv::Mat table = cv::Mat::zeros(photo.size(), CV_8U);
        table(cv::Rect(0, 0, 100, 1600)).setTo(255);
        const double table_found = share(
            table, layers.labels, [](int, int, Layer layer) { return layer == Layer::Background; });
        require(table_found > .98, "table labelled background: " + std::to_string(table_found));

        cv::Mat small, small_print;
        const double factor = 700. / photo.rows;
        cv::resize(photo, small, {}, factor, factor, cv::INTER_AREA);
        cv::resize(print, small_print, small.size(), 0, 0, cv::INTER_AREA);
        cv::threshold(small_print, small_print, 127, 255, cv::THRESH_BINARY);
        const auto small_path = folder / "layers-small.png";
        cv::imwrite(small_path.string(), small);
        const auto small_layers = separateLayers(openDocument(small_path), 0);
        const double print_lost = share(small_print, small_layers.labels, [&](int y, int x, Layer) {
            return small_layers.handwriting.at<std::uint8_t>(y, x) &&
                   !small_layers.printed.at<std::uint8_t>(y, x);
        });
        require(print_lost < .05,
                "small picture's print taken for handwriting: " + std::to_string(print_lost));

        const cv::Rect filled(paper.x, 305, paper.width, paper.br().y - 305);
        const auto filled_path = folder / "layers-filled.png";
        cv::imwrite(filled_path.string(), photo(filled));
        const auto filled_layers = separateLayers(openDocument(filled_path), 0);
        cv::Mat head = cv::Mat::zeros(filled.size(), CV_8U);
        print(filled)(cv::Rect(0, 0, filled.width, 30))
            .copyTo(head(cv::Rect(0, 0, filled.width, 30)));
        const double head_kept = share(head, filled_layers.labels, [&](int y, int x, Layer) {
            return filled_layers.printed.at<std::uint8_t>(y, x) != 0;
        });
        require(head_kept > .9, "print at the frame kept as print: " + std::to_string(head_kept));

        const auto map = folder / "layers-page.layers.tif";
        const auto diagnostics = folder / "layers";
        fs::remove_all(diagnostics);
        const auto written = exportLayers(document, map, {}, diagnostics);
        require(written.size() == 1 && fs::exists(map), "the layer map must be written");
        for (const char *name :
             {"printed", "handwriting", "page", "foreground", "background", "without-handwriting"})
            require(fs::exists(diagnostics / fs::u8path(document.source_path.filename().u8string() +
                                                        ".layers-" + name + ".png")),
                    std::string("missing layer image ") + name);
        const auto report_path =
            diagnostics / fs::u8path(document.source_path.filename().u8string() + ".layers.json");
        require(fs::exists(report_path), "missing layer report");
        std::ifstream report_file(report_path);
        const auto sides =
            nlohmann::json::parse(report_file).at("pages").at("page").at("leaf_sides");
        for (const char *side : {"left", "right", "top", "bottom"})
            require(sides.contains(side) && sides[side].contains("beyond") &&
                        sides[side].contains("confidence") && sides[side].at("line").size() > 1,
                    std::string("the layer report must describe the leaf's ") + side + " side");
        const auto size = fs::file_size(path);
        bool refused = false;
        try {
            exportLayers(document, path, {});
        } catch (const std::runtime_error &) {
            refused = true;
        }
        require(refused && fs::file_size(path) == size, "a layer map replaced its photograph");
        std::cout << "layer separation checks passed (pencil " << pencil_found << ", print "
                  << print_kept << ")\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "layer separation check failed: " << error.what() << '\n';
        return 1;
    }
}
