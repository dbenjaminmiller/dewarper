#include "../src/crop_arbiter.hpp"
#include "../src/crop_models.hpp"
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>

using namespace dewarper::detail;

namespace {
int failures = 0;
void check(bool condition, const std::string &what) {
    if (!condition) {
        ++failures;
        std::cerr << "FAILED: " << what << '\n';
    }
}

EvidenceView testView(const cv::Rect &page) {
    EvidenceView view;
    view.grid.origin = {0., 0.};
    view.grid.ppu = 100.;
    view.grid.size = {400, 500};
    view.bgr = cv::Mat(view.grid.size, CV_8UC3, cv::Scalar(60, 60, 60));
    view.bgr(page).setTo(cv::Scalar(220, 220, 220));
    view.photo = cv::Mat(view.grid.size, CV_8U, cv::Scalar(255));
    view.engines_box = page;
    cv::Mat gray;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, view.closed, cv::MORPH_CLOSE, cv::Mat::ones(5, 5, CV_8U));
    view.marks = cv::Mat::zeros(view.grid.size, CV_8U);
    return view;
}
std::vector<cv::Point2d> rectangle(double x0, double y0, double x1, double y1) {
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}
EvidenceView whitePage(cv::Size size) {
    EvidenceView view;
    view.grid.origin = {0., 0.};
    view.grid.ppu = 100.;
    view.grid.size = size;
    view.bgr = cv::Mat(size, CV_8UC3, cv::Scalar(255, 255, 255));
    view.photo = cv::Mat(size, CV_8U, cv::Scalar(255));
    view.engines_box = {0, 0, size.width, size.height};
    return view;
}
void printInk(EvidenceView &view, const cv::Mat &ink) {
    view.bgr.setTo(cv::Scalar(0, 0, 0), ink);
    cv::Mat gray;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, view.closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {7, 7}));
    cv::Mat contrast;
    cv::subtract(view.closed, gray, contrast);
    view.marks = (contrast > 32) & view.photo;
}

void profiles() {
    cv::Mat mask = cv::Mat::zeros(10, 20, CV_8U);
    mask(cv::Rect(3, 2, 10, 5)).setTo(255);
    const auto left = sideProfile(mask, CropSide::Left), right = sideProfile(mask, CropSide::Right),
               top = sideProfile(mask, CropSide::Top), bottom = sideProfile(mask, CropSide::Bottom);
    check(left.size() == 10 && left[4] == 3.f && std::isnan(left[0]), "left profile");
    check(right[4] == 13.f, "right profile: just past the last pixel");
    check(top.size() == 20 && top[5] == 2.f && std::isnan(top[0]), "top profile");
    check(bottom[5] == 7.f, "bottom profile: just past the last pixel");
}

void coverBorders() {
    auto view = testView({40, 40, 320, 420});
    CheckInputs inputs;
    inputs.page = rectangle(.96, .44, 3.04, 4.);
    inputs.clipped_cover = true;
    const cv::Rect2d box(.96, .44, 2.08, 3.56);
    const auto outline = rectangle(.4, .4, 3.6, 4.6);
    auto doc = outlineEvidence("docaligner", outline, view.grid, .9, "");
    const auto sam = outlineEvidence("sam2", outline, view.grid, .9, "");
    doc.report["least_peak"] = .84;
    const auto count = [&] { return checkCrop(view, box, inputs, {doc, sam}).corrections.size(); };
    check(!count(), "two models enlarged an empty margin");
    for (int x : {48, 80, 310, 342})
        cv::rectangle(view.bgr, {x, 160, 11, 220}, cv::Scalar(90, 48, 30), cv::FILLED);
    check(count() >= 3, "matching bands on a printed cover were clipped");
    doc.report["least_peak"] = .58;
    check(!count(), "an uncertain model recovered a printed cover");
    doc.report["least_peak"] = .84;
    view.bgr.colRange(308, 360).setTo(cv::Scalar::all(220));
    check(!count(), "an unmatched border widened a cover");
}

void noModelsNoCorrections() {
    const auto view = testView({50, 50, 300, 400});
    CheckInputs inputs;
    inputs.page = rectangle(.5, .5, 3.5, 4.5);
    const auto checks = checkCrop(view, cv::Rect2d(.5, .5, 3., 4.), inputs, {});
    check(checks.corrections.empty(), "no models, no corrections: the engines' crop as it is");
}

class RecordingSource : public EvidenceSource {
  public:
    RecordingSource(std::string name, std::vector<std::string> reads, std::atomic<int> &clock)
        : name_(std::move(name)), reads_(std::move(reads)), clock_(clock) {}
    std::string name() const override { return name_; }
    std::vector<std::string> reads() const override { return reads_; }
    Evidence gather(const EvidenceRequest &request) const override {
        Evidence evidence;
        evidence.source = name_;
        evidence.available = true;
        std::vector<std::string> given;
        for (const auto &earlier : request.earlier)
            given.push_back(earlier.source);
        evidence.report["given"] = given;
        evidence.report["started"] = ++clock_;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        evidence.report["ended"] = ++clock_;
        return evidence;
    }

  private:
    std::string name_;
    std::vector<std::string> reads_;
    std::atomic<int> &clock_;
};

void gatheringOrder() {
    const auto view = testView({50, 50, 300, 400});
    std::atomic<int> clock{0};
    std::vector<std::unique_ptr<EvidenceSource>> sources;
    sources.push_back(
        std::make_unique<RecordingSource>("docaligner", std::vector<std::string>{}, clock));
    sources.push_back(
        std::make_unique<RecordingSource>("sam2", std::vector<std::string>{"docaligner"}, clock));
    sources.push_back(std::make_unique<RecordingSource>(
        "ppocrv5", std::vector<std::string>{"docaligner"}, clock));
    const auto gathered = gatherEvidence(sources, view);
    const auto given = [](const Evidence &evidence) {
        return evidence.report.at("given").get<std::vector<std::string>>();
    };
    const auto at = [](const Evidence &evidence, const char *when) {
        return evidence.report.at(when).get<int>();
    };
    check(gathered.size() == 3 && gathered[0].source == "docaligner" &&
              gathered[1].source == "sam2" && gathered[2].source == "ppocrv5",
          "the evidence in the sources' order");
    if (gathered.size() == 3) {
        check(given(gathered[0]).empty() &&
                  given(gathered[1]) == std::vector<std::string>{"docaligner"} &&
                  given(gathered[2]) == std::vector<std::string>{"docaligner"},
              "each source given the evidence it reads, and only that");
        check(at(gathered[1], "started") > at(gathered[0], "ended") &&
                  at(gathered[2], "started") > at(gathered[0], "ended"),
              "a source gathered after the sources it reads");
    }
    std::vector<std::unique_ptr<EvidenceSource>> text;
    text.push_back(std::make_unique<RecordingSource>(
        "ppocrv5", std::vector<std::string>{"docaligner"}, clock));
    const auto later = gatherEvidence(text, view, {}, gathered);
    check(later.size() == 1 && given(later[0]) == std::vector<std::string>{"docaligner"},
          "a source gathered later given the earlier evidence it reads");
    dewarper::PipelineCallbacks cancelled;
    cancelled.cancelled = [] { return true; };
    bool stopped = false;
    try {
        (void)gatherEvidence(sources, view, cancelled);
    } catch (const dewarper::OperationCancelled &) {
        stopped = true;
    }
    check(stopped, "a cancelled gathering stops");
}

void heatmapCorners() {
    std::vector<cv::Mat> maps;
    const cv::Point2d centres[4] = {{20, 30}, {100, 28}, {104, 96}, {18, 100}};
    for (const auto &centre : centres) {
        cv::Mat map(128, 128, CV_32F);
        for (int y = 0; y < 128; ++y)
            for (int x = 0; x < 128; ++x)
                map.at<float>(y, x) = float(.9 * std::exp(-((x - centre.x) * (x - centre.x) +
                                                            (y - centre.y) * (y - centre.y)) /
                                                          18.));
        maps.push_back(map);
    }
    const auto corners = models::cornersFromHeatmaps(maps, {512, 256});
    check(corners.complete(), "four corners found");
    for (int k = 0; k < 4; ++k) {
        const cv::Point2d expected((centres[k].x + .5) * 4 - .5, (centres[k].y + .5) * 2 - .5);
        check(cv::norm(*corners.corners[k] - expected) < 1.5,
              "corner " + std::to_string(k) + " at its blob's centre");
        check(std::abs(corners.peaks[k] - .9) < .02, "the corner's peak");
    }
    maps[2].setTo(0.f);
    check(!models::cornersFromHeatmaps(maps, {512, 256}).complete(),
          "a heatmap without a blob leaves its corner missing");
}

void textBoxes() {
    cv::Mat map = cv::Mat::zeros(64, 160, CV_32F);
    map(cv::Rect(40, 20, 60, 10)).setTo(.9f);
    map(cv::Rect(5, 50, 2, 2)).setTo(.9f);
    const auto lines = models::textLinesFromProbability(map, {320, 128});
    check(lines.size() == 1, "one line of text, the speck none");
    if (lines.size() == 1) {
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (const auto &point : lines[0].polygon) {
            x0 = std::min(x0, point.x);
            y0 = std::min(y0, point.y);
            x1 = std::max(x1, point.x);
            y1 = std::max(y1, point.y);
        }
        const double grow = 59. * 9. * 1.5 / 136.;
        check(std::abs((x1 - x0) - 2 * (59 + 2 * grow)) < 1. &&
                  std::abs((y1 - y0) - 2 * (9 + 2 * grow)) < 1.,
              "the line's box unclipped and scaled to the image");
        check(std::abs(lines[0].score - .9f) < .01f, "the line's score");
    }
}

void scanPageMargins() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    std::vector<std::vector<cv::Point2f>> text_lines;
    const auto lineAround = [&](const cv::Rect &rect) {
        const float grow = 8.f;
        text_lines.push_back({{float(rect.x) - grow, float(rect.y) - grow},
                              {float(rect.br().x) + grow, float(rect.y) - grow},
                              {float(rect.br().x) + grow, float(rect.br().y) + grow},
                              {float(rect.x) - grow, float(rect.br().y) + grow}});
    };
    int labels_left = 0;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(150, top + 8 * line, 410, 2)).setTo(255);
        ink(cv::Rect(150, top, 2, 34)).setTo(255);
        ink(cv::Rect(558, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {190 + 45 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(1.5, top / 100., 4.1, .34));
        int baseline = 0;
        const cv::Size size = cv::getTextSize("Vln", cv::FONT_HERSHEY_SIMPLEX, .5, 1, &baseline);
        labels_left = 146 - size.width;
        cv::putText(ink, "Vln", {labels_left, top + 23}, cv::FONT_HERSHEY_SIMPLEX, .5,
                    cv::Scalar(255), 1);
        lineAround({labels_left, top + 23 - size.height, size.width, size.height + baseline});
    }
    for (const int y : {160, 400, 640}) {
        cv::circle(ink, {25, y}, 18, cv::Scalar(255), 3);
        ink(cv::Rect(20, y - 6, 3, 3)).setTo(255);
        ink(cv::Rect(28, y + 4, 3, 3)).setTo(255);
        lineAround({5, y - 20, 41, 41});
    }
    int baseline = 0;
    const cv::Size footer =
        cv::getTextSize("The Sorcerer", cv::FONT_HERSHEY_SIMPLEX, .6, 1, &baseline);
    const int footer_bottom = 798, footer_left = 300 - footer.width / 2;
    cv::putText(ink, "The Sorcerer", {footer_left, footer_bottom}, cv::FONT_HERSHEY_SIMPLEX, .6,
                cv::Scalar(255), 1);
    lineAround({footer_left, footer_bottom - footer.height, footer.width, footer.height});
    ink = ink > 127;
    printInk(view, ink);
    Evidence docaligner;
    docaligner.source = "docaligner";
    docaligner.available = true;
    docaligner.report["least_peak"] = .9;
    Evidence sam;
    sam.source = "sam2";
    sam.available = true;
    sam.report["parts"] = 1;
    RegionEvidence page;
    page.kind = "page";
    page.mask = cv::Mat::zeros(view.grid.size, CV_8U);
    page.mask(cv::Rect(146, 60, 434, 680)).setTo(255);
    sam.regions.push_back(page);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    RegionEvidence found;
    found.kind = "text";
    found.shapes = text_lines;
    text.regions.push_back(found);
    inputs.page = rectangle(.04, .04, 5.96, 7.96);
    inputs.paper = inputs.page;
    inputs.scan_page = true;
    const auto checks = checkContent(view, EvidenceView{}, cv::Rect2d(0., .5, 5.85, 7.5), inputs,
                                     {docaligner, sam, text});
    double left = 0., bottom = 8.;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Left)
            left = correction.to;
        else if (correction.side == CropSide::Bottom)
            bottom = correction.to;
    check(checks.report.value("region", "") == "the engines' page and SAM 2's",
          "a scan's page: the content's region is the two pages together");
    check(left > .45, "the punch holes cut off: left side at " + std::to_string(left));
    check(left <= labels_left / 100.,
          "the systems' labels kept: left side at " + std::to_string(left));
    check(bottom >= footer_bottom / 100.,
          "the footer's letters whole at the scan's edge: bottom side at " +
              std::to_string(bottom));
}

void scanPageNumberAtEdge() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(60, top + 8 * line, 480, 2)).setTo(255);
        ink(cv::Rect(60, top, 2, 34)).setTo(255);
        ink(cv::Rect(538, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {100 + 55 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.6, top / 100., 4.8, .34));
    }
    int baseline = 0;
    const cv::Size number = cv::getTextSize("14-34", cv::FONT_HERSHEY_SIMPLEX, .6, 1, &baseline);
    cv::putText(ink, "14-34", {1, 40}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(255), 1);
    ink = ink > 127;
    cv::Rect first_digit;
    {
        cv::Mat labels, stats, centres;
        const int count = cv::connectedComponentsWithStats(ink(cv::Rect(0, 0, 60, 60)), labels,
                                                           stats, centres, 8);
        for (int i = 1; i < count; ++i)
            if (!first_digit.area() || stats.at<int>(i, cv::CC_STAT_LEFT) < first_digit.x)
                first_digit = {
                    stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                    stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT)};
    }
    printInk(view, ink);
    Evidence docaligner;
    docaligner.source = "docaligner";
    docaligner.available = true;
    docaligner.report["least_peak"] = .9;
    Evidence sam;
    sam.source = "sam2";
    sam.available = true;
    sam.report["parts"] = 1;
    RegionEvidence page;
    page.kind = "page";
    page.mask = cv::Mat::zeros(view.grid.size, CV_8U);
    page.mask(cv::Rect(50, 80, 500, 660)).setTo(255);
    sam.regions.push_back(page);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    RegionEvidence found;
    found.kind = "text";
    const float grow = 14.f;
    found.shapes.push_back({{0.f, 40.f - number.height - grow},
                            {1.f + number.width + grow, 40.f - number.height - grow},
                            {1.f + number.width + grow, 40.f + baseline + grow},
                            {0.f, 40.f + baseline + grow}});
    text.regions.push_back(found);
    inputs.page = rectangle(.04, .04, 5.96, 7.96);
    inputs.paper = inputs.page;
    inputs.scan_page = true;
    const auto checks = checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 6., 7.5), inputs,
                                     {docaligner, sam, text});
    double left = 0.;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Left)
            left = correction.to;
    check(left <= first_digit.x / 100.,
          "the page number's first digit whole at the scan's edge: left side at " +
              std::to_string(left));
}
void labelsBeforeSystems() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    const int labels_left = 8;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(40, top + 8 * line, 540, 2)).setTo(255);
        ink(cv::Rect(578, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {90 + 60 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.42, top / 100., 5.38, .34));
        cv::ellipse(ink, {labels_left + 8, top + 17}, {8, 10}, 0., 0., 360., cv::Scalar(255), 3);
        ink(cv::Rect(labels_left + 20, top + 24, 3, 3)).setTo(255);
    }
    ink(cv::Rect(40, 100, 2, 554)).setTo(255);
    ink = ink > 127;
    printInk(view, ink);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    inputs.page = rectangle(0., 0., 5.99, 7.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {text});
    double left = 0.;
    bool trimmed = false;
    for (const auto &correction : checks.corrections) {
        trimmed = trimmed || correction.to != correction.from;
        if (correction.side == CropSide::Left)
            left = correction.to;
    }
    check(trimmed, "the empty margins around the systems trimmed");
    check(left <= labels_left / 100.,
          "labels no line of text, before the systems at the page's edge: left side at " +
              std::to_string(left));
}
void oblongPageNumber() {
    auto view = whitePage({800, 500});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 3; ++system) {
        const int top = 150 + 110 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(60, top + 8 * line, 680, 2)).setTo(255);
        ink(cv::Rect(60, top, 2, 34)).setTo(255);
        ink(cv::Rect(738, top, 2, 34)).setTo(255);
        for (int note = 0; note < 10; ++note)
            cv::circle(ink, {110 + 60 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.6, top / 100., 6.8, .34));
    }
    const int number_top = 104;
    cv::putText(ink, "8", {62, number_top + 14}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(255), 2);
    ink = ink > 127;
    printInk(view, ink);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    inputs.page = rectangle(0., 0., 7.99, 4.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(.55, 1.45, 6.9, 2.65), inputs, {text});
    double top = 1.45;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Top)
            top = correction.to;
    check(top <= (number_top + 2) / 100.,
          "an oblong page's number, over 6% of its height above the engines' box: top side at " +
              std::to_string(top));
}
void separatorAtEdge() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(80, top + 8 * line, 500, 2)).setTo(255);
        ink(cv::Rect(578, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {130 + 55 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.82, top / 100., 4.98, .34));
    }
    ink(cv::Rect(80, 100, 2, 554)).setTo(255);
    cv::line(ink, {3, 205}, {27, 160}, cv::Scalar(255), 5);
    cv::line(ink, {23, 205}, {55, 160}, cv::Scalar(255), 5);
    ink = ink > 127;
    printInk(view, ink);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    RegionEvidence found;
    found.kind = "text";
    found.shapes.push_back({{14.f, 156.f}, {62.f, 156.f}, {62.f, 209.f}, {14.f, 209.f}});
    text.regions.push_back(found);
    inputs.page = rectangle(0., 0., 5.99, 7.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {text});
    double left = 0.;
    bool trimmed = false;
    for (const auto &correction : checks.corrections) {
        trimmed = trimmed || correction.to != correction.from;
        if (correction.side == CropSide::Left)
            left = correction.to;
    }
    check(trimmed, "the empty margins around the systems trimmed");
    check(left <= .01, "a separator's stroke at the page's edge cut through: left side at " +
                           std::to_string(left));
}
void punchHoleAtEdge() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(80, top + 8 * line, 500, 2)).setTo(255);
        ink(cv::Rect(578, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {130 + 55 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.82, top / 100., 4.98, .34));
    }
    ink(cv::Rect(80, 100, 2, 554)).setTo(255);
    cv::circle(ink, {24, 180}, 10, cv::Scalar(255), cv::FILLED);
    for (int lobe = 0; lobe < 8; ++lobe)
        cv::circle(ink,
                   {24 + cvRound(13 * std::cos(lobe * CV_PI / 4)),
                    180 + cvRound(13 * std::sin(lobe * CV_PI / 4))},
                   4, cv::Scalar(255), cv::FILLED);
    ink = ink > 127;
    printInk(view, ink);
    inputs.page = rectangle(0., 0., 5.99, 7.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {});
    double left = 0.;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Left)
            left = correction.to;
    check(left >= .5,
          "a ragged blot at the sheet's edge held the trim: left side at " + std::to_string(left));
}
} // namespace

int main() {
    profiles();
    coverBorders();
    noModelsNoCorrections();
    gatheringOrder();
    heatmapCorners();
    textBoxes();
    scanPageMargins();
    scanPageNumberAtEdge();
    labelsBeforeSystems();
    separatorAtEdge();
    punchHoleAtEdge();
    oblongPageNumber();
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "crop evidence checks passed\n";
    return 0;
}
