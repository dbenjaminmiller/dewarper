#pragma once
#include "dewarper/document_detection.hpp"
#include "dewarper/orientation.hpp"
#include "fit_checkpoints.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::detail {
using Points = std::vector<cv::Point2d>;
using Edges = std::map<std::string, Points>;
using Json = nlohmann::json;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
std::optional<PageModel> refinePrintedBorder(const PageModel &base, const Edges &edges,
                                             const std::vector<Points> &observations,
                                             const std::vector<int> &axes, cv::Size size);
int roundedPixel(double x);
double coordinate(const cv::Point2d &p, int axis);
bool isVerticalSide(const std::string &side);
double quantile(std::vector<double> values, double q);
double median(const std::vector<double> &values);
double mean(const std::vector<double> &values);
double range(const std::vector<double> &values);
std::vector<double> pointCoordinates(const Points &points, int axis);
std::vector<double> absoluteDeviations(const std::vector<double> &values, double center = 0.);
double robustSigma(const std::vector<double> &values);
std::pair<double, double> horizontalExtent(const Points &points);
struct LineFit {
    std::vector<double> error;
    double intercept = 0., slope = 0., center = 0.;
};
LineFit robustLine(const Points &points, int dependent = 1);
Points traceMaskSide(const cv::Mat &mask, const std::string &side, int margin);
Points withoutSteepSections(const Points &points, int across_axis);
Edges paperEdges(const cv::Mat &mask, bool reject_outliers = true);
cv::Rect2d edgeBounds(const Edges &edges);
bool paperOutside(const cv::Mat &gray, const Edges &edges, bool interrupted = false);
std::vector<Edges> printedBorders(const cv::Mat &gray, const cv::Mat &foreground,
                                  double minimum_width, const cv::Mat &prepared_ink = {});
double quadraticBaselineResiduals(const Points &points, std::vector<double> &errors);
struct DocumentTextAnalysis {
    cv::Mat image, mask;
    bool observed_boundary = false;
    bool light_ink = false;
    std::vector<Points> rows, extents;
    cv::Mat contrast;
};
bool hasStraightOppositeSides(const Edges &edges, int image_width);
struct DocumentObservations {
    DocumentTextAnalysis analysis;
    Edges physical_edges;
    bool physical_rectangle = false;
    cv::Mat border_ink;
    std::vector<Edges> borders;
    Edges printed_edges;
    cv::Rect projecting_frame;
    std::vector<Points> text;
    std::vector<DocumentReferenceLine> rules, stems, ornaments, aligned_blocks, block_margins;
    std::vector<DocumentReferenceLine> compact_guides, dotted_frame;
};
Edges repeatedMargins(const DocumentObservations &observed);
Edges interruptedFrame(const DocumentObservations &observed, const cv::Mat &contrast);
Edges chromaticOutline(const cv::Mat &image, const std::vector<Points> &text);
std::vector<cv::Point> measuredSheet(const cv::Mat &image, const std::vector<Points> &rows,
                                     int clipped = 0, bool complete = false);
bool fragmentedRows(const std::vector<Points> &rows);
DocumentObservations gatherObservations(const cv::Mat &gray, const Edges &fold_edges,
                                        const FitCheckpoints &check, TextScript script);
void requireGray(const cv::Mat &gray);
} // namespace dewarper::detail
