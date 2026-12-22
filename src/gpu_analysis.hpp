#pragma once
#include "dewarper/messages.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace dewarper::detail {
void resizeArea(const cv::Mat &src, cv::Mat &dst, cv::Size size, double scale = 0);
void gaussianBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x,
                  double sigma_y = 0, int border = cv::BORDER_DEFAULT);
void erode(const cv::Mat &src, cv::Mat &dst, const cv::Mat &kernel);
void dilate(const cv::Mat &src, cv::Mat &dst, const cv::Mat &kernel);
void morphologyEx(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel);
int connectedComponentsWithStats(const cv::Mat &src, cv::Mat &labels, cv::Mat &stats,
                                 cv::Mat &centroids, int connectivity = 8);

namespace gpu {
bool fixedPointKernels(const cv::Mat &src, cv::Size ksize, double sigma_x, double sigma_y,
                       int border, std::vector<std::uint32_t> &across,
                       std::vector<std::uint32_t> &down);
bool gaussianBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x, double sigma_y,
                  int border);
bool separableFloatBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x,
                        double sigma_y);
bool staffProfiles(const cv::Mat &signal, const std::vector<int> &xs, int half_width,
                   const std::vector<float> &slopes, cv::Mat &profiles);
bool morphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel);
#define DEWARPER_HAS_GPU_RIDGES 1
bool ridges(const cv::Mat &src, cv::Mat &dst, float threshold);
#define DEWARPER_HAS_GPU_MASKED_PAIR 1
bool maskedPair(const cv::Mat &src, const cv::Mat &mask, int first, int last, cv::Mat &dst);
#define DEWARPER_HAS_GPU_DECODE_BGR 1
bool decodeBgr(const cv::Mat &src, const cv::Mat &levels, cv::Mat &dst);
#define DEWARPER_HAS_GPU_CONTOUR_BAND 1
#define DEWARPER_HAS_GPU_GUIDE_CONTOUR 1
bool contourBand(const cv::Mat &base, const cv::Mat &margin, const cv::Mat &field,
                 const cv::Mat &quality, const cv::Mat &coefficients, const cv::Mat &xs,
                 const cv::Mat &ys, bool dirty, cv::Mat &dst, int reach = 0, int top = 0,
                 float bias = 0.f);
#define DEWARPER_HAS_GPU_PICK_PLATE 1
bool pickPlate(const std::vector<cv::Mat> &costs, int top, int rows, cv::Mat &dst);
#define DEWARPER_HAS_GPU_INK_GATE 1
bool inkGate(const cv::Mat &ink, const cv::Mat &levels, const cv::Mat &region,
             const cv::Mat &kernel, float blur, float floor, cv::Mat &dst);
#define DEWARPER_HAS_GPU_COMPONENT_PEAKS 1
bool componentPeaks(const cv::Mat &ink, const cv::Mat &gradient, const cv::Mat &labels,
                    const cv::Mat &nearby, const cv::Mat &heads, cv::Mat &peaks);
#define DEWARPER_HAS_GPU_COMPONENT_STATS 1
bool componentStats(const cv::Mat &src, cv::Mat &labels, cv::Mat &stats,
                    cv::Mat *centroids = nullptr);
#define DEWARPER_HAS_GPU_FINISH_LIGHT 1
bool finishLight(const cv::Mat &src, const cv::Mat &gain, const cv::Mat &levels, cv::Mat &dst);
#define DEWARPER_HAS_GPU_QUANTIZE 1
bool quantize(const cv::Mat &src, const cv::Mat &levels, cv::Mat &dst);
#define DEWARPER_HAS_GPU_SAMPLE_AREA 1
bool sampleArea(const cv::Mat &src, double fx, double fy, cv::Mat &dst);
#define DEWARPER_HAS_GPU_BINARY_RUNS 1
bool binaryRuns(const cv::Mat &src, int close, int open, cv::Mat &dst);
#define DEWARPER_HAS_GPU_ROW_MEDIANS 1
bool rowMedians(const cv::Mat &src, int width, cv::Mat &dst);
#define DEWARPER_HAS_GPU_GLARE_SAMPLE 1
bool glareSample(const cv::Mat &gray, const cv::Mat &solid, const cv::Mat &grain,
                 const cv::Mat &indices, cv::Mat &sums);
#define DEWARPER_HAS_GPU_LINE_RIDGES 1
#define DEWARPER_HAS_GPU_LINE_CANDIDATES 1
bool lineCandidates(const cv::Mat &src, const cv::Mat &kernels, const cv::Vec4f &limits,
                    cv::Mat &dst);
bool lineRidges(const cv::Mat &src, const cv::Mat &kernels, const cv::Vec4f &limits, cv::Mat &dst);
#define DEWARPER_HAS_GPU_GAIN 1
bool applyGain(const cv::Mat &src, const cv::Mat &gain, const cv::Mat &columns, float limit,
               cv::Mat &dst);
bool available(Message *reason = nullptr);
} // namespace gpu
} // namespace dewarper::detail
