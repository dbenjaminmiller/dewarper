#pragma once
#include "dewarper/messages.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace dewarper::detail {
void gaussianBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x,
                  double sigma_y = 0, int border = cv::BORDER_DEFAULT);
void erode(const cv::Mat &src, cv::Mat &dst, const cv::Mat &kernel);
void dilate(const cv::Mat &src, cv::Mat &dst, const cv::Mat &kernel);
void morphologyEx(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel);

namespace gpu {
bool fixedPointKernels(const cv::Mat &src, cv::Size ksize, double sigma_x, double sigma_y,
                       int border, std::vector<std::uint32_t> &across,
                       std::vector<std::uint32_t> &down);
bool gaussianBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x, double sigma_y,
                  int border);
bool morphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel);
bool available(Message *reason = nullptr);
} // namespace gpu
} // namespace dewarper::detail
