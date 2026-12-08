#pragma once
#include "dewarper/messages.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/types.hpp"
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dewarper {
struct NoMusicDetected : Error {
    int detected_count;
    explicit NoMusicDetected(int count)
        : Error(pluralMessage("could not detect at least three long five-line music staves "
                              "(detected %d)",
                              "could not detect at least three long five-line music staves "
                              "(detected %d)",
                              static_cast<unsigned long long>(count), count)),
          detected_count(count) {}

  protected:
    NoMusicDetected(Message message, int count)
        : Error(std::move(message)), detected_count(count) {}
};
struct SecondMusicPageNotDetected : NoMusicDetected {
    std::vector<StaffTrace> staves;
    SecondMusicPageNotDetected(int count, std::vector<StaffTrace> page)
        : NoMusicDetected(Message("could not detect two separate music pages with at least "
                                  "three staves each"),
                          count),
          staves(std::move(page)) {}
};
std::vector<std::vector<StaffTrace>> detectMusicPages(const cv::Mat &gray,
                                                      std::optional<int> page_count = std::nullopt,
                                                      const std::vector<PageFold> &folds = {});
std::vector<StaffTrace> detectStaves(const cv::Mat &gray, const std::vector<PageFold> &folds = {});

struct VerticalRule {
    std::vector<cv::Point2d> points;
    double confidence = 0;
    std::string kind = "barline";
};
std::vector<VerticalRule> detectVerticalRules(const cv::Mat &gray,
                                              const std::vector<StaffTrace> &staves);
} // namespace dewarper
