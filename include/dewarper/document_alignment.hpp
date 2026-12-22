#pragma once
#include "dewarper/page_geometry.hpp"

namespace dewarper {
std::array<double, 4> staffCornerErrors(const PageModel &model,
                                        const std::vector<StaffTrace> &staves, const cv::Mat &gray);
std::optional<PageModel> refineObservedCorners(const PageModel &base,
                                               const std::vector<StaffTrace> &staves,
                                               const cv::Mat &gray, bool curved = false);
std::optional<PageModel> refineRuledExamples(const PageModel &base, const cv::Mat &gray,
                                             const std::vector<std::vector<cv::Point2d>> &text);
std::optional<PageModel> refinePanelRules(const PageModel &base, const cv::Mat &gray,
                                          const std::vector<std::vector<cv::Point2d>> &rows,
                                          const std::vector<int> &axes);
struct NonMusicLine;
std::optional<PageModel> refineStaffHeadings(const PageModel &base,
                                             const std::vector<NonMusicLine> &lines,
                                             cv::Size image_size);
void refineStaffAspect(PageModel &model, const std::vector<StaffTrace> &staves);
std::optional<PageModel> refineClosingBars(const PageModel &base,
                                           const std::vector<StaffTrace> &staves,
                                           const cv::Mat &gray);
std::optional<PageModel> refineBarlines(const PageModel &base,
                                        const std::vector<std::vector<cv::Point2d>> &rules,
                                        const std::vector<StaffTrace> &staves, cv::Size image_size);
std::optional<PageModel>
refineStaffWidth(const PageModel &base, const std::vector<StaffTrace> &staves, const cv::Mat &gray);
std::optional<PageModel> refineStaffPitch(const PageModel &base,
                                          const std::vector<StaffTrace> &staves,
                                          cv::Size image_size, double strength = 1.);
std::optional<PageModel> refineStaffAlignment(const PageModel &base,
                                              const std::vector<StaffTrace> &staves,
                                              cv::Size image_size);
std::optional<PageModel> refineStaffProfiles(const PageModel &base,
                                             const std::vector<StaffTrace> &staves,
                                             const cv::Mat &gray);
std::optional<PageModel> refineStaffCorners(const PageModel &base,
                                            const std::vector<StaffTrace> &staves,
                                            cv::Size image_size);
PageModel refineFrameAlignment(const PageModel &base, const std::vector<cv::Point2d> &top,
                               const std::vector<cv::Point2d> &bottom,
                               const std::vector<std::vector<cv::Point2d>> &text,
                               cv::Size image_size);
PageModel refineDocumentAlignment(const PageModel &base,
                                  const std::vector<std::vector<cv::Point2d>> &lines,
                                  const std::vector<int> &axes, cv::Size image_size,
                                  const FitCheckpoint &checkpoint = {});
} // namespace dewarper
