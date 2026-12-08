#pragma once
#include "pipeline_internal.hpp"
#include <memory>

namespace dewarper::detail {
class PaperSynthesisCache {
  public:
    PaperSynthesisCache();
    void clear();

  private:
    friend class PaperSynthesis;
    struct Data;
    std::shared_ptr<Data> data_;
};

class PaperSynthesis {
  public:
    static std::shared_ptr<const PaperSynthesis>
    make(const Document &document, const PageProjection &projection, const Canvas &planned,
         const Canvas &canvas, cv::Vec3b colour, nlohmann::json *report = nullptr,
         PaperSynthesisCache *cache = nullptr);
    std::size_t grainBytes() const { return grain_.total() * grain_.elemSize(); }
    cv::Mat painted(const cv::Mat &bgr, const cv::Mat &page, int first_row) const;

  private:
    PaperSynthesis() = default;
    cv::Vec3f paperAt(double u, double v) const;

    cv::Point2d origin_;
    double ppu_ = 1., yppu_ = 1.;
    cv::Size unrotated_;
    int quarter_turns_ = 0;
    cv::Mat tone_;
    cv::Point2d tone_origin_;
    double tone_ppu_ = 1., tone_yppu_ = 1.;
    cv::Mat grain_;
    double source_per_unit_ = 1., grain_x_ = 1., grain_y_ = 1.;
    double cell_ = 1.; // source pixels
    int offsets_ = 0;
};
} // namespace dewarper::detail
