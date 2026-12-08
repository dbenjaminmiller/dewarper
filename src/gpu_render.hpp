#pragma once
#include "pipeline_internal.hpp"
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

namespace dewarper::detail {
struct GpuUnavailable : Error {
    GpuUnavailable(Message reason, bool lasting) : Error(std::move(reason)), lasting(lasting) {}
    bool lasting;
};

class GpuRender {
  public:
    GpuRender(const cv::Mat &source, const PageProjection &projection, double scale,
              const Canvas &canvas, const CropBackdrop *backdrop = nullptr,
              std::size_t max_source_bytes = 0);
    ~GpuRender();
    GpuRender(const GpuRender &) = delete;
    GpuRender &operator=(const GpuRender &) = delete;
    cv::Mat rows(int first_row, int row_count, const PipelineCallbacks &callbacks = {});
    int passRows() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

enum class GpuResampling { Unknown, FixedPoint, Float, Half };
GpuResampling gpuResampling();

void releaseUnheldGpuPhotograph() noexcept;
} // namespace dewarper::detail
