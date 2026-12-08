#include "parallel_morphology.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace dewarper::detail {
namespace {
void whole(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
    if (op == cv::MORPH_ERODE)
        cv::erode(src, dst, kernel);
    else if (op == cv::MORPH_DILATE)
        cv::dilate(src, dst, kernel);
    else
        cv::morphologyEx(src, dst, op, kernel);
}
void banded(const cv::Mat &from, cv::Mat &to, int op, const cv::Mat &kernel) {
    parallelChunks(from.rows, std::max(32, kernel.rows), [&](int begin, int end) {
        cv::Mat rows = to.rowRange(begin, end);
        whole(from.rowRange(begin, end), rows, op, kernel);
    });
}
} // namespace

void cpuMorphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
    if ((op != cv::MORPH_ERODE && op != cv::MORPH_DILATE && op != cv::MORPH_OPEN &&
         op != cv::MORPH_CLOSE) ||
        src.type() != CV_8UC1 || src.isSubmatrix() || dst.isSubmatrix() ||
        src.total() < (std::size_t(1) << 20)) {
        whole(src, dst, op, kernel);
        return;
    }
    dst.create(src.size(), src.type());
    const bool shared = dst.datastart < src.dataend && src.datastart < dst.dataend;
    cv::Mat out = shared ? cv::Mat(src.size(), src.type()) : dst;
    if (op == cv::MORPH_ERODE || op == cv::MORPH_DILATE)
        banded(src, out, op, kernel);
    else {
        const int first = op == cv::MORPH_OPEN ? cv::MORPH_ERODE : cv::MORPH_DILATE,
                  second = op == cv::MORPH_OPEN ? cv::MORPH_DILATE : cv::MORPH_ERODE;
        cv::Mat between(src.size(), src.type());
        banded(src, between, first, kernel);
        banded(between, out, second, kernel);
    }
    if (shared)
        out.copyTo(dst);
}
} // namespace dewarper::detail
