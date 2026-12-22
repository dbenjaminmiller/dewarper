#include "paper_synthesis.hpp"
#include "gpu_analysis.hpp"
#include "parallel.hpp"
#include "cache_memory.hpp"
#include <mutex>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace dewarper::detail {
namespace {
constexpr int tone_side = 320;
constexpr std::array<int, 3> grain_sides{256, 128, 64};
constexpr int grain_limit = 1024;

float luminance(const cv::Vec3f &bgr) { return .114f * bgr[0] + .587f * bgr[1] + .299f * bgr[2]; }

Canvas unrotated(Canvas canvas) {
    if (!canvas.unrotated_size.empty())
        canvas.size = canvas.unrotated_size;
    canvas.quarter_turns = 0;
    canvas.unrotated_size = canvas.size;
    return canvas;
}

double sourcePerUnit(const PageProjection &projection, const Canvas &canvas,
                     double analysis_scale) {
    const cv::Point2d centre =
        canvas.origin + cv::Point2d((canvas.size.width - 1) * .5 / canvas.ppu,
                                    (canvas.size.height - 1) * .5 / canvas.yppu);
    const double step = 1. / canvas.ppu;
    const auto across = (projection.forward(centre + cv::Point2d(step, 0)) -
                         projection.forward(centre - cv::Point2d(step, 0))) /
                        (2 * step);
    const auto down = (projection.forward(centre + cv::Point2d(0, step)) -
                       projection.forward(centre - cv::Point2d(0, step))) /
                      (2 * step);
    return std::sqrt(std::abs(across.x * down.y - across.y * down.x)) / analysis_scale;
}

class Pyramid {
  public:
    Pyramid(const cv::Mat &analysis, const cv::Mat &page_mask) {
        cv::Mat half, closed, page;
        cv::pyrDown(analysis, half);
        cv::pyrDown(page_mask, page);
        detail::morphologyEx(half, closed, cv::MORPH_CLOSE,
                             cv::getStructuringElement(cv::MORPH_RECT, {5, 5}));
        cv::Mat before, after, ink(half.size(), CV_8U);
        cv::cvtColor(half, before, cv::COLOR_BGR2GRAY);
        cv::cvtColor(closed, after, cv::COLOR_BGR2GRAY);
        for (int y = 0; y < ink.rows; ++y) {
            const auto *was = before.ptr<std::uint8_t>(y);
            const auto *paper = after.ptr<std::uint8_t>(y);
            auto *mark = ink.ptr<std::uint8_t>(y);
            for (int x = 0; x < ink.cols; ++x)
                mark[x] = paper[x] - was[x] > std::max(10., .08 * paper[x]) ? 255 : 0;
        }
        paper_ = {cv::Mat(), closed};
        ink_ = {cv::Mat(), ink};
        page_ = {page_mask, page};
    }
    int level(double reduction) {
        int level = 1;
        while (level < 16 && std::ldexp(2., level) <= reduction)
            ++level;
        while (static_cast<int>(paper_.size()) <= level) {
            cv::Mat paper, ink, page;
            cv::pyrDown(paper_.back(), paper);
            cv::pyrDown(ink_.back(), ink);
            cv::pyrDown(page_.back(), page);
            paper_.push_back(paper);
            ink_.push_back(ink);
            page_.push_back(page);
        }
        return level;
    }
    const cv::Mat &paper(int level) const { return paper_.at(level); }
    const cv::Mat &ink(int level) const { return ink_.at(level); }
    const cv::Mat &page(int level) const { return page_.at(level); }

  private:
    std::vector<cv::Mat> paper_, ink_, page_;
};

void renderTone(Pyramid &pyramid, const PageProjection &projection, const Canvas &tone,
                double analysis_per_tone, cv::Mat &paper, cv::Mat &ink, cv::Mat &page) {
    const int level = pyramid.level(analysis_per_tone / 2);
    const double factor = std::ldexp(1., -level);
    constexpr int step = 4;
    const int columns = (tone.size.width + step - 2) / step + 1,
              rows = (tone.size.height + step - 2) / step + 1;
    std::vector<cv::Point2d> flat;
    flat.reserve(static_cast<std::size_t>(columns) * rows);
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < columns; ++i)
            flat.emplace_back(tone.origin.x + i * step / tone.ppu,
                              tone.origin.y + j * step / tone.yppu);
    const auto grid = projection.forward(flat);
    cv::Mat map_x(tone.size, CV_32F), map_y(tone.size, CV_32F);
    for (int y = 0; y < tone.size.height; ++y) {
        const int j = std::min(y / step, rows - 1), below = std::min(j + 1, rows - 1);
        const double t = double(y - j * step) / step;
        auto *out_x = map_x.ptr<float>(y), *out_y = map_y.ptr<float>(y);
        for (int x = 0; x < tone.size.width; ++x) {
            const int i = std::min(x / step, columns - 1), right = std::min(i + 1, columns - 1);
            const double s = double(x - i * step) / step;
            const auto &a = grid[j * columns + i], &b = grid[j * columns + right],
                       &c = grid[below * columns + i], &d = grid[below * columns + right];
            const auto point = (a * (1 - s) + b * s) * (1 - t) + (c * (1 - s) + d * s) * t;
            const bool known = finite(point);
            out_x[x] = known ? static_cast<float>(point.x * factor) : -1e6f;
            out_y[x] = known ? static_cast<float>(point.y * factor) : -1e6f;
        }
    }
    cv::remap(pyramid.paper(level), paper, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT,
              cv::Scalar::all(0));
    cv::remap(pyramid.ink(level), ink, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
    cv::remap(pyramid.page(level), page, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
}

cv::Mat pushPull(const cv::Mat &values, const cv::Mat &weights, const cv::Vec3f &fallback) {
    std::vector<cv::Mat> sums(1), masses(1, weights.clone());
    sums[0].create(values.size(), CV_32FC3);
    for (int y = 0; y < values.rows; ++y) {
        const auto *value = values.ptr<cv::Vec3f>(y);
        const auto *weight = weights.ptr<float>(y);
        auto *sum = sums[0].ptr<cv::Vec3f>(y);
        for (int x = 0; x < values.cols; ++x)
            sum[x] = value[x] * weight[x];
    }
    while (std::max(sums.back().cols, sums.back().rows) > 1) {
        cv::Mat sum, mass;
        cv::pyrDown(sums.back(), sum);
        cv::pyrDown(masses.back(), mass);
        sums.push_back(sum);
        masses.push_back(mass);
    }
    cv::Mat filled;
    for (auto level = static_cast<int>(sums.size()) - 1; level >= 0; --level) {
        cv::Mat above;
        if (!filled.empty())
            cv::pyrUp(filled, above, sums[level].size());
        filled.create(sums[level].size(), CV_32FC3);
        for (int y = 0; y < filled.rows; ++y) {
            const auto *sum = sums[level].ptr<cv::Vec3f>(y);
            const auto *mass = masses[level].ptr<float>(y);
            const auto *coarse = above.empty() ? nullptr : above.ptr<cv::Vec3f>(y);
            auto *out = filled.ptr<cv::Vec3f>(y);
            for (int x = 0; x < filled.cols; ++x) {
                const auto from_above = coarse ? coarse[x] : fallback;
                const float weight = std::min(1.f, 2 * mass[x]);
                out[x] = mass[x] > 1e-6f ? sum[x] * (weight / mass[x]) + from_above * (1 - weight)
                                         : from_above;
            }
        }
    }
    return filled;
}

cv::Mat paperWeights(const cv::Mat &values, const cv::Mat &page, const cv::Vec3f &colour) {
    cv::Mat inside = page >= 250;
    cv::erode(inside, inside, cv::Mat());
    cv::Mat light(values.size(), CV_32F, cv::Scalar(0));
    for (int y = 0; y < values.rows; ++y) {
        const auto *value = values.ptr<cv::Vec3f>(y);
        const auto *in = inside.ptr<std::uint8_t>(y);
        auto *out = light.ptr<float>(y);
        for (int x = 0; x < values.cols; ++x)
            if (in[x])
                out[x] = luminance(value[x]);
    }
    const int reach = std::max(3, cvRound(.028 * std::max(values.cols, values.rows)) | 1);
    const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {reach, reach});
    cv::Mat around;
    detail::dilate(light, around, kernel);
    around.setTo(255, inside == 0);
    detail::erode(around, around, kernel);
    cv::Mat weights(values.size(), CV_32F, cv::Scalar(0));
    const float darkest = .5f * luminance(colour);
    for (int y = 0; y < values.rows; ++y) {
        const auto *level = light.ptr<float>(y);
        const auto *paper = around.ptr<float>(y);
        const auto *in = inside.ptr<std::uint8_t>(y);
        auto *weight = weights.ptr<float>(y);
        for (int x = 0; x < values.cols; ++x)
            weight[x] = in[x] && level[x] >= darkest && level[x] >= .75f * paper[x];
    }
    return weights;
}

cv::Mat paperTone(const cv::Mat &values, const cv::Mat &weights, const cv::Mat &page,
                  const cv::Vec3f &colour) {
    cv::Mat tone = pushPull(values, weights, colour);
    cv::Mat distance;
    cv::distanceTransform(page <= 127, distance, cv::DIST_L2, 3);
    const double fade = std::max(4., .2 * std::sqrt(cv::countNonZero(page > 127)));
    for (int y = 0; y < tone.rows; ++y) {
        const auto *away = distance.ptr<float>(y);
        auto *out = tone.ptr<cv::Vec3f>(y);
        for (int x = 0; x < tone.cols; ++x)
            if (away[x] > 0) {
                const auto kept = static_cast<float>(std::exp(-away[x] / fade));
                out[x] = colour + (out[x] - colour) * kept;
            }
    }
    return tone;
}

std::vector<cv::Rect> blankWindows(const cv::Mat &values, const cv::Mat &weights,
                                   const cv::Mat &ink, const cv::Mat &page, cv::Size size,
                                   float lightness) {
    if (size.width < 1 || size.height < 1 || size.width >= values.cols ||
        size.height >= values.rows)
        return {};
    cv::Mat inside = page >= 250, light(values.size(), CV_32F);
    cv::erode(inside, inside, cv::Mat());
    for (int y = 0; y < values.rows; ++y) {
        const auto *value = values.ptr<cv::Vec3f>(y);
        auto *out = light.ptr<float>(y);
        for (int x = 0; x < values.cols; ++x)
            out[x] = luminance(value[x]);
    }
    cv::Mat inside_sums, paper_sums, ink_sums, light_sums;
    cv::integral(inside / 255, inside_sums, CV_32S);
    cv::integral(weights, paper_sums, CV_64F);
    cv::integral(ink, ink_sums, CV_64F);
    cv::integral(light, light_sums, CV_64F);
    const auto total = [](const cv::Mat &sums, const cv::Rect &rect, auto zero) {
        using T = decltype(zero);
        return sums.at<T>(rect.br().y, rect.br().x) - sums.at<T>(rect.y, rect.br().x) -
               sums.at<T>(rect.br().y, rect.x) + sums.at<T>(rect.y, rect.x);
    };
    const int area = size.area();
    std::vector<std::tuple<double, double, double, int, int>> found;
    for (int y = 0; y + size.height <= values.rows; ++y)
        for (int x = 0; x + size.width <= values.cols; ++x) {
            const cv::Rect rect({x, y}, size);
            if (total(inside_sums, rect, 0) < area)
                continue;
            const double printed = total(ink_sums, rect, 0.) / 255,
                         missing = area - total(paper_sums, rect, 0.);
            if (printed > .005 * area || missing > .05 * area)
                continue;
            found.emplace_back(std::round(printed * 10), std::round(missing),
                               std::abs(total(light_sums, rect, 0.) / area - lightness), y, x);
        }
    std::sort(found.begin(), found.end());
    std::vector<cv::Rect> chosen;
    for (const auto &[printed, missing, difference, y, x] : found) {
        const cv::Rect rect({x, y}, size);
        if (std::none_of(chosen.begin(), chosen.end(),
                         [&](const cv::Rect &taken) { return (taken & rect).area() * 4 > area; }))
            chosen.push_back(rect);
        if (chosen.size() == 8)
            break;
    }
    return chosen;
}

bool blank(const cv::Mat &window) {
    cv::Mat gray, blurred;
    cv::cvtColor(window, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    cv::GaussianBlur(gray, blurred, cv::Size(), 3.);
    cv::Mat detail = gray - blurred, magnitude = cv::abs(detail);
    std::vector<float> sizes(magnitude.begin<float>(), magnitude.end<float>());
    std::nth_element(sizes.begin(), sizes.begin() + sizes.size() / 2, sizes.end());
    const float usual = sizes[sizes.size() / 2] * 1.4826f;
    const auto dark =
        static_cast<std::size_t>(cv::countNonZero(detail < -std::max(10.f, 6 * usual)));
    return dark * 2000 <= window.total();
}

cv::Mat grainOf(const cv::Mat &window, double sigma) {
    cv::Mat pixels, blurred;
    window.convertTo(pixels, CV_32FC3);
    cv::GaussianBlur(pixels, blurred, cv::Size(), sigma, sigma, cv::BORDER_REFLECT_101);
    cv::Mat grain = pixels - blurred, rows, columns;
    cv::reduce(grain, rows, 1, cv::REDUCE_AVG);
    cv::reduce(grain, columns, 0, cv::REDUCE_AVG);
    for (int y = 0; y < grain.rows; ++y) {
        auto *value = grain.ptr<cv::Vec3f>(y);
        const auto row = rows.at<cv::Vec3f>(y);
        for (int x = 0; x < grain.cols; ++x)
            value[x] -= row + columns.at<cv::Vec3f>(x);
    }
    cv::Scalar mean, deviation;
    cv::meanStdDev(grain, mean, deviation);
    for (int y = 0; y < grain.rows; ++y) {
        auto *value = grain.ptr<cv::Vec3f>(y);
        for (int x = 0; x < grain.cols; ++x)
            for (int c = 0; c < 3; ++c)
                value[x][c] = static_cast<float>(std::clamp<double>(
                    value[x][c], mean[c] - 3 * deviation[c], mean[c] + 3 * deviation[c]));
    }
    grain -= cv::mean(grain);
    return grain;
}

std::uint64_t cellHash(std::int64_t i, std::int64_t j) {
    std::uint64_t hash = static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull ^
                         static_cast<std::uint64_t>(j) * 0xC2B2AE3D27D4EB4Full;
    hash ^= hash >> 31;
    hash *= 0xBF58476D1CE4E5B9ull;
    hash ^= hash >> 27;
    hash *= 0x94D049BB133111EBull;
    return hash ^ (hash >> 31);
}
double smoothStep(double t) { return t * t * (3 - 2 * t); }

struct PaperPreparation {
    cv::Mat tone;
    Canvas tone_canvas;
    cv::Point2d window_origin;
    double per_unit = 1., sigma = 1.;
    int side = 0;
    nlohmann::json report;
};
struct PaperKey {
    cv::Point2d origin;
    cv::Size size;
    double ppu, yppu;
    cv::Vec3b colour;
    cv::Mat mask;
    bool operator==(const PaperKey &other) const {
        return origin == other.origin && size == other.size && ppu == other.ppu &&
               yppu == other.yppu && colour == other.colour && mask.data == other.mask.data &&
               mask.size() == other.mask.size() && mask.step == other.mask.step;
    }
};
PaperPreparation preparePaper(const Document &document, const PageProjection &projection,
                              const Canvas &planned, cv::Vec3b colour) {
    PaperPreparation preparation;
    auto &made = preparation.report;
    made = {{"synthesized", false}};
    const auto fail = [&](const char *reason) {
        made["reason"] = reason;
        return preparation;
    };
    const auto analysis = analysisPixels(document);
    if (planned.page_mask.empty() || planned.page_mask.size() != analysis.size() ||
        planned.size.empty())
        return fail("no page mask");
    const auto plain = unrotated(planned);
    const double per_unit = sourcePerUnit(projection, plain, document.analysis_scale);
    if (!std::isfinite(per_unit) || per_unit <= 0)
        return fail("no scale for the grain");
    preparation.per_unit = per_unit;
    const auto tone = reducedCanvas(plain, tone_side, tone_side);
    preparation.tone_canvas = tone;
    preparation.tone_canvas.page_mask.release();
    made["tone_size"] = {tone.size.width, tone.size.height};
    Pyramid pyramid(analysis, planned.page_mask);
    cv::Mat small, small_ink, small_page, values;
    renderTone(pyramid, projection, tone, per_unit * document.analysis_scale / tone.ppu, small,
               small_ink, small_page);
    small.convertTo(values, CV_32FC3);
    const cv::Vec3f paper_colour(colour[0], colour[1], colour[2]);
    const auto weights = paperWeights(values, small_page, paper_colour);
    const double on_page = cv::countNonZero(small_page > 127), on_paper = cv::sum(weights)[0];
    made["tone_paper_fraction"] = on_page > 0 ? on_paper / on_page : 0.;
    if (on_paper < 24 || on_paper < .05 * on_page)
        return fail("too little paper on the page");
    preparation.tone = paperTone(values, weights, small_page, paper_colour);
    const auto source = sourceImage(document).bgr;
    for (const int side : grain_sides) {
        const cv::Size across(cvRound(side * tone.ppu / per_unit),
                              cvRound(side * tone.yppu / per_unit));
        for (const auto &rect : blankWindows(values, weights, small_ink, small_page, across,
                                             luminance(paper_colour))) {
            Canvas window = plain;
            window.origin = tone.origin + cv::Point2d(rect.x / tone.ppu, rect.y / tone.yppu);
            window.ppu = window.yppu = per_unit;
            window.size = window.unrotated_size = {side, side};
            window.crop = nullptr;
            window.page_mask.release();
            if (blank(renderRows(source, projection, document.analysis_scale, window, 0, side))) {
                preparation.window_origin = window.origin;
                preparation.side = side;
                preparation.sigma = std::clamp(.6 * per_unit / tone.ppu, 1.5, 10.);
                return preparation;
            }
        }
    }
    return fail("no blank paper for the grain");
}
} // namespace

struct PaperSynthesisCache::Data {
    struct Entry {
        PaperKey key;
        std::shared_ptr<const PaperPreparation> prepared;
        struct Density {
            double ppu, yppu;
            std::shared_ptr<const PaperSynthesis> paper;
            nlohmann::json report;
        };
        std::vector<Density> densities;
    };
    std::mutex mutex;
    std::vector<Entry> entries;
    std::shared_ptr<CacheResidency> residency;
    void account() {
        std::size_t bytes = 0;
        for (const auto &entry : entries) {
            bytes += entry.key.mask.total() * entry.key.mask.elemSize();
            bytes += entry.prepared->tone.total() * entry.prepared->tone.elemSize();
            for (const auto &density : entry.densities)
                if (density.paper)
                    bytes += density.paper->grainBytes();
        }
        residency->setBytes(bytes);
    }
    bool tryClear() {
        std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
        if (!lock)
            return false;
        entries.clear();
        residency->setBytes(0);
        return true;
    }
};
PaperSynthesisCache::PaperSynthesisCache() : data_(std::make_shared<Data>()) {
    data_->residency = CacheResidency::track([weak = std::weak_ptr<Data>(data_)] {
        const auto data = weak.lock();
        return data && data->tryClear();
    });
}
void PaperSynthesisCache::clear() { data_->tryClear(); }
std::shared_ptr<const PaperSynthesis>
PaperSynthesis::make(const Document &document, const PageProjection &projection,
                     const Canvas &planned, const Canvas &canvas, cv::Vec3b colour,
                     nlohmann::json *report, PaperSynthesisCache *cache) {
    const auto plain = unrotated(planned), shown = unrotated(canvas);
    const PaperKey key{plain.origin, plain.size, plain.ppu, plain.yppu, colour, planned.page_mask};
    const auto positioned = [&](const std::shared_ptr<const PaperSynthesis> &base) {
        if (!base)
            return base;
        auto paper = std::make_shared<PaperSynthesis>(*base);
        paper->origin_ = shown.origin;
        paper->ppu_ = shown.ppu;
        paper->yppu_ = shown.yppu;
        paper->unrotated_ = shown.size;
        paper->quarter_turns_ = canvas.quarter_turns;
        return std::shared_ptr<const PaperSynthesis>(paper);
    };
    std::shared_ptr<const PaperPreparation> prepared;
    if (cache) {
        std::lock_guard<std::mutex> lock(cache->data_->mutex);
        cache->data_->residency->touch();
        for (const auto &entry : cache->data_->entries)
            if (entry.key == key) {
                prepared = entry.prepared;
                for (const auto &density : entry.densities)
                    if (density.ppu == shown.ppu && density.yppu == shown.yppu) {
                        if (report)
                            *report = density.report;
                        return positioned(density.paper);
                    }
                break;
            }
    }
    if (!prepared)
        prepared = std::make_shared<const PaperPreparation>(
            preparePaper(document, projection, planned, colour));
    auto made = prepared->report;
    std::shared_ptr<PaperSynthesis> paper;
    if (prepared->side && !canvas.size.empty()) {
        paper = std::shared_ptr<PaperSynthesis>(new PaperSynthesis);
        const double per_unit = prepared->per_unit;
        paper->source_per_unit_ = per_unit;
        paper->tone_ = prepared->tone;
        paper->tone_origin_ = prepared->tone_canvas.origin;
        paper->tone_ppu_ = prepared->tone_canvas.ppu;
        paper->tone_yppu_ = prepared->tone_canvas.yppu;
        paper->grain_x_ = shown.ppu / per_unit;
        paper->grain_y_ = shown.yppu / per_unit;
        const int side =
            std::min(prepared->side,
                     static_cast<int>(grain_limit / std::max(paper->grain_x_, paper->grain_y_)));
        if (std::min(side * paper->grain_x_, side * paper->grain_y_) >= 12) {
            Canvas window = plain;
            window.origin = prepared->window_origin;
            window.ppu = shown.ppu;
            window.yppu = shown.yppu;
            window.size = window.unrotated_size =
                cv::Size(std::max(1, cvRound(side * shown.ppu / per_unit)),
                         std::max(1, cvRound(side * shown.yppu / per_unit)));
            window.crop = nullptr;
            window.page_mask.release();
            const auto pixels = renderRows(sourceImage(document).bgr, projection,
                                           document.analysis_scale, window, 0, window.size.height);
            paper->grain_ = grainOf(pixels, prepared->sigma * paper->grain_x_);
            paper->cell_ = side / 3.;
            paper->offsets_ = side - static_cast<int>(std::ceil(2 * paper->cell_));
            const auto centre = projection.forward(
                window.origin + cv::Point2d(window.size.width * .5 / window.ppu,
                                            window.size.height * .5 / window.yppu));
            made["grain_window"] = {{"centre_source", point(centre / document.analysis_scale)},
                                    {"size", {window.size.width, window.size.height}}};
        }
        made["grain_sigma_source_pixels"] = prepared->sigma;
        made["grain_output_pixels_per_source_pixel"] = {paper->grain_x_, paper->grain_y_};
        made["synthesized"] = true;
        made.erase("reason");
    }
    if (cache) {
        {
            std::lock_guard<std::mutex> lock(cache->data_->mutex);
            auto &entries = cache->data_->entries;
            auto found = std::find_if(entries.begin(), entries.end(),
                                      [&](const auto &entry) { return entry.key == key; });
            if (found == entries.end()) {
                if (entries.size() == 4)
                    entries.erase(entries.begin());
                entries.push_back({key, prepared, {}});
                found = std::prev(entries.end());
            }
            const auto exists = std::any_of(
                found->densities.begin(), found->densities.end(), [&](const auto &density) {
                    return density.ppu == shown.ppu && density.yppu == shown.yppu;
                });
            if (!exists) {
                if (found->densities.size() == 4)
                    found->densities.erase(found->densities.begin());
                found->densities.push_back({shown.ppu, shown.yppu, paper, made});
            }
            cache->data_->account();
        }
        CacheMemory::instance().trim(cache->data_->residency.get());
    }
    if (report)
        *report = made;
    return positioned(paper);
}

cv::Vec3f PaperSynthesis::paperAt(double u, double v) const {
    const cv::Point2d flat(origin_.x + u / ppu_, origin_.y + v / yppu_);
    const double tx = std::clamp((flat.x - tone_origin_.x) * tone_ppu_, 0., tone_.cols - 1.),
                 ty = std::clamp((flat.y - tone_origin_.y) * tone_yppu_, 0., tone_.rows - 1.);
    const int x0 = static_cast<int>(tx), y0 = static_cast<int>(ty),
              x1 = std::min(x0 + 1, tone_.cols - 1), y1 = std::min(y0 + 1, tone_.rows - 1);
    const auto fx = static_cast<float>(tx - x0), fy = static_cast<float>(ty - y0);
    const auto *upper = tone_.ptr<cv::Vec3f>(y0), *lower = tone_.ptr<cv::Vec3f>(y1);
    const cv::Vec3f paper = (upper[x0] * (1 - fx) + upper[x1] * fx) * (1 - fy) +
                            (lower[x0] * (1 - fx) + lower[x1] * fx) * fy;
    if (grain_.empty())
        return paper;
    const double gx = flat.x * source_per_unit_ / cell_, gy = flat.y * source_per_unit_ / cell_;
    const double left = std::floor(gx), top = std::floor(gy);
    const double across = smoothStep(gx - left), down = smoothStep(gy - top);
    cv::Vec3f grain(0, 0, 0);
    double squares = 0;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i) {
            const double weight = (i ? across : 1 - across) * (j ? down : 1 - down);
            if (weight <= 0)
                continue;
            const auto cell_x = static_cast<std::int64_t>(left) + i,
                       cell_y = static_cast<std::int64_t>(top) + j;
            const auto hash = cellHash(cell_x, cell_y);
            double x = (gx - double(cell_x - 1)) * cell_, y = (gy - double(cell_y - 1)) * cell_;
            if (hash & 1)
                x = 2 * cell_ - x;
            if (hash & 2)
                y = 2 * cell_ - y;
            x += static_cast<double>((hash >> 8) % static_cast<std::uint64_t>(offsets_ + 1));
            y += static_cast<double>((hash >> 32) % static_cast<std::uint64_t>(offsets_ + 1));
            const int column = std::clamp(static_cast<int>(x * grain_x_), 0, grain_.cols - 1),
                      row = std::clamp(static_cast<int>(y * grain_y_), 0, grain_.rows - 1);
            grain += grain_.at<cv::Vec3f>(row, column) * static_cast<float>(weight);
            squares += weight * weight;
        }
    return paper + grain * static_cast<float>(1 / std::sqrt(squares));
}

cv::Mat PaperSynthesis::painted(const cv::Mat &bgr, const cv::Mat &page, int first_row) const {
    cv::Mat out(bgr.size(), CV_8UC3);
    parallelChunks(bgr.rows, 8, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *pixel = bgr.ptr<cv::Vec3b>(y);
            const auto *alpha = page.ptr<std::uint8_t>(y);
            auto *result = out.ptr<cv::Vec3b>(y);
            const int row = first_row + y;
            for (int x = 0; x < bgr.cols; ++x) {
                const int a = alpha[x];
                if (a == 255) {
                    result[x] = pixel[x];
                    continue;
                }
                const auto place = unrotatedPixel(x, row, quarter_turns_, unrotated_);
                const auto paper = paperAt(place.x, place.y);
                for (int c = 0; c < 3; ++c)
                    result[x][c] = cv::saturate_cast<std::uint8_t>(
                        (pixel[x][c] * a + std::clamp(paper[c], 0.f, 255.f) * (255 - a)) / 255.f);
            }
        }
    });
    return out;
}
} // namespace dewarper::detail
