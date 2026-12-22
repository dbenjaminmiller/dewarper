#include "../src/interior_crop.hpp"
#include <chrono>
#include <iostream>
#include <random>

using dewarper::detail::interiorCrop;
using Polygon = std::vector<cv::Point2d>;

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
bool contains(const Polygon &polygon, cv::Point2d point) {
    bool inside = false;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        const auto a = polygon[i], b = polygon[(i + 1) % polygon.size()];
        const auto edge = b - a, offset = point - a;
        const double cross = edge.x * offset.y - edge.y * offset.x;
        if (std::abs(cross) <= 1e-9 && offset.dot(edge) >= -1e-9 &&
            offset.dot(edge) <= edge.dot(edge) + 1e-9)
            return true;
        if ((a.y > point.y) != (b.y > point.y) &&
            point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
    }
    return inside;
}
void checkContained(const Polygon &polygon, const cv::Rect2d &rectangle, double guard = 0) {
    require(rectangle.area() > 0, "empty rectangle");
    for (int y = 0; y <= 50; ++y)
        for (int x = 0; x <= 50; ++x)
            for (const auto shift : {cv::Point2d(-guard, -guard), cv::Point2d(guard, -guard),
                                     cv::Point2d(-guard, guard), cv::Point2d(guard, guard)}) {
                const auto point =
                    rectangle.tl() +
                    cv::Point2d(rectangle.width * x / 50, rectangle.height * y / 50) + shift;
                require(contains(polygon, point), "crop or uncertainty footprint crossed outline");
            }
}
void basicGeometry() {
    const Polygon box{{0, 0}, {10, 0}, {10, 20}, {0, 20}};
    for (double guard : {0., .25, 2.}) {
        const auto crop = interiorCrop(box, guard, {100, 200});
        require(std::abs(crop.rectangle.area() - (10 - 2 * guard) * (20 - 2 * guard)) < 1e-8,
                "axis-aligned page did not retain its complete safe interior");
        checkContained(box, crop.rectangle, guard);
    }
    const Polygon diamond{{5, 0}, {10, 5}, {5, 10}, {0, 5}};
    for (double guard : {0., .25, 1.}) {
        const auto crop = interiorCrop(diamond, guard, {400, 400});
        const double optimum = (5 - 2 * guard) * (5 - 2 * guard);
        require(crop.rectangle.area() <= optimum + 1e-8 && crop.rectangle.area() >= .995 * optimum,
                "rotated-page rectangle is not close to the analytic maximum");
        checkContained(diamond, crop.rectangle, guard);
    }
    auto closed = diamond;
    closed.insert(closed.begin(), closed.front());
    closed.push_back(closed.front());
    require(interiorCrop(closed, 0, {400, 400}).rectangle ==
                interiorCrop(diamond, 0, {400, 400}).rectangle,
            "duplicate closing or consecutive vertex changed the crop");
    const Polygon spur{{0, 0}, {10, 0}, {10, 8}, {9, 7}, {10, 8}, {10, 10}, {0, 10}};
    for (const double guard : {0., .25}) {
        const auto rectangle = interiorCrop(spur, guard, {100, 100}).rectangle;
        require(std::abs(rectangle.area() - (10 - 2 * guard) * (10 - 2 * guard)) < 1e-8,
                "retraced raster spur split the closed page interior");
        checkContained(spur, rectangle, guard);
    }
    const Polygon touching{{0, 0}, {4, 0}, {4, 4}, {8, 4}, {8, 8}, {4, 8}, {4, 4}, {0, 4}};
    const auto touching_crop = interiorCrop(touching, 0, {80, 80}).rectangle;
    require(std::abs(touching_crop.area() - 16) < 1e-8,
            "raster-corner touch was rejected or bridged across exterior");
    checkContained(touching, touching_crop);
    const Polygon trapezoid{{0, 0}, {10, 0}, {8, 10}, {2, 10}};
    const auto trapezoid_crop = interiorCrop(trapezoid, 0, {100, 100});
    require(std::abs(trapezoid_crop.rectangle.area() - 60) < 1e-8,
            "trapezoid maximum differs from analytic result");
    checkContained(trapezoid, trapezoid_crop.rectangle);
    const Polygon triangle{{0, 0}, {10, 0}, {0, 10}};
    require(std::abs(interiorCrop(triangle, 0, {100, 100}).rectangle.area() - 25) < 1e-8,
            "triangle maximum differs from analytic result");
    const Polygon notch{{0, 0},     {4.995, 0}, {4.995, 7.123}, {5.005, 7.123},
                        {5.005, 0}, {10, 0},    {10, 10},       {0, 10}};
    const auto notched = interiorCrop(notch, 0, {100, 100});
    require(std::abs(notched.rectangle.area() - 49.95) < 1e-8,
            "sub-grid notch was bridged or unnecessarily widened");
    checkContained(notch, notched.rectangle);
}
void exhaustiveOracle() {
    std::mt19937 random(0x51ab23);
    constexpr int width = 12, height = 10;
    for (int trial = 0; trial < 80; ++trial) {
        std::vector<int> left(height), right(height);
        for (int row = 0; row < height; ++row) {
            left[row] = int(random() % 5);
            right[row] = 8 + int(random() % 5);
        }
        left[0] = 0;
        right[height - 1] = width;
        Polygon polygon{{double(left[0]), 0}, {double(right[0]), 0}};
        for (int row = 0; row < height; ++row) {
            polygon.emplace_back(right[row], row + 1);
            if (row + 1 < height)
                polygon.emplace_back(right[row + 1], row + 1);
        }
        polygon.emplace_back(left[height - 1], height);
        for (int row = height - 1; row >= 0; --row) {
            polygon.emplace_back(left[row], row);
            if (row)
                polygon.emplace_back(left[row - 1], row);
        }
        int optimum = 0;
        for (int top = 0; top < height; ++top)
            for (int bottom = top + 1; bottom <= height; ++bottom)
                for (int x0 = 0; x0 < width; ++x0)
                    for (int x1 = x0 + 1; x1 <= width; ++x1) {
                        bool inside = true;
                        for (int y = top; y < bottom; ++y)
                            inside = inside && x0 >= left[y] && x1 <= right[y];
                        if (inside)
                            optimum = std::max(optimum, (x1 - x0) * (bottom - top));
                    }
        const auto crop = interiorCrop(polygon, 0, {width, height});
        require(std::abs(crop.rectangle.area() - optimum) < 1e-8,
                "interior rectangle differs from independent exhaustive oracle");
        checkContained(polygon, crop.rectangle);
    }
}
void scaleAndComplexity() {
    const Polygon coincident{{0, -.2},
                             {.50765, -.2},
                             {.5076536129643371, -.10608449852736378},
                             {.507647118465012, -.10690121446109853},
                             {.5076539547826687, -.10604151315405455},
                             {.50766, .1},
                             {0, .1}};
    const auto retraced = interiorCrop(coincident, 0, {1536, 1536});
    require(retraced.rectangle.area() > .15,
            "near-coincident shared-endpoint edges were mistaken for a proper crossing");
    checkContained(coincident, retraced.rectangle);
    const Polygon thin{{1e8, -1e8}, {1e8 + .01, -1e8}, {1e8 + .01, -1e8 + 100}, {1e8, -1e8 + 100}};
    const auto crop = interiorCrop(thin, 0, {32, 1536});
    require(crop.rectangle.area() > .99 && crop.rectangle.area() < 1.01,
            "thin translated page lost its safe interior");
    require(interiorCrop(thin, .006, {32, 1536}).rectangle.empty(),
            "uncertainty larger than page accepted a rectangle");
    Polygon curved;
    constexpr int samples = 6000;
    for (int i = 0; i < samples; ++i) {
        const double angle = 2 * std::acos(-1.) * i / samples;
        curved.emplace_back(500 + 400 * std::cos(angle), 600 + 550 * std::sin(angle));
    }
    const auto start = std::chrono::steady_clock::now();
    const auto dense = interiorCrop(curved, 2, {1536, 1536});
    const double milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    checkContained(curved, dense.rectangle, 2);
    std::cout << "6000-edge bounded search: " << milliseconds << " ms; area "
              << dense.rectangle.area() << '\n';
    bool rejected = false;
    try {
        interiorCrop({{0, 0}, {1, 0}, {1, std::numeric_limits<double>::quiet_NaN()}}, 0);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "nonfinite polygon accepted");
}
void rippledEdge() {
    Polygon polygon;
    for (int i = 0; i <= 4600; ++i)
        polygon.emplace_back(i / 46., (i % 2 ? 2. : 0.) + i * .0001);
    polygon.emplace_back(100., 150.);
    polygon.emplace_back(0., 150.);
    const cv::Rect2d marks(10., 8., 77., 133.);
    const cv::Size grid(160, 224);
    const auto result = interiorCrop(polygon, .2, grid, {}, &marks);
    require(result.grid == grid && result.precision.width < result.precision.height &&
                result.rectangle.area() > 14550 && (result.rectangle & marks) == marks,
            "dense torn edge lost protected content");
    require(std::abs(result.filled_area - 14877.) < .001, "torn sheet area");
    checkContained(polygon, result.rectangle, .2);
}

void crossedFill() {
    const Polygon overlapping{{0, 0},  {6, 0},  {6, 6}, {0, 6}, {0, 0}, {4, 0},
                              {10, 0}, {10, 6}, {4, 6}, {4, 0}, {0, 0}};
    for (const double guard : {0., .25}) {
        const auto result = interiorCrop(overlapping, guard, {100, 60});
        require(std::abs(result.filled_area - 48) < 1e-8 &&
                    std::abs(result.rectangle.area() - (4 - 2 * guard) * (6 - 2 * guard)) < 1e-8,
                "even-odd overlapping loops filled the excluded central strip");
        checkContained(overlapping, result.rectangle, guard);
    }
    for (const double scale : {1., 1e-5}) {
        const Polygon bowtie{{0, 0}, {10 * scale, 10 * scale}, {0, 10 * scale}, {10 * scale, 0}};
        for (const int rows : {100, 101}) {
            const auto result = interiorCrop(bowtie, 0, {100, rows});
            const double area = result.rectangle.area() / (scale * scale);
            require(std::abs(result.filled_area / (scale * scale) - 50.) < 1e-8,
                    "crossed polygon support area did not use even-odd fill");
            require(area <= 12.5 + 1e-8 && area > 12.1,
                    "crossing fill differs from the independent two-triangle area oracle");
            checkContained(bowtie, result.rectangle);
            const auto guarded = interiorCrop(bowtie, .1 * scale, {100, rows});
            checkContained(bowtie, guarded.rectangle, .1 * scale);
        }
    }
    const Polygon crossed_spur{{0, 0},    {10, 0},    {10, 4},  {9.98, 4.02}, {10.02, 4.02},
                               {9.98, 4}, {10, 4.04}, {10, 10}, {0, 10}};
    const auto result = interiorCrop(crossed_spur, 0, {100, 100});
    require(result.rectangle.area() > 98 && result.rectangle.area() < 100,
            "tiny crossed boundary spur discarded the useful page interior");
    checkContained(crossed_spur, result.rectangle);
    int checkpoints = 0;
    interiorCrop(crossed_spur, 0, {100, 100}, [&] { ++checkpoints; });
    for (const int stop : {5, checkpoints - 1}) {
        int calls = 0;
        bool cancelled = false;
        try {
            interiorCrop(crossed_spur, 0, {100, 100}, [&] {
                if (++calls == stop)
                    throw std::runtime_error("test cancellation");
            });
        } catch (const std::runtime_error &) {
            cancelled = true;
        }
        require(cancelled && calls == stop, "slab or row cancellation was not propagated");
    }
}

void protectedContent() {
    const Polygon stepped{{0, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 6}, {-3, 6}, {-3, 4}, {0, 4}};
    const cv::Rect2d required(-2.5, 4.5, 10., 1.);
    const auto ordinary = interiorCrop(stepped, 0, {260, 200});
    const auto selected = interiorCrop(stepped, 0, {260, 200}, {}, &required);
    require(ordinary.rectangle.x >= 0, "fixture did not select the larger page body");
    require(selected.rectangle.x <= required.x && selected.rectangle.y <= required.y &&
                selected.rectangle.br().x >= required.br().x &&
                selected.rectangle.br().y >= required.br().y,
            "protected text in the smaller connected region was discarded");
    require(selected.rectangle.area() < ordinary.rectangle.area(),
            "protected-content fixture did not trade blank paper for text");
    checkContained(stepped, selected.rectangle);
    const cv::Rect2d impossible(-2.5, 1., 10., 5.);
    require(interiorCrop(stepped, 0, {260, 200}, {}, &impossible).rectangle.empty(),
            "infeasible content box bridged exterior beside the page");
}

void architectureSelection() {
    struct Case {
        const char *name;
        Polygon polygon;
        double guard;
        cv::Size grid;
        cv::Rect2d expected;
    };
    const std::vector<Case> cases{
        {"guarded bowtie, even rows",
         {{0, 0}, {10, 10}, {0, 10}, {10, 0}},
         0.10000000000000001,
         {100, 100},
         {2.746, 0.10000000000000001, 4.5080000000000009, 2.3520000000000003}},
        {"guarded bowtie, odd rows",
         {{0, 0}, {10, 10}, {0, 10}, {10, 0}},
         0.10000000000000001,
         {100, 101},
         {2.6287128712871288, 7.5712871287128714, 4.7425742574257432, 2.328712871287129}},
        {"negative near-crossing perturbation",
         {{0.0, 0.0}, {10.0, 9.999999999999996}, {0.0, 10.0}, {10.0, -3.552713678800501e-15}},
         0.0001,
         {128, 129},
         {2.5583883720930229, 7.4418116279069766, 4.8832232558139568, 2.4805705426356601}},
        {"positive near-crossing perturbation",
         {{0.0, 0.0}, {10.0, 10.000000000000004}, {0.0, 10.0}, {10.0, 3.552713678800501e-15}},
         0.0001,
         {128, 129},
         {2.5583883720930207, 7.4418116279069801, 4.8832232558139577, 2.4805705426356601}},
        {"tiny guarded near-crossing",
         {{0.0, 0.0}, {0.0001, 0.0001}, {0.0, 0.0001}, {0.0001, -2.2204460492503133e-21}},
         1e-09,
         {128, 129},
         {2.4808705426356608e-05, 7.5193294573643401e-05, 5.0382589147286789e-05,
          2.4805705426356588e-05}},
        {"tiny unguarded near-crossing",
         {{0.0, 0.0},
          {0.0001, 9.999999940395356e-05},
          {0.0, 0.0001},
          {0.0001, -5.960464477539063e-13}},
         0.0,
         {128, 128},
         {2.578125e-05, 7.4218749846331782e-05, 4.8437500288709999e-05, 2.5000000149011613e-05}},
        {"near-coincident edge",
         {{0, -0.20000000000000001},
          {0.50765000000000005, -0.20000000000000001},
          {0.50765361296433709, -0.10608449852736378},
          {0.50764711846501198, -0.10690121446109853},
          {0.50765395478266873, -0.10604151315405455},
          {0.50766, 0.10000000000000001},
          {0, 0.10000000000000001}},
         0,
         {1536, 1536},
         {0, -0.20000000000000001, 0.50764711846501198, 0.30000000000000004}}};
    for (const auto &sample : cases) {
        const auto result = interiorCrop(sample.polygon, sample.guard, sample.grid);
        require(result.rectangle == sample.expected, sample.name);
        checkContained(sample.polygon, result.rectangle, sample.guard);
    }
}
} // namespace

int main() {
    try {
        basicGeometry();
        exhaustiveOracle();
        scaleAndComplexity();
        rippledEdge();
        crossedFill();
        architectureSelection();
        protectedContent();
        std::cout << "interior crop geometry checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
