#include "crop_models.hpp"
#include "model_runtime.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <climits>

namespace dewarper::detail::models {
namespace {
constexpr double kMean[3] = {.485, .456, .406};
constexpr double kDeviation[3] = {.229, .224, .225};

cv::Mat imageNetTensor(const cv::Mat &bgr, cv::Size size, bool swap_rb) {
    return imageTensor(bgr, size, cv::Scalar(255. * kMean[0], 255. * kMean[1], 255. * kMean[2]),
                       cv::Scalar(1. / (255. * kDeviation[0]), 1. / (255. * kDeviation[1]),
                                  1. / (255. * kDeviation[2])),
                       swap_rb);
}

double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace

bool PageCorners::complete() const {
    return std::all_of(corners.begin(), corners.end(),
                       [](const auto &corner) { return corner.has_value(); });
}

PageCorners cornersFromHeatmaps(const std::vector<cv::Mat> &heatmaps, cv::Size size,
                                double threshold) {
    PageCorners result;
    for (std::size_t k = 0; k < heatmaps.size() && k < 4; ++k) {
        cv::Mat predicted;
        cv::resize(heatmaps[k], predicted, size, 0, 0, cv::INTER_LINEAR);
        double peak = 0.;
        cv::minMaxLoc(predicted, nullptr, &peak);
        result.peaks[k] = peak;
        cv::Mat kept;
        cv::threshold(predicted, kept, threshold, 0., cv::THRESH_TOZERO);
        cv::Mat bytes;
        kept.convertTo(bytes, CV_8U, 255.);
        double most = 0.;
        cv::minMaxLoc(bytes, nullptr, &most);
        if (most <= 0.)
            continue;
        cv::Mat binary;
        cv::threshold(bytes, binary, 0., 255., cv::THRESH_BINARY | cv::THRESH_OTSU);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        const std::vector<cv::Point> *largest = nullptr;
        double largest_area = 0.;
        int blobs = 0;
        for (const auto &contour : contours) {
            const double area = cv::contourArea(contour);
            if (!(area > 0.))
                continue;
            ++blobs;
            if (area > largest_area) {
                largest_area = area;
                largest = &contour;
            }
        }
        result.blobs[k] = blobs;
        if (!largest)
            continue;
        const auto moments = cv::moments(*largest);
        result.corners[k] = cv::Point2d(moments.m10 / moments.m00, moments.m01 / moments.m00);
        result.areas[k] = largest_area / (double(size.width) * size.height);
    }
    return result;
}

std::vector<TextLine> textLinesFromProbability(const cv::Mat &probability, cv::Size size) {
    std::vector<TextLine> lines;
    if (probability.empty())
        return lines;
    const double sx = double(size.width) / probability.cols,
                 sy = double(size.height) / probability.rows;
    const cv::Mat bitmap = probability > .3f;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    const std::size_t count = std::min<std::size_t>(contours.size(), 1000);
    for (std::size_t i = 0; i < count; ++i) {
        const auto &contour = contours[i];
        if (contour.size() < 4)
            continue;
        const cv::RotatedRect rectangle = cv::minAreaRect(contour);
        const double width = rectangle.size.width, height = rectangle.size.height;
        if (std::min(width, height) < 3.)
            continue;
        const cv::Rect box = cv::boundingRect(contour);
        cv::Mat inside = cv::Mat::zeros(box.size(), CV_8U);
        cv::drawContours(inside, std::vector<std::vector<cv::Point>>{contour}, -1, 255, cv::FILLED,
                         cv::LINE_8, cv::noArray(), INT_MAX, -box.tl());
        const double score = cv::mean(probability(box), inside)[0];
        if (score < .6)
            continue;
        const double grow = width * height * 1.5 / (2. * (width + height));
        const cv::RotatedRect grown(rectangle.center,
                                    cv::Size2f(float(width + 2. * grow), float(height + 2. * grow)),
                                    rectangle.angle);
        if (std::min(grown.size.width, grown.size.height) < 5.f)
            continue;
        cv::Point2f corners[4];
        grown.points(corners);
        TextLine line;
        for (const auto &corner : corners)
            line.polygon.emplace_back(float(corner.x * sx), float(corner.y * sy));
        line.score = float(score);
        lines.push_back(std::move(line));
    }
    return lines;
}

cv::Mat samMask(const cv::Mat &logits, cv::Size size) {
    cv::Mat up;
    cv::resize(logits, up, size, 0, 0, cv::INTER_LINEAR);
    return up > 0.f;
}

namespace {
constexpr const char *kDocAligner = "docaligner-lcnet100";
constexpr const char *kSamEncoder = "efficienttam-ti-encoder";
constexpr const char *kSamDecoder = "efficienttam-ti-decoder";
constexpr const char *kText = "ppocrv5-mobile-det";
Availability availability(const LoadedNetwork &loaded) {
    return {loaded.network != nullptr, loaded.network ? std::string() : loaded.error,
            loaded.wanted};
}
} // namespace

Availability docAlignerAvailability() { return availability(network(kDocAligner)); }
Availability samAvailability() {
    const auto encoder = availability(network(kSamEncoder));
    return encoder.available ? availability(network(kSamDecoder)) : encoder;
}
Availability textAvailability() { return availability(network(kText)); }
void prepareModels(bool text, const std::function<bool()> &stopping) {
    std::vector<const char *> names{kDocAligner, kSamEncoder, kSamDecoder};
    if (text)
        names.push_back(kText);
    for (const char *name : names) {
        if (stopping())
            return;
        if (const auto &loaded = network(name); loaded.network)
            loaded.network->openSessions();
    }
}

std::optional<PageCorners> pageCorners(const cv::Mat &bgr) {
    const auto &model = network(kDocAligner);
    if (!model.network || bgr.empty())
        return std::nullopt;
    const cv::Mat input =
        imageTensor(bgr, {256, 256}, cv::Scalar::all(0.), cv::Scalar::all(1. / 255.), false);
    cv::Mat heat;
    double seconds = 0.;
    try {
        const auto start = std::chrono::steady_clock::now();
        heat = model.network->run({{"img", input}}, {"heatmap"}).at(0);
        seconds = secondsSince(start);
    } catch (const std::exception &) {
        return std::nullopt;
    }
    if (heat.dims != 4 || heat.size[1] < 4)
        return std::nullopt;
    std::vector<cv::Mat> maps;
    for (int k = 0; k < 4; ++k)
        maps.push_back(tensorPlane(heat, k));
    auto corners = cornersFromHeatmaps(maps, bgr.size());
    corners.seconds = seconds;
    return corners;
}

std::shared_ptr<const SamImage> samEncode(const cv::Mat &bgr) {
    const auto &encoder = network(kSamEncoder);
    if (!encoder.network || !network(kSamDecoder).network || bgr.empty())
        return nullptr;
    const cv::Mat input = imageNetTensor(bgr, {1024, 1024}, true);
    auto image = std::make_shared<SamImage>();
    image->size = bgr.size();
    try {
        const auto start = std::chrono::steady_clock::now();
        image->features = encoder.network->run(
            {{"image", input}}, {"image_embed", "high_res_feats_0", "high_res_feats_1"});
        image->seconds = secondsSince(start);
    } catch (const std::exception &) {
        return nullptr;
    }
    return image;
}

std::optional<SamMasks> samDecode(const SamImage &image, const SamPrompt &prompt) {
    const auto &decoder = network(kSamDecoder);
    if (!decoder.network || image.features.size() != 3)
        return std::nullopt;
    const double sx = 1024. / image.size.width, sy = 1024. / image.size.height;
    std::vector<cv::Point2f> points;
    std::vector<float> labels;
    for (std::size_t i = 0; i < prompt.points.size(); ++i) {
        points.emplace_back(float(prompt.points[i].x * sx), float(prompt.points[i].y * sy));
        labels.push_back(float(i < prompt.labels.size() ? prompt.labels[i] : 1));
    }
    if (prompt.box) {
        points.emplace_back(float(prompt.box->x * sx), float(prompt.box->y * sy));
        labels.push_back(2.f);
        points.emplace_back(float(prompt.box->br().x * sx), float(prompt.box->br().y * sy));
        labels.push_back(3.f);
    }
    if (points.empty())
        return std::nullopt;
    const int count = static_cast<int>(points.size());
    const int coords_shape[] = {1, count, 2}, labels_shape[] = {1, count},
              mask_shape[] = {1, 1, 256, 256}, flag_shape[] = {1};
    cv::Mat coords(3, coords_shape, CV_32F), label_tensor(2, labels_shape, CV_32F);
    for (int i = 0; i < count; ++i) {
        coords.ptr<float>(0, i)[0] = points[static_cast<std::size_t>(i)].x;
        coords.ptr<float>(0, i)[1] = points[static_cast<std::size_t>(i)].y;
        label_tensor.ptr<float>(0)[i] = labels[static_cast<std::size_t>(i)];
    }
    SamMasks result;
    std::vector<cv::Mat> outputs;
    try {
        const auto start = std::chrono::steady_clock::now();
        outputs = decoder.network->run({{"image_embed", image.features[0]},
                                        {"high_res_feats_0", image.features[1]},
                                        {"high_res_feats_1", image.features[2]},
                                        {"point_coords", coords},
                                        {"point_labels", label_tensor},
                                        {"mask_input", cv::Mat::zeros(4, mask_shape, CV_32F)},
                                        {"has_mask_input", cv::Mat::zeros(1, flag_shape, CV_32F)}},
                                       {"masks", "iou_predictions"});
        result.seconds = secondsSince(start);
    } catch (const std::exception &) {
        return std::nullopt;
    }
    if (outputs.size() != 2 || outputs[0].dims != 4)
        return std::nullopt;
    const cv::Mat &masks = outputs[0];
    const cv::Mat scores = outputs[1].reshape(1, 1);
    for (int k = 0; k < masks.size[1] && k < static_cast<int>(scores.total()); ++k) {
        result.logits.push_back(tensorPlane(masks, k).clone());
        result.scores.push_back(scores.ptr<float>(0)[k]);
    }
    if (result.scores.empty())
        return std::nullopt;
    return result;
}

std::optional<TextLines> textLines(const cv::Mat &bgr, int long_side) {
    const auto &model = network(kText);
    if (!model.network || bgr.empty() || long_side < 32)
        return std::nullopt;
    const double scale = double(long_side) / std::max(bgr.cols, bgr.rows);
    const cv::Size input(std::max(32, cvRound(bgr.cols * scale / 32.) * 32),
                         std::max(32, cvRound(bgr.rows * scale / 32.) * 32));
    const cv::Mat tensor = imageNetTensor(bgr, input, false);
    TextLines result;
    result.input = input;
    cv::Mat out;
    try {
        const auto start = std::chrono::steady_clock::now();
        out = model.network->run({{"x", tensor}}).at(0);
        result.seconds = secondsSince(start);
    } catch (const std::exception &) {
        return std::nullopt;
    }
    if (out.dims != 4)
        return std::nullopt;
    result.probability = tensorPlane(out, 0).clone();
    result.lines = textLinesFromProbability(result.probability, bgr.size());
    return result;
}
} // namespace dewarper::detail::models
