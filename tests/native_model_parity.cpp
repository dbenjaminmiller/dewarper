#include "../src/crop_models.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>

using namespace dewarper::detail;
using json = nlohmann::json;

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "usage: native-model-parity docaligner|sam|text IMAGE [...]\n";
        return 2;
    }
    const std::string what = argv[1];
    const cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "cannot read " << argv[2] << '\n';
        return 2;
    }
    json out = {{"model", what}, {"size", {image.cols, image.rows}}};
    if (what == "docaligner") {
        const auto corners = models::pageCorners(image);
        if (!corners) {
            std::cerr << "DocAligner unavailable: " << models::docAlignerAvailability().because
                      << '\n';
            return 1;
        }
        json points = json::array();
        for (const auto &corner : corners->corners)
            points.push_back(corner ? json::array({corner->x, corner->y}) : json(nullptr));
        out["corners"] = points;
        out["peaks"] = corners->peaks;
        out["seconds"] = corners->seconds;
    } else if (what == "sam" && argc == 8) {
        const auto encoded = models::samEncode(image);
        if (!encoded) {
            std::cerr << "SAM 2 unavailable: " << models::samAvailability().because << '\n';
            return 1;
        }
        models::SamPrompt prompt;
        const float x0 = std::stof(argv[3]), y0 = std::stof(argv[4]), x1 = std::stof(argv[5]),
                    y1 = std::stof(argv[6]);
        prompt.box = cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
        const auto masks = models::samDecode(*encoded, prompt);
        if (!masks) {
            std::cerr << "SAM 2's decoder failed\n";
            return 1;
        }
        std::size_t best = 0;
        for (std::size_t k = 1; k < masks->scores.size(); ++k)
            if (masks->scores[k] > masks->scores[best])
                best = k;
        cv::imwrite(argv[7], models::samMask(masks->logits[best], image.size()));
        out["scores"] = masks->scores;
        out["picked"] = best;
        out["encode_seconds"] = encoded->seconds;
        out["decode_seconds"] = masks->seconds;
    } else if (what == "text" && argc == 4) {
        const auto lines = models::textLines(image, std::stoi(argv[3]));
        if (!lines) {
            std::cerr << "the text detection is unavailable: " << models::textAvailability().because
                      << '\n';
            return 1;
        }
        json boxes = json::array();
        for (const auto &line : lines->lines) {
            json points = json::array();
            for (const auto &point : line.polygon)
                points.push_back({point.x, point.y});
            boxes.push_back({{"pts", points}, {"score", line.score}});
        }
        out["boxes"] = boxes;
        out["input"] = {lines->input.width, lines->input.height};
        out["seconds"] = lines->seconds;
    } else {
        std::cerr << "unknown or incomplete request\n";
        return 2;
    }
    std::cout << out.dump() << '\n';
    return 0;
}
