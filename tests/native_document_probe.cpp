#include "dewarper/document_detection.hpp"
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>
using nlohmann::json;
using namespace dewarper;
namespace {
json points(const std::vector<cv::Point2d> &values) {
    json result = json::array();
    for (auto p : values)
        result.push_back({p.x, p.y});
    return result;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::runtime_error("usage: dewarper-document-probe image request.json");
        const auto gray = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
        std::ifstream input(argv[2]);
        json request;
        input >> request;
        json result = {{"assessment", assessContent(gray)}};
        if (request.value("fit", false)) {
            std::optional<int> count;
            std::optional<bool> crinkled;
            if (request.contains("page_count") && !request["page_count"].is_null())
                count = request["page_count"].get<int>();
            if (request.contains("crinkled") && !request["crinkled"].is_null())
                crinkled = request["crinkled"].get<bool>();
            std::vector<cv::Point2d> observed;
            for (const auto &p : request.value("points", json::array()))
                observed.emplace_back(p[0].get<double>(), p[1].get<double>());
            result["pages"] = json::array();
            const auto script = namedScript(request.value("script", std::string("latin")));
            if (!script)
                throw std::runtime_error("unknown script in the request");
            for (auto &[model, evidence] :
                 fitDocumentPages(gray, count, crinkled, {}, {}, *script)) {
                auto flat = model.inverse(observed);
                auto base = model;
                base.height_grid.release();
                base.offset_grid.release();
                base.height_bounds.reset();
                base.rebuild();
                json edge_coordinates = json::object(), base_edge_coordinates = json::object();
                for (const auto &[side, observations] : evidence.page_edges) {
                    edge_coordinates[side] = points(model.inverse(observations));
                    base_edge_coordinates[side] = points(base.inverse(observations));
                }
                result["pages"].push_back({{"diagnostics", model.diagnostics},
                                           {"evidence", evidence.toJson()},
                                           {"pixel_scale", model.pixel_scale},
                                           {"music_bounds", model.music_bounds},
                                           {"flat_points", points(flat)},
                                           {"roundtrip_points", points(model.forward(flat))},
                                           {"base_flat_points", points(base.inverse(observed))},
                                           {"edge_coordinates", edge_coordinates},
                                           {"base_edge_coordinates", base_edge_coordinates},
                                           {"has_relief", !model.height_grid.empty()}});
            }
        }
        std::cout << result.dump() << '\n';
    } catch (const InsufficientDocumentGeometry &e) {
        std::cerr << json({{"insufficient_geometry", e.what()}}).dump() << '\n';
        return 3;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
