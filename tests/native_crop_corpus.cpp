#include "dewarper/pipeline.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using namespace dewarper;
using json = nlohmann::json;

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: native-crop-corpus INPUT OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {
        const fs::path source = fs::u8path(argv[1]), folder = fs::u8path(argv[2]);
        fs::create_directories(folder);
        const auto document = openDocument(source);
        RenderOptions options;
        options.width = 1800;
        json summary = {{"source", source.u8string()},
                        {"page_count", document.pages.size()},
                        {"uncropped", json::array()},
                        {"variants", json::object()}};
        for (std::size_t i = 0; i < document.pages.size(); ++i) {
            const auto canvas = planCanvas(document, i, options);
            summary["uncropped"].push_back({{"size", {canvas.size.width, canvas.size.height}},
                                            {"pixels_per_unit", canvas.ppu},
                                            {"vertical_pixels_per_unit", canvas.yppu}});
        }
        for (const auto *mode : {"tight", "loose", "content", "content-plus"}) {
            options.crop = std::string(mode) == "content-plus" ? "content" : mode;
            options.extra_crop_margin = std::string(mode) == "content-plus" ? 17 : 0;
            const auto destination = folder / mode;
            fs::create_directories(destination);
            try {
                exportDocument(document, destination / "corrected.tif", options, destination);
                summary["variants"][mode] = {{"status", "rendered"}};
            } catch (const std::exception &error) {
                summary["variants"][mode] = {{"status", "error"}, {"error", error.what()}};
            }
        }
        std::ofstream(folder / "summary.json") << summary.dump(2) << '\n';
        std::cout << summary.dump() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
