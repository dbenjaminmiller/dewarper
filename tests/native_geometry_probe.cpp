#include "dewarper/page_geometry.hpp"
#include <opencv2/calib3d.hpp>
#include <fstream>
#include <iostream>
#include <limits>
using namespace dewarper;
using json = nlohmann::json;
cv::Point2d point(const json &p) { return {p[0].get<double>(), p[1].get<double>()}; }
std::vector<cv::Point2d> points(const json &a) {
    std::vector<cv::Point2d> p;
    for (auto &x : a)
        p.push_back(point(x));
    return p;
}
int main(int argc, char **argv) {
    try {
        std::ifstream input(argv[1]);
        json j;
        input >> j;
        PageModel m;
        if (j.contains("staves")) {
            std::vector<StaffTrace> staves;
            for (auto s : j["staves"]) {
                StaffTrace t;
                t.x = s["x"].get<std::vector<double>>();
                for (auto r : s["y"]) {
                    std::array<double, 5> row;
                    for (int k = 0; k < 5; ++k)
                        row[k] = r[k].is_null() ? std::numeric_limits<double>::quiet_NaN()
                                                : r[k].get<double>();
                    t.y.push_back(row);
                }
                if (!s["left"].is_null())
                    t.left = point(s["left"]);
                if (!s["right"].is_null())
                    t.right = point(s["right"]);
                staves.push_back(t);
            }
            m = fitPage(staves, cv::Size(j["shape"][1], j["shape"][0]));
            if (j.contains("vertical_rules")) {
                std::vector<std::vector<cv::Point2d>> rules;
                for (auto r : j["vertical_rules"])
                    rules.push_back(points(r));
                m = refinePageWithRules(m, staves, rules, cv::Size(j["shape"][1], j["shape"][0]),
                                        true);
            }
        } else {
            auto p = j["model"];
            cv::Vec3d rv(p["camera_rotation"][0], p["camera_rotation"][1], p["camera_rotation"][2]);
            cv::Matx33d r;
            cv::Rodrigues(rv, r);
            m = PageModel(r,
                          cv::Vec3d(p["camera_translation"][0], p["camera_translation"][1],
                                    p["camera_translation"][2]),
                          p["focal_px"], point(p["principal"]), p["curvature"], p["skew"],
                          j.value("pixel_scale", 1000.));
            m.bend_rate = p.value("bend_rate", 0.);
            m.radial = p.value("radial_distortion", 0.);
            m.axis_tilt = p.value("axis_tilt", 0.);
            m.aspect = p.value("camera_aspect", 1.);
            m.camera_skew = p.value("camera_skew", 0.);
            m.twist = p.value("twist", 0.);
            m.taper = p.value("taper", 0.);
            if (p.contains("height_grid")) {
                auto g = p["height_grid"];
                m.height_grid = cv::Mat(g.size(), g[0].size(), CV_64F);
                for (int y = 0; y < m.height_grid.rows; ++y)
                    for (int x = 0; x < m.height_grid.cols; ++x)
                        m.height_grid.at<double>(y, x) = g[y][x];
                m.height_bounds = p["height_bounds"].get<std::array<double, 4>>();
            }
            if (p.contains("offset_grid")) {
                auto g = p["offset_grid"];
                m.offset_grid = cv::Mat(g.size(), g[0].size(), CV_64FC2);
                for (int y = 0; y < m.offset_grid.rows; ++y)
                    for (int x = 0; x < m.offset_grid.cols; ++x)
                        m.offset_grid.at<cv::Vec2d>(y, x) = {g[y][x][0], g[y][x][1]};
            }
            m.rebuild();
        }
        auto probes = points(j["probe"]);
        json out = {{"model", m.diagnostics},
                    {"pixel_scale", m.pixel_scale},
                    {"music_bounds", m.music_bounds},
                    {"inverse", json::array()},
                    {"roundtrip", json::array()}};
        for (auto p : probes) {
            auto f = m.inverse(p), r = m.forward(f);
            out["inverse"].push_back({f.x, f.y});
            out["roundtrip"].push_back({r.x, r.y});
        }
        std::cout << out.dump() << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
