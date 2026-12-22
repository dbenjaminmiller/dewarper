#pragma once
#include "dewarper/orientation.hpp"
#include "dewarper/page_geometry.hpp"
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dewarper {
struct InsufficientDocumentGeometry : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct DocumentReferenceLine {
    std::string name;
    int orientation = 0; // 0 vertical, 1 horizontal
    std::vector<cv::Point2d> points;
};
struct DocumentEvidence {
    std::vector<std::vector<cv::Point2d>> text_baselines;
    std::map<std::string, std::vector<cv::Point2d>> page_edges;
    std::map<std::string, std::vector<cv::Point2d>> physical_page_edges;
    std::string reference_boundary;
    std::vector<DocumentReferenceLine> reference_lines;
    nlohmann::json toJson() const;
};
using DocumentFit = std::pair<PageModel, DocumentEvidence>;
DocumentFit fitDocument(const cv::Mat &gray, std::optional<bool> crinkled = std::nullopt,
                        const FitCheckpoint &checkpoint = {},
                        TextScript script = TextScript::Latin);
DocumentFit fitDocumentRegion(const cv::Mat &gray, const cv::Rect &region,
                              std::optional<bool> crinkled = std::nullopt,
                              const FitCheckpoint &checkpoint = {},
                              TextScript script = TextScript::Latin);
using DocumentRegionFallback = std::function<PageModel(const cv::Rect &)>;
std::vector<DocumentFit> fitDocumentPages(const cv::Mat &gray,
                                          std::optional<int> page_count = std::nullopt,
                                          std::optional<bool> crinkled = std::nullopt,
                                          const FitCheckpoint &checkpoint = {},
                                          const DocumentRegionFallback &fallback = {},
                                          TextScript script = TextScript::Latin);
std::vector<std::vector<cv::Point2d>> detectTextRows(const cv::Mat &gray);
struct NonMusicLine {
    enum class Kind { text, rule, frame, paper_edge };
    Kind kind = Kind::text;
    bool vertical = false;
    bool level = true;
    double weight = 1.;
    std::vector<cv::Point2d> points;
};
std::vector<NonMusicLine> detectNonMusicLines(const cv::Mat &gray,
                                              const std::function<bool(cv::Point2d)> &in_music = {},
                                              bool include_rules = true);
struct NonMusicFlatness {
    double bow = 0., lean = 0.;
    double support = 0.;
    std::size_t lines = 0;
    double departure() const { return bow + lean; }
};
NonMusicFlatness nonMusicFlatness(const PageModel &model, const std::vector<NonMusicLine> &lines,
                                  cv::Size image_size);
nlohmann::json assessContent(const cv::Mat &gray);
} // namespace dewarper
