#pragma once
#include "pipeline_internal.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace dewarper::detail {
enum class CropSide { Left = 0, Top = 1, Right = 2, Bottom = 3 };
constexpr std::array<CropSide, 4> kCropSides{CropSide::Left, CropSide::Top, CropSide::Right,
                                             CropSide::Bottom};
const char *sideName(CropSide side);
inline bool horizontalSide(CropSide side) {
    return side == CropSide::Top || side == CropSide::Bottom;
}
inline bool lowSide(CropSide side) { return side == CropSide::Left || side == CropSide::Top; }

struct FlatGrid {
    cv::Point2d origin;
    double ppu = 1.;
    cv::Size size;
    cv::Point2d flat(cv::Point2d pixel) const { return origin + pixel * (1. / ppu); }
    cv::Point2d pixel(cv::Point2d point) const { return (point - origin) * ppu; }
    cv::Rect2d region() const { return {origin.x, origin.y, size.width / ppu, size.height / ppu}; }
};

struct EvidenceView {
    FlatGrid grid;
    cv::Mat bgr;
    cv::Mat photo;
    cv::Rect engines_box;
    cv::Mat closed, marks;
};
constexpr double kViewScale = .3;
EvidenceView renderEvidenceView(const Document &document, const PageProjection &projection,
                                const CanvasGeometry &geometry, const cv::Rect2d &region,
                                const cv::Rect2d &engines_box,
                                const PipelineCallbacks &callbacks = {}, double scale = kViewScale);
cv::Mat maskOnGrid(const cv::Mat &analysis_mask, const PageProjection &projection,
                   const FlatGrid &grid);
cv::Mat polygonOnGrid(const std::vector<cv::Point2d> &flat, const FlatGrid &grid);

std::vector<float> sideProfile(const cv::Mat &mask, CropSide side);

struct SideEvidence {
    CropSide side = CropSide::Left;
    std::vector<float> profile;
    double confidence = 0.;
    std::string reason;
};
struct RegionEvidence {
    std::string kind;
    cv::Mat mask;
    std::vector<std::vector<cv::Point2f>> shapes;
    std::vector<float> scores;
    double confidence = 0.;
    std::string reason;
};
struct Evidence {
    std::string source;
    bool available = false;
    std::string unavailable;
    std::vector<SideEvidence> sides;
    std::vector<RegionEvidence> regions;
    nlohmann::json report = nlohmann::json::object();
    double seconds = 0.;
    const RegionEvidence *region(const std::string &kind) const;
    const SideEvidence *side(CropSide side) const;
};

struct EvidenceRequest {
    const EvidenceView &view;
    const std::vector<Evidence> &earlier;
    PipelineCallbacks callbacks;
};
class EvidenceSource {
  public:
    virtual ~EvidenceSource() = default;
    virtual std::string name() const = 0;
    virtual std::vector<std::string> reads() const { return {}; }
    virtual Evidence gather(const EvidenceRequest &request) const = 0;
};
std::vector<std::unique_ptr<EvidenceSource>> pageEvidenceSources(bool surface);
std::vector<std::unique_ptr<EvidenceSource>> contentEvidenceSources();
bool pageModelsAvailable();
bool contentModelsAvailable();
std::optional<Message> unloadedCropModels();

std::vector<Evidence> gatherEvidence(const std::vector<std::unique_ptr<EvidenceSource>> &sources,
                                     const EvidenceView &view,
                                     const PipelineCallbacks &callbacks = {},
                                     const std::vector<Evidence> &earlier = {});
Evidence outlineEvidence(const std::string &source, const std::vector<cv::Point2d> &flat,
                         const FlatGrid &grid, double confidence, const std::string &reason);
nlohmann::json evidenceReport(const Evidence &evidence);

struct PreparedEvidence {
    EvidenceView view;
    std::vector<Evidence> evidence;
    cv::Mat beyond_folds;
    double seconds = 0.;
};
std::size_t evidenceBytes(const PreparedEvidence &prepared);
} // namespace dewarper::detail
