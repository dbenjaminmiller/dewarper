#pragma once
#include "pipeline_internal.hpp"
#include "dewarper/layer_separation.hpp"
#include "cache_memory.hpp"
#include "cache_version.hpp"
#include "paper_synthesis.hpp"
#include "interior_crop.hpp"
#include "crop_evidence.hpp"
#include <algorithm>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <vector>

namespace dewarper::detail {
struct RenderIdentity {
    std::string geometry;
    nlohmann::json assessment;
    std::vector<nlohmann::json> diagnostics;
    bool operator==(const RenderIdentity &other) const {
        return geometry == other.geometry && assessment == other.assessment &&
               diagnostics == other.diagnostics;
    }
};
RenderIdentity renderIdentity(const Document &document, std::size_t page);
struct PreparedContentCrop {
    PrintedContent content;
    std::optional<ContentCropGeometry> geometry;
};
struct ClassicMarks {
    bool dark_ink = true;
    int components = 0;
    std::vector<cv::Rect> boxes;
};
struct PlannedCanvas {
    std::string key;
    bool page_found = true;
    std::optional<Canvas> canvas;
    std::shared_ptr<const std::vector<std::uint8_t>> kept;
    bool asked = false;
    std::size_t bytes = 0;
    std::uint64_t used = 0;
};
struct PreparedRenderPage {
    std::string identity;
    std::shared_ptr<CacheResidency> residency;
    std::shared_ptr<const PageProjection> projection;
    std::size_t projection_bytes = 0;
    std::mutex mutex;
    std::shared_ptr<const CanvasGeometry> canvas_geometry;
    std::shared_ptr<const PaperOutline> paper;
    std::shared_ptr<const bool> bilevel_source;
    std::shared_ptr<const std::vector<StaffTrace>> unfitted_staves;
    std::shared_ptr<const std::optional<PaperOutline>> custom_crop_paper;
    std::shared_ptr<const PreparedContentCrop> content;
    std::array<std::shared_ptr<const PreparedContentCrop>, 2> layer_content;
    std::shared_ptr<const ClassicMarks> layer_classic_marks;
    std::shared_ptr<const PhysicalCropGeometry> physical_geometry, layer_physical_geometry,
        layer_tight_geometry;
    std::shared_ptr<const InteriorCrop> interior_crop, classic_interior_crop;
    std::shared_ptr<PaperSynthesisCache> paper_synthesis = std::make_shared<PaperSynthesisCache>();
    std::shared_ptr<const cv::Mat> page_mask, custom_page_mask, layer_page_mask, full_page_mask;
    std::shared_ptr<const cv::Mat> layer_page_mask_within_paper;
    std::vector<std::pair<cv::Mat, cv::Vec3b>> paper_colours;
    std::shared_ptr<const LayerMeasurements> layers;
    std::shared_ptr<const PreparedEvidence> page_evidence, content_evidence;
    bool layers_computing = false;
    std::condition_variable layers_ready;
    std::vector<const void *> computing;
    std::condition_variable computed;
    std::vector<PlannedCanvas> plans;
    std::uint64_t plans_used = 0;
};
std::shared_ptr<PreparedRenderPage> preparedPage(DocumentRenderCache &cache,
                                                 const Document &document, std::size_t page,
                                                 const PipelineCallbacks &callbacks = {});
void updateRenderMemory(PreparedRenderPage &page);
std::shared_ptr<const LayerMeasurements>
cachedLayers(PreparedRenderPage &page, const PipelineCallbacks &callbacks,
             const std::function<LayerMeasurements()> &compute);
cv::Vec3b cachedPaperColour(PreparedRenderPage &page, const cv::Mat &mask,
                            const std::function<cv::Vec3b()> &compute);
RenderOptions planInputs(RenderOptions options);
std::string planKey(const Document &document, std::size_t page, const RenderOptions &options);
std::optional<Canvas> cachedPlan(PreparedRenderPage &page, const std::string &key, bool asked,
                                 const std::function<std::optional<Canvas>()> &plan);
inline bool slotComputing(const PreparedRenderPage &page, const void *slot) {
    return std::find(page.computing.begin(), page.computing.end(), slot) != page.computing.end();
}
template <class T, class Compute>
std::shared_ptr<const T> computeSlot(PreparedRenderPage &page, std::shared_ptr<const T> &slot,
                                     Compute &compute) {
    const auto unmark = [&] {
        page.computing.erase(std::find(page.computing.begin(), page.computing.end(), &slot));
    };
    std::shared_ptr<const T> value;
    try {
        value = std::make_shared<const T>(compute());
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(page.mutex);
            unmark();
        }
        page.computed.notify_all();
        throw;
    }
    {
        std::lock_guard<std::mutex> lock(page.mutex);
        if (!slot)
            slot = std::move(value);
        value = slot;
        unmark();
        updateRenderMemory(page);
    }
    page.computed.notify_all();
    CacheMemory::instance().trim(page.residency.get());
    return value;
}
template <class T, class Compute>
std::shared_ptr<const T> cachedMeasurement(PreparedRenderPage &page, std::shared_ptr<const T> &slot,
                                           Compute compute,
                                           const PipelineCallbacks &callbacks = {}) {
    {
        std::unique_lock<std::mutex> lock(page.mutex);
        while (!slot && slotComputing(page, &slot)) {
            page.computed.wait_for(lock, std::chrono::milliseconds(20));
            if (!slot && callbacks.cancelled) {
                lock.unlock();
                checkCancelled(callbacks);
                lock.lock();
            }
        }
        if (slot)
            return slot;
        page.computing.push_back(&slot);
    }
    return computeSlot(page, slot, compute);
}
template <class T, class Compute>
void prefetchMeasurement(PreparedRenderPage &page, std::shared_ptr<const T> &slot,
                         Compute compute) {
    {
        std::lock_guard<std::mutex> lock(page.mutex);
        if (slot || slotComputing(page, &slot))
            return;
        page.computing.push_back(&slot);
    }
    try {
        (void)computeSlot(page, slot, compute);
    } catch (...) {
    }
}
} // namespace dewarper::detail
