#include "render_cache.hpp"
#include "cache_digest.hpp"
#include "model_runtime.hpp"
#include "source_stamp.hpp"
#include "dewarper/page_folds.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <list>
#include <type_traits>
#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace dewarper::detail {
const char *renderCacheVersion() { return DEWARPER_RENDER_CACHE_VERSION; }
const char *backendValidationVersion() { return DEWARPER_BACKEND_VALIDATION_VERSION; }

const std::vector<std::string_view> &compatibleRenderCacheVersions() {
    static const std::vector<std::string_view> versions = {
#if DEWARPER_PREVIEW_LEGACY_COMPATIBLE
        "da1969af81bc86763123efa8a106872049aa40ab01feb50208ce1cbaf44516b0",
        "1d0a24a73b00596a404eaf951dafecaed99b85093805c8f64b415e5c07320682",
        "91a5889b56d8b6b5f22da15aa178a3ca461bc8eb99f2514017579a11524be489",
#endif
    };
    return versions;
}

struct DocumentRenderCache {
    std::mutex mutex;
    cv::Mat source, analysis;
    std::list<std::shared_ptr<PreparedRenderPage>> pages;
    cv::Mat folds_analysis;
    std::string folds_key;
    std::shared_ptr<const std::vector<PageFold>> folds;
};
std::shared_ptr<DocumentRenderCache> makeDocumentRenderCache() {
    return std::make_shared<DocumentRenderCache>();
}
void forgetRenderCacheRasters(DocumentRenderCache &cache) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.source = cv::Mat();
    cache.analysis = cv::Mat();
    cache.folds_analysis = cv::Mat();
}
namespace {
template <class T> void appendExact(std::string &key, const T &value) {
    static_assert(std::is_arithmetic_v<T>);
    key.append(reinterpret_cast<const char *>(&value), sizeof(value));
}
void appendGrid(std::string &key, const cv::Mat &grid) {
    appendExact(key, grid.rows);
    appendExact(key, grid.cols);
    appendExact(key, grid.type());
    for (int row = 0; row < grid.rows; ++row)
        key.append(reinterpret_cast<const char *>(grid.ptr(row)), grid.cols * grid.elemSize());
}
void appendModel(std::string &key, const PageModel &model) {
    for (const double value : model.rotation.val)
        appendExact(key, value);
    for (const double value : model.translation.val)
        appendExact(key, value);
    for (const double value :
         {model.focal, model.principal.x, model.principal.y, model.curvature, model.skew,
          model.pixel_scale, model.bend_rate, model.radial, model.aspect, model.camera_skew,
          model.twist, model.taper, model.axis_tilt, model.height_scale, model.sampling_floor})
        appendExact(key, value);
    for (const double value : model.music_bounds)
        appendExact(key, value);
    appendExact(key, model.height_bounds.has_value());
    if (model.height_bounds)
        for (const double value : *model.height_bounds)
            appendExact(key, value);
    appendGrid(key, model.height_grid);
    appendGrid(key, model.offset_grid);
}
bool sameRaster(const cv::Mat &a, const cv::Mat &b) {
    return a.data == b.data && a.size() == b.size() && a.type() == b.type() && a.step == b.step;
}
template <class Visit> void forEachMeasurement(PreparedRenderPage &page, Visit &&visit) {
    visit(page.canvas_geometry);
    visit(page.paper);
    visit(page.custom_crop_paper);
    visit(page.content);
    for (auto &content : page.layer_content)
        visit(content);
    visit(page.layer_classic_marks);
    visit(page.layers);
    visit(page.physical_geometry);
    visit(page.layer_physical_geometry);
    visit(page.layer_tight_geometry);
    visit(page.interior_crop);
    visit(page.classic_interior_crop);
    visit(page.page_evidence);
    visit(page.content_evidence);
    visit(page.unfitted_staves);
}
template <class Visit> void forEachMask(PreparedRenderPage &page, Visit &&visit) {
    for (auto *mask : {&page.page_mask, &page.custom_page_mask, &page.layer_page_mask,
                       &page.full_page_mask, &page.layer_page_mask_within_paper})
        visit(*mask);
}
std::size_t measurementBytes(const cv::Mat &mat) { return mat.total() * mat.elemSize(); }
std::size_t measurementBytes(const CanvasGeometry &) { return sizeof(CanvasGeometry); }
std::size_t measurementBytes(const PaperOutline &paper) {
    return measurementBytes(paper.observed_mask) +
           (paper.boundary.capacity() + paper.content_boundary.capacity()) * sizeof(cv::Point2d);
}
std::size_t measurementBytes(const std::optional<PaperOutline> &paper) {
    return paper ? measurementBytes(*paper) : 0;
}
std::size_t measurementBytes(const PreparedContentCrop &content) {
    return sizeof(PreparedContentCrop) + content.content.boundary.capacity() * sizeof(cv::Point2d);
}
std::size_t measurementBytes(const ClassicMarks &marks) {
    return sizeof(ClassicMarks) + marks.boxes.capacity() * sizeof(cv::Rect);
}
std::size_t measurementBytes(const LayerMeasurements &layers) {
    return measurementBytes(layers.labels) + measurementBytes(layers.printed) +
           measurementBytes(layers.handwriting) + measurementBytes(layers.ambiguous_print) +
           measurementBytes(layers.stamps) + measurementBytes(layers.confidence) +
           (layers.outline.capacity() + layers.tight_outline.capacity() +
            layers.crop_reference_outline.capacity()) *
               sizeof(cv::Point);
}
std::size_t measurementBytes(const PhysicalCropGeometry &geometry) {
    return sizeof(PhysicalCropGeometry) + geometry.flat.capacity() * sizeof(cv::Point2d);
}
std::size_t measurementBytes(const InteriorCrop &) { return sizeof(InteriorCrop); }
std::size_t measurementBytes(const std::vector<StaffTrace> &staves) {
    std::size_t bytes = staves.capacity() * sizeof(StaffTrace);
    for (const auto &staff : staves)
        bytes += staff.x.capacity() * sizeof(double) + staff.y.capacity() * sizeof(staff.y[0]);
    return bytes;
}
std::size_t measurementBytes(const PreparedEvidence &evidence) { return evidenceBytes(evidence); }
std::size_t jsonBytes(const nlohmann::json &value) {
    std::size_t bytes = sizeof(nlohmann::json);
    if (value.is_string())
        bytes += sizeof(std::string) + value.get_ref<const std::string &>().capacity();
    else if (value.is_array()) {
        const auto &array = value.get_ref<const nlohmann::json::array_t &>();
        bytes += sizeof(array) + (array.capacity() - array.size()) * sizeof(nlohmann::json);
        for (const auto &item : array)
            bytes += jsonBytes(item);
    } else if (value.is_object()) {
        const auto &object = value.get_ref<const nlohmann::json::object_t &>();
        bytes += sizeof(object);
        for (const auto &[key, item] : object)
            bytes += 4 * sizeof(void *) + sizeof(std::string) + key.capacity() + jsonBytes(item);
    }
    return bytes;
}
std::size_t projectionBytes(const PageProjection &projection) {
    std::size_t bytes = sizeof(PageProjection) + jsonBytes(projection.diagnostics);
    if (const auto spline = projection.edits().spline())
        bytes += (spline->sites.size() + spline->weights.size()) * sizeof(cv::Point2d);
    return bytes;
}
std::size_t planBytes(const Canvas &canvas) {
    std::size_t bytes = sizeof(Canvas) + jsonBytes(canvas.crop) +
                        canvas.crop_failure_code.capacity() +
                        canvas.warnings.capacity() * sizeof(Message);
    for (const auto &warning : canvas.warnings)
        bytes +=
            warning.english().capacity() + warning.text().capacity() + warning.subject().capacity();
    return bytes;
}

std::shared_ptr<const std::vector<std::uint8_t>> compactPlan(const Canvas &canvas) {
    using json = nlohmann::json;
    json warnings = json::array();
    for (const auto &warning : canvas.warnings) {
        auto restored = Message::fromEnglish(warning.english());
        if (!warning.subject().empty())
            restored = restored.about(warning.subject());
        if (restored != warning || restored.text() != warning.text())
            return nullptr;
        warnings.push_back({warning.english(), warning.subject()});
    }
    json mask;
    if (!canvas.page_mask.empty()) {
        if (canvas.page_mask.type() != CV_8UC1)
            return nullptr;
        std::vector<int> options{cv::IMWRITE_PNG_STRATEGY, cv::IMWRITE_PNG_STRATEGY_RLE};
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 12)
        options.insert(options.end(), {cv::IMWRITE_PNG_FILTER, cv::IMWRITE_PNG_FILTER_NONE});
#endif
        std::vector<std::uint8_t> png;
        if (!cv::imencode(".png", canvas.page_mask, png, options))
            return nullptr;
        mask = {{"size", {canvas.page_mask.cols, canvas.page_mask.rows}},
                {"png", json::binary(std::move(png))}};
    }
    const auto point = [](cv::Point2d value) { return json::array({value.x, value.y}); };
    const auto size = [](cv::Size value) { return json::array({value.width, value.height}); };
    const json kept = {
        {"origin", point(canvas.origin)},
        {"minimum", point(canvas.minimum)},
        {"maximum", point(canvas.maximum)},
        {"ppu", canvas.ppu},
        {"yppu", canvas.yppu},
        {"height_ratio", canvas.height_ratio},
        {"output_scale", canvas.output_scale},
        {"conservative_ppu", canvas.conservative_ppu},
        {"explicit_width", canvas.explicit_width},
        {"size", size(canvas.size)},
        {"crop", canvas.crop},
        {"warnings", std::move(warnings)},
        {"crop_failure_code", canvas.crop_failure_code},
        {"quarter_turns", canvas.quarter_turns},
        {"unrotated_size", size(canvas.unrotated_size)},
        {"page_mask", std::move(mask)},
        {"crop_footprint",
         canvas.crop_footprint
             ? json::array({canvas.crop_footprint->x, canvas.crop_footprint->y,
                            canvas.crop_footprint->width, canvas.crop_footprint->height})
             : json()}};
    return std::make_shared<const std::vector<std::uint8_t>>(json::to_cbor(kept));
}
std::shared_ptr<const std::vector<std::uint8_t>> keptPlan(const Canvas &canvas) {
    try {
        return compactPlan(canvas);
    } catch (const std::exception &) {
        return nullptr;
    }
}
Canvas restoredPlan(const std::vector<std::uint8_t> &kept) {
    const auto saved = nlohmann::json::from_cbor(kept);
    const auto point = [&](const char *key) {
        const auto &value = saved.at(key);
        return cv::Point2d(value.at(0).get<double>(), value.at(1).get<double>());
    };
    const auto size = [&](const nlohmann::json &value) {
        return cv::Size(value.at(0).get<int>(), value.at(1).get<int>());
    };
    Canvas canvas;
    canvas.origin = point("origin");
    canvas.minimum = point("minimum");
    canvas.maximum = point("maximum");
    canvas.ppu = saved.at("ppu").get<double>();
    canvas.yppu = saved.at("yppu").get<double>();
    canvas.height_ratio = saved.at("height_ratio").get<double>();
    canvas.output_scale = saved.at("output_scale").get<double>();
    canvas.conservative_ppu = saved.at("conservative_ppu").get<double>();
    canvas.explicit_width = saved.at("explicit_width").get<bool>();
    canvas.size = size(saved.at("size"));
    canvas.crop = saved.at("crop");
    for (const auto &warning : saved.at("warnings")) {
        auto message = Message::fromEnglish(warning.at(0).get<std::string>());
        const auto subject = warning.at(1).get<std::string>();
        canvas.warnings.push_back(subject.empty() ? message : message.about(subject));
    }
    canvas.crop_failure_code = saved.at("crop_failure_code").get<std::string>();
    canvas.quarter_turns = saved.at("quarter_turns").get<int>();
    canvas.unrotated_size = size(saved.at("unrotated_size"));
    if (const auto &mask = saved.at("page_mask"); !mask.is_null()) {
        const std::vector<std::uint8_t> &png = mask.at("png").get_binary();
        canvas.page_mask = cv::imdecode(png, cv::IMREAD_UNCHANGED);
        if (canvas.page_mask.type() != CV_8UC1 || canvas.page_mask.size() != size(mask.at("size")))
            throw std::runtime_error("a kept plan's page mask does not read back");
    }
    if (const auto &footprint = saved.at("crop_footprint"); !footprint.is_null())
        canvas.crop_footprint =
            cv::Rect2d(footprint.at(0).get<double>(), footprint.at(1).get<double>(),
                       footprint.at(2).get<double>(), footprint.at(3).get<double>());
    return canvas;
}

std::string renderGeometry(const Document &document, std::size_t page) {
    const auto &fit = document.pages.at(page);
    std::string key;
    appendExact(key, page);
    appendExact(key, document.analysis_scale);
    appendExact(key, document.pages.size());
    appendExact(key, document.image.automatic_quarter_turns);
    for (std::size_t other = 0; other < document.pages.size(); ++other)
        appendModel(key, pageSeenFrom(document, page, other).model);
    for (std::size_t other = 0; other < document.pages.size(); ++other) {
        const auto &candidate = pageSeenFrom(document, page, other);
        appendExact(key, candidate.staves.size());
        for (const auto &staff : candidate.staves) {
            appendExact(key, staff.confidence);
            appendExact(key, staff.x.size());
            for (double x : staff.x)
                appendExact(key, x);
            appendExact(key, staff.y.size());
            for (const auto &row : staff.y)
                for (double y : row)
                    appendExact(key, y);
            for (const auto &end : {staff.left, staff.right}) {
                appendExact(key, end.has_value());
                if (end) {
                    appendExact(key, end->x);
                    appendExact(key, end->y);
                }
            }
        }
    }
    appendExact(key, fit.controls.size());
    for (const auto &control : fit.controls) {
        appendExact(key, control.id);
        appendExact(key, control.anchor.x);
        appendExact(key, control.anchor.y);
        appendExact(key, control.position.x);
        appendExact(key, control.position.y);
        appendExact(key, control.edited);
        appendExact(key, control.marker);
        appendExact(key, control.local);
        appendExact(key, control.rectangle_side);
        appendExact(key, control.music_corner);
        appendExact(key, control.guide_id);
        appendExact(key, control.guide_axis);
    }
    appendExact(key, fit.keystone.has_value());
    if (fit.keystone)
        for (const auto &corner : *fit.keystone) {
            appendExact(key, corner.x);
            appendExact(key, corner.y);
        }
    appendExact(key, fit.folds.has_value());
    if (fit.folds) {
        appendExact(key, fit.folds->size());
        for (const auto &bound : *fit.folds) {
            appendExact(key, bound.page_side);
            appendExact(key, bound.fold.vertical);
            appendExact(key, bound.fold.points.size());
            for (const auto &point : bound.fold.points) {
                appendExact(key, point.x);
                appendExact(key, point.y);
            }
        }
    }
    if (const auto &boundary = document.options.boundary) {
        for (const auto &point : boundary->points) {
            appendExact(key, point.x);
            appendExact(key, point.y);
        }
        for (const auto handle : boundary->editable_points)
            appendExact(key, handle);
    }
    return key;
}

std::string revisionDigest(const Document &document, std::size_t page) {
    auto bytes = renderGeometry(document, page);
    const auto append = [&](const nlohmann::json &value) {
        const auto cbor = nlohmann::json::to_cbor(value);
        appendExact(bytes, cbor.size());
        bytes.append(cbor.begin(), cbor.end());
    };
    append(document.assessment);
    for (std::size_t other = 0; other < document.pages.size(); ++other)
        append(pageSeenFrom(document, page, other).model.diagnostics);
    for (std::size_t other = 0; other < document.pages.size(); ++other) {
        const auto &candidate = pageSeenFrom(document, page, other);
        append(candidate.evidence ? candidate.evidence->toJson() : nlohmann::json());
    }
    return cacheDigest(bytes);
}
} // namespace

RenderIdentity renderIdentity(const Document &document, std::size_t page) {
    RenderIdentity identity;
    identity.geometry = renderGeometry(document, page);
    identity.assessment = document.assessment;
    for (std::size_t other = 0; other < document.pages.size(); ++other)
        identity.diagnostics.push_back(pageSeenFrom(document, page, other).model.diagnostics);
    for (std::size_t other = 0; other < document.pages.size(); ++other) {
        const auto &candidate = pageSeenFrom(document, page, other);
        identity.diagnostics.push_back(candidate.evidence ? candidate.evidence->toJson()
                                                          : nlohmann::json());
    }
    return identity;
}
} // namespace dewarper::detail

namespace dewarper {
bool sameRenderedPage(const Document &a, const Document &b, std::size_t page) {
    if (&a == &b)
        return true;
    if (a.pages.size() != b.pages.size() || page >= a.pages.size())
        return false;
    const auto &first = a.pages[page], &second = b.pages[page];
    const auto same_options = [](const AnalysisOptions &x, const AnalysisOptions &y) {
        return samePagesChoice(x, y) && x.music == y.music && x.crinkled == y.crinkled &&
               x.analysis_size == y.analysis_size && x.orientation == y.orientation &&
               x.correction == y.correction;
    };
    const bool same_pixels = a.pixel_store || b.pixel_store
                                 ? a.pixel_store == b.pixel_store
                                 : detail::sameRaster(a.image.bgr, b.image.bgr);
    return same_pixels && a.source_path == b.source_path && a.source_frame == b.source_frame &&
           same_options(a.options, b.options) && first.custom_crop == second.custom_crop &&
           first.custom_crop_active == second.custom_crop_active &&
           detail::renderIdentity(a, page) == detail::renderIdentity(b, page);
}
} // namespace dewarper

namespace dewarper::detail {
std::shared_ptr<PreparedRenderPage> preparedPage(DocumentRenderCache &cache,
                                                 const Document &document, std::size_t page,
                                                 const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    const auto identity = revisionDigest(document, page);
    const auto find = [&]() -> std::shared_ptr<PreparedRenderPage> {
        if (!sameRaster(cache.source, document.image.bgr) ||
            !sameRaster(cache.analysis, document.analysis_bgr)) {
            cache.pages.clear();
            cache.source = document.image.bgr;
            cache.analysis = document.analysis_bgr;
        }
        const auto found =
            std::find_if(cache.pages.begin(), cache.pages.end(),
                         [&](const auto &entry) { return entry->identity == identity; });
        if (found == cache.pages.end())
            return {};
        cache.pages.splice(cache.pages.begin(), cache.pages, found);
        cache.pages.front()->residency->touch();
        return cache.pages.front();
    };
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (auto found = find())
            return found;
    }
    auto entry = std::make_shared<PreparedRenderPage>();
    if (document.validate_geometry_on_use) {
        checkCancelled(callbacks);
        entry->projection = std::make_shared<PageProjection>(fit, validatePage(document, fit));
        entry->canvas_geometry = std::make_shared<const CanvasGeometry>(measureCanvasGeometry(
            *entry->projection, sourceSize(document), document.analysis_scale, callbacks));
        const auto canvas =
            canvasForGeometry(*entry->canvas_geometry, combinedOptions(document, {}));
        if (fit.custom_crop)
            (void)customCropSize(canvas, *fit.custom_crop, {});
    } else
        entry->projection = std::make_shared<PageProjection>(fit);
    entry->projection_bytes = projectionBytes(*entry->projection);
    entry->residency = CacheResidency::track([weak = std::weak_ptr<PreparedRenderPage>(entry)] {
        auto page = weak.lock();
        if (!page)
            return false;
        std::unique_lock<std::mutex> lock(page->mutex, std::try_to_lock);
        if (!lock)
            return false;
        bool in_use = false;
        forEachMeasurement(
            *page, [&](const auto &slot) { in_use = in_use || (slot && slot.use_count() > 1); });
        if (in_use)
            return false;
        const auto reset = [](auto &slot) { slot.reset(); };
        forEachMeasurement(*page, reset);
        forEachMask(*page, reset);
        page->paper_colours.clear();
        page->paper_synthesis->clear();
        auto &plans = page->plans;
        plans.erase(std::remove_if(plans.begin(), plans.end(),
                                   [](const PlannedCanvas &plan) {
                                       return !plan.asked || (plan.page_found && !plan.kept);
                                   }),
                    plans.end());
        for (auto &plan : plans) {
            plan.canvas.reset();
            plan.bytes = 0;
        }
        updateRenderMemory(*page);
        return true;
    });
    {
        std::lock_guard<std::mutex> lock(entry->mutex);
        updateRenderMemory(*entry);
    }
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (auto found = find())
        return found;
    entry->identity = identity;
    cache.pages.push_front(entry);
    while (cache.pages.size() > 4)
        cache.pages.pop_back();
    return entry;
}

std::shared_ptr<const PageProjection> preparedProjection(const Document &document,
                                                         std::size_t page) {
    return preparedPage(*document.render_cache, document, page)->projection;
}
std::shared_ptr<const std::vector<PageFold>> foundPageFolds(const Document &document) {
    std::string key;
    appendExact(key, document.analysis_scale);
    const auto size = analysisSize(document);
    appendExact(key, size.width);
    appendExact(key, size.height);
    appendExact(key, document.image.automatic_quarter_turns);
    auto &cache = *document.render_cache;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.folds && cache.folds_key == key &&
            sameRaster(cache.folds_analysis, document.analysis_bgr))
            return cache.folds;
    }
    auto folds =
        std::make_shared<const std::vector<PageFold>>(findPageFolds(analysisPixels(document)));
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.folds_analysis = document.analysis_bgr;
        cache.folds_key = std::move(key);
        cache.folds = folds;
    }
    return folds;
}
cv::Vec3b cachedPaperColour(PreparedRenderPage &page, const cv::Mat &mask,
                            const std::function<cv::Vec3b()> &compute) {
    const auto find = [&]() -> std::optional<cv::Vec3b> {
        for (const auto &[source, colour] : page.paper_colours)
            if (sameRaster(source, mask))
                return colour;
        return std::nullopt;
    };
    {
        std::lock_guard<std::mutex> lock(page.mutex);
        if (auto colour = find())
            return *colour;
    }
    const auto colour = compute();
    std::lock_guard<std::mutex> lock(page.mutex);
    if (auto found = find())
        return *found;
    if (page.paper_colours.size() == 4)
        page.paper_colours.erase(page.paper_colours.begin());
    page.paper_colours.emplace_back(mask, colour);
    updateRenderMemory(page);
    return colour;
}
std::shared_ptr<const LayerMeasurements>
cachedLayers(PreparedRenderPage &page, const PipelineCallbacks &callbacks,
             const std::function<LayerMeasurements()> &compute) {
    for (;;) {
        checkCancelled(callbacks);
        std::unique_lock<std::mutex> lock(page.mutex);
        if (page.layers)
            return page.layers;
        if (!page.layers_computing) {
            page.layers_computing = true;
            break;
        }
        page.layers_ready.wait_for(lock, std::chrono::milliseconds(20));
    }
    std::shared_ptr<const LayerMeasurements> value;
    try {
        value = std::make_shared<const LayerMeasurements>(compute());
        {
            std::lock_guard<std::mutex> lock(page.mutex);
            page.layers = value;
            page.layers_computing = false;
            updateRenderMemory(page);
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(page.mutex);
            page.layers_computing = false;
        }
        page.layers_ready.notify_all();
        throw;
    }
    page.layers_ready.notify_all();
    CacheMemory::instance().trim(page.residency.get());
    return value;
}

RenderOptions planInputs(RenderOptions options) {
    options.quarter_turns = 0;
    options.diagnostic = false;
    options.gpu = false;
    options.synthesize_paper = true;
    return options;
}

std::string planKey(const Document &document, std::size_t page, const RenderOptions &options) {
    std::string key;
    const auto text = [&](const std::string &value) {
        appendExact(key, value.size());
        key.append(value);
    };
    appendExact(key, options.width.has_value());
    appendExact(key, options.width.value_or(0));
    appendExact(key, options.height);
    appendExact(key, options.scale);
    text(options.crop);
    appendExact(key, options.diagnostic);
    appendExact(key, options.extra_crop_margin);
    appendExact(key, options.quarter_turns);
    appendExact(key, options.layer_crops);
    appendExact(key, options.content_handwriting);
    text(options.crop_background);
    appendExact(key, options.gpu);
    appendExact(key, options.synthesize_paper);
    const auto &analysis = document.options;
    appendExact(key, analysis.page_count.has_value());
    appendExact(key, analysis.page_count.value_or(0));
    for (const auto &choice : {analysis.music, analysis.crinkled}) {
        appendExact(key, choice.has_value());
        appendExact(key, choice.value_or(false));
    }
    appendExact(key, analysis.analysis_size);
    appendExact(key, orientationChoice(analysis));
    appendExact(key, correctionChoice(analysis));
    text(document.source_path.u8string());
    const auto &fit = document.pages.at(page);
    appendExact(key, fit.custom_crop_active);
    appendExact(key, fit.custom_crop.has_value());
    if (fit.custom_crop)
        for (const double value : *fit.custom_crop)
            appendExact(key, value);
    appendExact(key, gpuAnalysis());
    return key;
}

namespace {
constexpr std::size_t kPagePlans = 8;
PlannedCanvas *foundPlan(PreparedRenderPage &page, const std::string &key) {
    for (auto &plan : page.plans)
        if (plan.key == key)
            return &plan;
    return nullptr;
}
void storePlan(PreparedRenderPage &page, PlannedCanvas made) {
    if (auto *plan = foundPlan(page, made.key)) {
        plan->asked = plan->asked || made.asked;
        if (!plan->kept)
            plan->kept = std::move(made.kept);
        if (!plan->canvas && made.canvas) {
            plan->canvas = std::move(made.canvas);
            plan->bytes = made.bytes;
        }
        plan->used = ++page.plans_used;
    } else {
        made.used = ++page.plans_used;
        page.plans.push_back(std::move(made));
        if (page.plans.size() > kPagePlans)
            page.plans.erase(
                std::min_element(page.plans.begin(), page.plans.end(),
                                 [](const auto &a, const auto &b) { return a.used < b.used; }));
    }
    updateRenderMemory(page);
}
} // namespace

std::optional<Canvas> cachedPlan(PreparedRenderPage &page, const std::string &key, bool asked,
                                 const std::function<std::optional<Canvas>()> &plan) {
    std::optional<Canvas> canvas;
    std::shared_ptr<const std::vector<std::uint8_t>> kept;
    bool found = false, page_found = true;
    {
        std::lock_guard<std::mutex> lock(page.mutex);
        if (auto *planned = foundPlan(page, key)) {
            found = true;
            planned->used = ++page.plans_used;
            planned->asked = planned->asked || asked;
            page_found = planned->page_found;
            canvas = planned->canvas;
            kept = planned->kept;
        }
    }
    if (found && !page_found)
        return std::nullopt;
    if (found && canvas) {
        if (asked && !kept)
            if (auto made = keptPlan(*canvas)) {
                std::lock_guard<std::mutex> lock(page.mutex);
                storePlan(page, {key, true, std::nullopt, std::move(made), true, 0, 0});
            }
        return canvas;
    }
    if (found && kept) {
        try {
            auto restored = restoredPlan(*kept);
            {
                std::lock_guard<std::mutex> lock(page.mutex);
                storePlan(page, {key, true, restored, kept, asked, planBytes(restored), 0});
            }
            CacheMemory::instance().trim(page.residency.get());
            return restored;
        } catch (const std::exception &) {
            std::lock_guard<std::mutex> lock(page.mutex);
            page.plans.erase(std::remove_if(page.plans.begin(), page.plans.end(),
                                            [&](const auto &planned) {
                                                return planned.key == key && planned.kept == kept;
                                            }),
                             page.plans.end());
            updateRenderMemory(page);
        }
    }
    auto made = plan();
    std::shared_ptr<const std::vector<std::uint8_t>> made_kept;
    if (asked && made)
        made_kept = keptPlan(*made);
    {
        std::lock_guard<std::mutex> lock(page.mutex);
        storePlan(page, {key, made.has_value(), made, std::move(made_kept), asked,
                         made ? planBytes(*made) : 0, 0});
    }
    CacheMemory::instance().trim(page.residency.get());
    return made;
}
} // namespace dewarper::detail

namespace dewarper {
namespace {
std::string engineFile() {
    static const char anchor = 0;
    std::filesystem::path path;
#ifdef _WIN32
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&anchor), &module)) {
        std::wstring name(32768, L'\0');
        name.resize(GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size())));
        path = name;
    }
#else
    Dl_info info{};
    if (dladdr(&anchor, &info) && info.dli_fname)
        path = info.dli_fname;
#endif
    if (path.empty())
        return {};
    try {
        auto identity = path.u8string();
        for (const auto value : detail::sourceChangeStamp(path))
            identity += ' ' + std::to_string(value);
        return identity;
    } catch (const std::exception &) {
        return {};
    }
}
constexpr const char *kSavedPlanFormat = "dewarper-plan-1";
} // namespace

std::string planEngineIdentity() {
    static const std::string build = [] {
        const auto file = engineFile();
        if (file.empty())
            return std::string();
        std::string identity = detail::renderCacheVersion();
        identity += '\n';
        identity += detail::backendValidationVersion();
        identity += '\n';
        identity += releaseVersion();
        identity += '\n';
        identity += detail::cacheDigest(cv::getBuildInformation());
#ifdef __VERSION__
        identity += '\n';
        identity += __VERSION__;
#endif
        identity += '\n';
        identity += file;
        return identity;
    }();
    if (build.empty())
        return {};
    return detail::cacheDigest(build + '\n' + modelsIdentity() + "\nmodels from " +
                               detail::models::folder().u8string());
}

std::string modelsIdentity() {
    const auto gpu = gpuAnalysis() ? gpuStatus() : GpuStatus{};
    std::string identity =
        gpu.available ? "models on " + gpu.description.english() : "models on the CPU";
    identity += detail::pageModelsAvailable() ? " page" : "";
    identity += detail::contentModelsAvailable() ? " content" : "";
    return identity;
}

std::optional<std::vector<std::uint8_t>> savedPlan(const Document &document, std::size_t page,
                                                   const RenderOptions &options) {
    using namespace detail;
    using json = nlohmann::json;
    try {
        const auto source = correctedFromFingerprint(document);
        const auto engine = planEngineIdentity();
        if (!source || engine.empty())
            return std::nullopt;
        const auto prepared = preparedPage(*document.render_cache, document, page);
        const auto key = planKey(document, page, planInputs(options));
        std::optional<Canvas> canvas;
        std::shared_ptr<const std::vector<std::uint8_t>> kept;
        bool page_found = true;
        {
            std::lock_guard<std::mutex> lock(prepared->mutex);
            const auto *planned = foundPlan(*prepared, key);
            if (!planned)
                return std::nullopt;
            page_found = planned->page_found;
            canvas = planned->canvas;
            kept = planned->kept;
        }
        if (page_found && !kept) {
            if (!canvas || !(kept = keptPlan(*canvas)))
                return std::nullopt;
            std::lock_guard<std::mutex> lock(prepared->mutex);
            storePlan(*prepared, {key, true, std::nullopt, kept, false, 0, 0});
        }
        const json saved = {
            {"format", kSavedPlanFormat},
            {"engine", engine},
            {"language", messageLanguage()},
            {"source", *source},
            {"page", prepared->identity},
            {"key", json::binary(std::vector<std::uint8_t>(key.begin(), key.end()))},
            {"plan", kept ? json::binary(std::vector<std::uint8_t>(*kept)) : json()},
            {"digest",
             kept ? cacheDigest({reinterpret_cast<const char *>(kept->data()), kept->size()})
                  : std::string()}};
        return json::to_cbor(saved);
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

bool restorePlan(const Document &document, std::size_t page, const RenderOptions &options,
                 const std::function<std::optional<std::vector<std::uint8_t>>()> &saved) {
    using namespace detail;
    try {
        const auto prepared = preparedPage(*document.render_cache, document, page);
        const auto key = planKey(document, page, planInputs(options));
        {
            std::lock_guard<std::mutex> lock(prepared->mutex);
            if (foundPlan(*prepared, key))
                return true;
        }
        const auto source = correctedFromFingerprint(document);
        const auto engine = planEngineIdentity();
        if (!source || engine.empty())
            return false;
        const auto bytes = saved();
        if (!bytes)
            return false;
        const auto record = nlohmann::json::from_cbor(*bytes);
        const std::vector<std::uint8_t> &saved_key = record.at("key").get_binary();
        if (record.at("format") != kSavedPlanFormat || record.at("engine") != engine ||
            record.at("language") != messageLanguage() || record.at("source") != *source ||
            record.at("page") != prepared->identity ||
            saved_key != std::vector<std::uint8_t>(key.begin(), key.end()))
            return false;
        PlannedCanvas planned{key, !record.at("plan").is_null(), std::nullopt, nullptr, true, 0, 0};
        if (planned.page_found) {
            const std::vector<std::uint8_t> &plan = record.at("plan").get_binary();
            if (record.at("digest") !=
                cacheDigest({reinterpret_cast<const char *>(plan.data()), plan.size()}))
                return false;
            planned.kept = std::make_shared<const std::vector<std::uint8_t>>(plan);
        }
        {
            std::lock_guard<std::mutex> lock(prepared->mutex);
            storePlan(*prepared, std::move(planned));
        }
        CacheMemory::instance().trim(prepared->residency.get());
        return true;
    } catch (const std::exception &) {
        return false;
    }
}
} // namespace dewarper

namespace dewarper::detail {
void updateRenderMemory(PreparedRenderPage &page) {
    std::size_t total = page.projection_bytes;
    const auto count = [&](const auto &slot) {
        if (slot)
            total += measurementBytes(*slot);
    };
    forEachMeasurement(page, count);
    forEachMask(page, count);
    for (const auto &[mask, colour] : page.paper_colours)
        total += measurementBytes(mask);
    for (const auto &plan : page.plans) {
        total += sizeof(PlannedCanvas) + plan.key.capacity() + plan.bytes +
                 (plan.kept ? plan.kept->capacity() : 0);
        if (plan.canvas && !plan.canvas->page_mask.empty()) {
            bool measured = false;
            forEachMask(page, [&](const auto &mask) {
                measured = measured || (mask && mask->data == plan.canvas->page_mask.data);
            });
            if (!measured)
                total += measurementBytes(plan.canvas->page_mask);
        }
    }
    page.residency->setBytes(total);
}
} // namespace dewarper::detail
