#include "app_previews.hpp"
#include "display_pixels.hpp"
#include "wx_compat.hpp"

#include <wx/wx.h>
#include <wx/config.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>

namespace dewarper::app {
std::string preferredGpu() { return wxConfigBase::Get()->Read(kGpuKey, wxString()).ToStdString(); }

void readGpuPreferences() {
    engine::chooseGpu(preferredGpu());
    gpu_previews = wxConfigBase::Get()->ReadBool(kGpuPreviewsKey, true);
    gpu_exports = wxConfigBase::Get()->ReadBool(kGpuExportsKey, true);
    engine::setGpuAnalysis(wxConfigBase::Get()->ReadBool(kGpuCorrectionsKey, true));
    if (gpu_previews || gpu_exports)
        engine::prepareGpu();
}

PreviewKey previewKey(const engine::ProjectImage &image) {
    return {image.document->source_path, image.document->source_frame, image.page};
}

SourceKey sourceKey(const PreviewKey &page) { return {std::get<0>(page), std::get<1>(page)}; }

namespace {
cv::Mat resizedBy(const cv::Mat &source, double factor) {
    cv::Mat result;
    cv::resize(
        source, result,
        {std::max(1, cvRound(source.cols * factor)), std::max(1, cvRound(source.rows * factor))}, 0,
        0, cv::INTER_AREA);
    return result;
}

wxImage imageFromBgr(const cv::Mat &bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return dewarper::gui::imageFromRgb(rgb);
}
} // namespace

PreparedPreview sourcePreview(const cv::Mat &source) {
    PreparedPreview preview;
    preview.bgr = resizedBy(source, std::min({1., 1200. / source.cols, 1600. / source.rows}));
    preview.canvas.size = preview.bgr.size();
    preview.canvas.maximum.x = source.cols;
    preview.output_size = source.size();
    preview.rgb = dewarper::gui::displayRgb(preview);
    return preview;
}

CacheImageFormat cachedImageFormat() {
    const auto value = wxConfigBase::Get()->ReadLong(kCachedImageFormatKey, 3);
    return value >= 0 && value <= 4 ? static_cast<CacheImageFormat>(value)
                                    : CacheImageFormat::Jpeg80;
}

PreviewCache &previewCache() {
    static PreviewCache cache;
    return cache;
}

engine::RenderOptions previewRendering(engine::RenderOptions options) {
    options.gpu = gpu_previews;
    options.synthesize_paper = synthesize_paper_preference;
    return options;
}

void attachDetailSource(PreparedPreview &preview, const std::shared_ptr<engine::Document> &document,
                        std::size_t page, const engine::RenderOptions &rendering,
                        const std::shared_ptr<dewarper::gui::PreviewContext> &previews) {
    preview.source = dewarper::gui::PreviewSource{document, page, rendering};
    preview.source->detail_cache_location =
        [previews, document, page, rendering](const engine::PipelineCallbacks &callbacks) {
            return previews->location(document, page, rendering, {0, 0}, callbacks);
        };
}

PreparedPreview
cachedPreviewWithRendering(const std::shared_ptr<engine::Document> &document, std::size_t page,
                           const engine::RenderOptions &rendering, cv::Size maximum,
                           const engine::PipelineCallbacks &callbacks,
                           const std::shared_ptr<dewarper::gui::PreviewContext> &previews,
                           bool refresh_source) {
    auto preview = previewCache().render(
        document, page, rendering, maximum, callbacks,
        previews->location(document, page, rendering, maximum, callbacks), nullptr, refresh_source);
    previews->keepPlan(document, page, rendering, callbacks);
    attachDetailSource(preview, document, page, rendering, previews);
    return preview;
}

PreparedPreview cachedPreview(const std::shared_ptr<engine::Document> &document, std::size_t page,
                              const engine::RenderOptions &options, cv::Size maximum,
                              const engine::PipelineCallbacks &callbacks,
                              const std::shared_ptr<dewarper::gui::PreviewContext> &previews) {
    return cachedPreviewWithRendering(document, page, previewRendering(options), maximum, callbacks,
                                      previews);
}

engine::PipelineCallbacks pageCallbacks(const engine::Project &project,
                                        const engine::ProjectImage &image, std::size_t page,
                                        engine::PipelineCallbacks callbacks) {
    if (callbacks.warning && engine::cropReviewed(project, cropModeKey(image, page)))
        callbacks.warning = [warning =
                                 std::move(callbacks.warning)](const engine::Message &message) {
            if (!engine::isCropReviewWarning(message.english()))
                warning(message);
        };
    return callbacks;
}

wxBitmap thumbnailBitmap(const cv::Mat &source, const wxWindow *window) {
    if (source.empty())
        return {};
    const double scale = dewarper::gui::contentScale(window);
    const double factor = std::min(dipPixels(window, 60) * scale / source.cols,
                                   dipPixels(window, 84) * scale / source.rows);
    return dewarper::gui::scaledBitmap(imageFromBgr(resizedBy(source, factor)), scale);
}

PreparedPreview cropEditingPreview(const engine::ProjectImage &image, std::size_t page,
                                   engine::RenderOptions rendering,
                                   const engine::PipelineCallbacks &callbacks,
                                   dewarper::gui::CropEditor::Setup &setup,
                                   dewarper::gui::CropBounds &automatic, engine::Canvas &uncropped,
                                   const std::shared_ptr<dewarper::gui::PreviewContext> &previews,
                                   bool refresh_source) {
    rendering.diagnostic = false;
    auto plain = rendering;
    plain.crop.clear();
    auto whole = std::make_shared<engine::Document>(*image.document);
    auto location =
        previews->location(image.document, page, rendering, kDisplayedPreviewSize, callbacks);
    if (!location.identity.empty()) {
        location = location.withPurpose("editing-context-1");
        nlohmann::json metadata;
        if (auto saved = refresh_source && location.needsSourceRender()
                             ? std::optional<engine::Preview>{}
                             : location.read(&metadata)) {
            try {
                setup.extent = metadata.at("extent").get<dewarper::gui::CropBounds>();
                setup.start = metadata.at("start").get<dewarper::gui::CropBounds>();
                setup.ppu = metadata.at("ppu");
                setup.yppu = metadata.at("yppu");
                setup.margin = metadata.at("margin");
                automatic = metadata.at("automatic").get<dewarper::gui::CropBounds>();
                uncropped =
                    dewarper::gui::PreviewDiskStore::restoreCanvas(metadata.at("uncropped"));
                const auto valid_bounds = [](const dewarper::gui::CropBounds &bounds) {
                    return std::all_of(bounds.begin(), bounds.end(),
                                       [](double value) { return std::isfinite(value); }) &&
                           bounds[0] <= bounds[2] && bounds[1] <= bounds[3];
                };
                if (!(setup.ppu > 0 && setup.yppu > 0) || !std::isfinite(setup.ppu) ||
                    !std::isfinite(setup.yppu) || !valid_bounds(setup.extent) ||
                    !valid_bounds(setup.start) || !valid_bounds(automatic))
                    throw std::runtime_error("invalid cached crop geometry");
                engine::setCustomCrop(*whole, page, setup.extent);
                plain.extra_crop_margin = 0;
                PreparedPreview preview{std::move(*saved)};
                preview.rgb = dewarper::gui::displayRgb(preview);
                attachDetailSource(preview, whole, page, plain, previews);
                preview.source->shows = image.document;
                if (callbacks.cancelled && callbacks.cancelled())
                    throw engine::OperationCancelled();
                return preview;
            } catch (const engine::OperationCancelled &) {
                throw;
            } catch (const std::exception &) {
            }
        }
    }
    engine::setCustomCrop(*whole, page, std::nullopt);
    uncropped = engine::planCanvas(*whole, page, plain, callbacks);
    const auto extent = [](const engine::Canvas &canvas) {
        const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
        return dewarper::gui::CropBounds{canvas.origin.x, canvas.origin.y,
                                         canvas.origin.x + (size.width - 1) / canvas.ppu,
                                         canvas.origin.y + (size.height - 1) / canvas.yppu};
    };
    setup.extent = automatic = extent(uncropped);
    setup.ppu = uncropped.ppu;
    setup.yppu = uncropped.yppu;
    setup.margin = rendering.extra_crop_margin;
    if (!rendering.crop.empty()) {
        auto own = rendering;
        own.extra_crop_margin = 0;
        const auto cropped = engine::planCanvas(*whole, page, own, callbacks);
        if (!cropped.crop.is_null() && !cropped.crop.value("blank", false) &&
            cropped.crop_failure_code.empty())
            automatic = extent(cropped);
    }
    const auto &fit = image.document->pages[page];
    setup.start = fit.custom_crop_active && fit.custom_crop ? *fit.custom_crop : automatic;
    engine::setCustomCrop(*whole, page, setup.extent);
    plain.extra_crop_margin = 0;
    uncropped.page_mask.release();
    const nlohmann::json metadata = {
        {"extent", setup.extent},
        {"start", setup.start},
        {"ppu", setup.ppu},
        {"yppu", setup.yppu},
        {"margin", setup.margin},
        {"automatic", automatic},
        {"uncropped", dewarper::gui::PreviewDiskStore::describeCanvas(uncropped)}};
    auto preview = previewCache().render(whole, page, plain, kDisplayedPreviewSize, callbacks,
                                         location, metadata, refresh_source);
    attachDetailSource(preview, whole, page, plain, previews);
    preview.source->shows = image.document;
    return preview;
}
} // namespace dewarper::app
