#pragma once

#include "app_namespace.hpp"
#include "crop_editor.hpp"
#include "preview_cache.hpp"
#include "preview_context.hpp"
#include "preview_disk_store.hpp"
#include "dewarper/pipeline.hpp"

#include <wx/bitmap.h>
#include <wx/window.h>

#include <opencv2/core.hpp>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>

namespace dewarper::app {
constexpr const char *kKeepViewKey = "KeepZoomAndPositionAcrossPages";
constexpr const char *kGpuPreviewsKey = "UseGpuForPreviews";
constexpr const char *kGpuExportsKey = "UseGpuForExports";
constexpr const char *kGpuCorrectionsKey = "UseGpuForCorrections";
constexpr const char *kGpuKey = "PreferredGpu";
inline std::atomic<bool> gpu_previews{true}, gpu_exports{true};
std::string preferredGpu();
void readGpuPreferences();

inline std::atomic<bool> synthesize_paper_preference{true};
constexpr const char *kPreviewCacheAlongsideKey = "StorePreviewCacheAlongsideProject";
inline std::atomic<bool> preview_cache_alongside_preference{true};
constexpr const char *kClearCacheAfterExportKey = "ClearCacheAfterExport";
constexpr const char *kCachedImageFormatKey = "CachedImageFormat";
using dewarper::gui::CacheImageFormat;
inline std::atomic<CacheImageFormat> cached_image_format_preference{CacheImageFormat::Jpeg80};
constexpr const char *kLiveControlPreviewsKey = "LiveControlPointPreviews";
inline std::atomic<bool> live_control_previews_preference{false};
constexpr const char *kApplyDewarpingKey = "ApplyDewarpingChangesImmediately";
inline std::atomic<bool> apply_dewarping_preference{false};

CacheImageFormat cachedImageFormat();

using dewarper::gui::displaySized;

using PreviewKey = std::tuple<fs::path, std::size_t, std::size_t>;

PreviewKey previewKey(const engine::ProjectImage &image);

SourceKey sourceKey(const PreviewKey &page);

using dewarper::gui::kDisplayedPreviewSize;
using dewarper::gui::PreparedPreview;
using dewarper::gui::PreviewCache;
using dewarper::gui::sameRendering;
using dewarper::gui::shownPixels;
PreviewCache &previewCache();

PreparedPreview sourcePreview(const cv::Mat &source);

engine::RenderOptions previewRendering(engine::RenderOptions options);

void attachDetailSource(PreparedPreview &preview, const std::shared_ptr<engine::Document> &document,
                        std::size_t page, const engine::RenderOptions &rendering,
                        const std::shared_ptr<dewarper::gui::PreviewContext> &previews);

PreparedPreview
cachedPreviewWithRendering(const std::shared_ptr<engine::Document> &document, std::size_t page,
                           const engine::RenderOptions &rendering, cv::Size maximum,
                           const engine::PipelineCallbacks &callbacks,
                           const std::shared_ptr<dewarper::gui::PreviewContext> &previews,
                           bool refresh_source = false);

PreparedPreview cachedPreview(const std::shared_ptr<engine::Document> &document, std::size_t page,
                              const engine::RenderOptions &options, cv::Size maximum,
                              const engine::PipelineCallbacks &callbacks,
                              const std::shared_ptr<dewarper::gui::PreviewContext> &previews);
engine::PipelineCallbacks pageCallbacks(const engine::Project &project,
                                        const engine::ProjectImage &image, std::size_t page,
                                        engine::PipelineCallbacks callbacks);

wxBitmap thumbnailBitmap(const cv::Mat &source, const wxWindow *window);

const cv::Size kSidebarPreviewSize{180, 240};

PreparedPreview cropEditingPreview(const engine::ProjectImage &image, std::size_t page,
                                   engine::RenderOptions rendering,
                                   const engine::PipelineCallbacks &callbacks,
                                   dewarper::gui::CropEditor::Setup &setup,
                                   dewarper::gui::CropBounds &automatic, engine::Canvas &uncropped,
                                   const std::shared_ptr<dewarper::gui::PreviewContext> &previews,
                                   bool refresh_source = false);
} // namespace dewarper::app
