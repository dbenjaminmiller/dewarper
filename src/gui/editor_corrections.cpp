#include "editor_frame.hpp"
#include "app_text.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/page_folds.hpp"
#include "../page_boundary.hpp"
#include "../pipeline_internal.hpp"

#include <wx/wx.h>

#include <algorithm>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace dewarper::app {
namespace {
bool onlyDewarpingDiffers(const engine::Document &shown, const engine::Document &current,
                          std::size_t page) {
    if (shown.pages.size() != current.pages.size() || page >= shown.pages.size())
        return false;
    auto alike = shown;
    alike.image = current.image;
    alike.analysis_bgr = current.analysis_bgr;
    alike.gray = current.gray;
    alike.pixel_store = current.pixel_store;
    auto &target = alike.pages[page];
    const auto &edited = current.pages[page];
    target.model = edited.model;
    target.automatic_model = edited.automatic_model;
    target.controls = edited.controls;
    target.keystone = edited.keystone;
    target.placed_corners = edited.placed_corners;
    target.folds = edited.folds;
    target.custom_crop = edited.custom_crop;
    target.custom_crop_active = edited.custom_crop_active;
    target.seen_by_facing = edited.seen_by_facing;
    return engine::sameRenderedPage(alike, current, page);
}
} // namespace

struct EditorFrame::LaggingView {
    LaggingView(const std::shared_ptr<const engine::Document> &shown_document,
                const std::shared_ptr<const engine::Document> &current_document,
                std::size_t shown_page)
        : shown(shown_document), current(current_document), page(shown_page) {
        try {
            if (!onlyDewarpingDiffers(*shown_document, *current_document, page))
                return;
            shown_projection.emplace(shown_document->pages[page]);
            current_projection.emplace(current_document->pages[page]);
        } catch (const std::exception &) {
            return;
        }
        controls = current_document->pages[page].controls;
        const auto marks_content = [](const engine::ControlPoint &control) {
            return !control.edited || control.music_corner >= 0 ||
                   engine::straightGuidePoint(control);
        };
        std::vector<std::size_t> content;
        std::vector<cv::Point2d> places;
        for (std::size_t i = 0; i < controls.size(); ++i)
            if (marks_content(controls[i])) {
                content.push_back(i);
                places.push_back(controls[i].position);
            }
        places = toShown(places);
        for (std::size_t k = 0; k < content.size(); ++k)
            controls[content[k]].position = places[k];
        usable = true;
    }
    std::vector<cv::Point2d> toShown(std::vector<cv::Point2d> points) const {
        const auto mapped = shown_projection->inverse(current_projection->forward(points));
        for (std::size_t i = 0; i < points.size(); ++i)
            if (engine::detail::finite(mapped[i]))
                points[i] = mapped[i];
        return points;
    }
    cv::Point2d toCurrent(cv::Point2d point) const {
        const auto mapped = current_projection->inverse(shown_projection->forward(point));
        return engine::detail::finite(mapped) ? mapped : point;
    }
    const PageFoldsView *foldsShown(const std::shared_ptr<const PageFoldsView> &folds) {
        if (folds_of.lock() != folds) {
            auto mapped = std::make_shared<PageFoldsView>(*folds);
            for (auto &line : mapped->lines)
                line = toShown(line);
            for (auto &handles : mapped->controls) {
                std::vector<cv::Point2d> points;
                for (const auto &handle : handles)
                    points.push_back(handle.second);
                points = toShown(points);
                for (std::size_t i = 0; i < handles.size(); ++i)
                    handles[i].second = points[i];
            }
            shown_folds = std::move(mapped);
            folds_of = folds;
        }
        return shown_folds.get();
    }
    std::weak_ptr<const engine::Document> shown, current;
    std::size_t page = 0;
    bool usable = false;
    std::optional<engine::detail::PageProjection> shown_projection, current_projection;
    std::vector<engine::ControlPoint> controls;
    std::weak_ptr<const PageFoldsView> folds_of;
    std::shared_ptr<const PageFoldsView> shown_folds;
};

EditorFrame::LaggingView *EditorFrame::laggingView() const {
    const auto &state = document_->state;
    if (apply_dewarping_preference || !editing_control_points_ || !editing_preview_ || !canvas_ ||
        !canvas_->showsControlPointPreview() || state.images.empty() || selectedPendingImage() ||
        (following_picture_ && following_picture_ == displayed_page_))
        return nullptr;
    const auto &image = state.current();
    const std::shared_ptr<const engine::Document> shown = editing_preview_->document;
    if (!image.document || !shown || shown == image.document || canvas_->shownDocument() != shown ||
        editing_preview_->key != previewKey(image) || displayed_page_ != editing_preview_->key ||
        !sameRendering(editing_preview_->options,
                       previewRendering(image.renderOptions(image.page))))
        return nullptr;
    if (!lagging_view_ || lagging_view_->shown.lock() != shown ||
        lagging_view_->current.lock() != image.document || lagging_view_->page != image.page)
        lagging_view_ = std::make_shared<LaggingView>(shown, image.document, image.page);
    return lagging_view_->usable ? lagging_view_.get() : nullptr;
}

cv::Point2d EditorFrame::documentPlace(cv::Point2d shown) const {
    const auto *view = laggingView();
    return view ? view->toCurrent(shown) : shown;
}

void EditorFrame::applyChanges() {
    if (!laggingView())
        return;
    following_picture_ = displayed_page_;
    refreshEditor();
}

bool EditorFrame::automaticControlPoints() {
    const auto &state = document_->state;
    if (state.images.empty() || !state.current().document)
        return true;
    const auto &image = state.current();
    if (automatic_controls_document_.lock() != image.document ||
        automatic_controls_page_ != image.page) {
        automatic_controls_ = engine::automaticControlPoints(*image.document, image.page);
        automatic_controls_document_ = image.document;
        automatic_controls_page_ = image.page;
    }
    return automatic_controls_;
}

void EditorFrame::toggleControlEditing() {
    if (!editing_control_points_ && (busy_ || !edit_controls_button_->IsEnabled()))
        return;
    if (!editing_control_points_)
        canvas_->beginEditingTransition();
    if (!editing_control_points_ && editingCrop()) {
        finishCropEditing(true, false);
        updateSettings();
    }
    if (!editing_control_points_ && editing_preview_ && !editing_preview_->error.empty())
        discardEditingPreview();
    editing_control_points_ = !editing_control_points_;
    if (!editing_control_points_) {
        if (editing_preview_ && !editingPreviewMatches(*editing_preview_))
            discardEditingPreview();
        const auto found =
            displayed_page_ ? cached_previews_.find(*displayed_page_) : cached_previews_.end();
        if (found != cached_previews_.end() && displaySized(found->second))
            canvas_->setPreview(found->second);
        else
            refreshCropPreview();
    }
    refreshEditor();
}

void EditorFrame::toggleStaffPointsLock() {
    canvas_->setStaffPointsLocked(!canvas_->staffPointsLocked());
    refreshEditor();
}

const std::vector<engine::ControlPoint> &EditorFrame::controls() const {
    static const std::vector<engine::ControlPoint> empty;
    const auto &state = document_->state;
    if (state.images.empty())
        return empty;
    const auto &image = state.current();
    if (const auto *view = laggingView())
        return view->controls;
    return image.document && image.page < image.document->pages.size()
               ? image.document->pages[image.page].controls
               : empty;
}

void EditorFrame::edit(const wxString &action,
                       const std::function<void(engine::Document &, std::size_t)> &operation,
                       bool choose_added) {
    auto &state = document_->state;
    if (busy_ || closing_ || state.images.empty() || !state.current().document || pageChanging())
        return;
    const auto &image = state.current();
    const auto source = sourceKey(*image.document);
    if (page_edits_.count(source))
        return;
    canvas_->keepView();
    cancelControlPreview();
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    auto promise = std::make_shared<std::promise<std::shared_ptr<PageEdited>>>();
    PageEdit edit{image.page,   image.document, action,
                  choose_added, channel,        promise->get_future().share()};
    page_edits_.emplace(source, std::move(edit));
    auto work = [channel, promise, image,
                 document = std::make_shared<engine::Document>(*image.document), page = image.page,
                 operation, choose_added] {
        const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
        auto result = std::make_shared<PageEdited>();
        try {
            std::set<std::uint64_t> before;
            if (choose_added)
                for (const auto &control : document->pages[page].controls)
                    before.insert(control.id);
            operation(*document, page);
            if (choose_added)
                for (const auto &control : document->pages[page].controls)
                    if (!before.count(control.id))
                        result->added_points.push_back(control.id);
            if (!document->pixel_store)
                engine::releasePixels(*document);
            result->document = document;
            const auto &boundary = document->options.boundary;
            if (boundary && boundary != image.document->options.boundary &&
                engine::boundaryMovesFreely(*image.document, *boundary))
                engine::divideImage(result->divided.emplace(image), *boundary);
        } catch (const engine::OperationCancelled &) {
            result->cancelled = true;
        } catch (const std::exception &error) {
            result->error = engine::describe(error);
        } catch (...) {
            result->error = engine::Message("Unexpected processing error.");
        }
        promise->set_value(result);
        postPayload(channel, kPageEdited, result);
    };
    try {
        application().jobs().launch(channel, std::move(work));
    } catch (const std::exception &error) {
        auto result = std::make_shared<PageEdited>();
        result->error = engine::Message("Could not start processing: %s", engine::describe(error));
        promise->set_value(result);
        applyPageEdit(source, result);
        return;
    }
    refreshEditor();
}

void EditorFrame::pageEdited(wxThreadEvent &event) {
    const auto result = event.GetPayload<std::shared_ptr<PageEdited>>();
    for (const auto &[source, edit] : page_edits_)
        if (edit.channel->accepts(event)) {
            const auto image = source;
            applyPageEdit(image, result);
            return;
        }
}

void EditorFrame::applyPageEdit(const SourceKey &source,
                                const std::shared_ptr<PageEdited> &result) {
    const auto found = page_edits_.find(source);
    if (found == page_edits_.end())
        return;
    const auto edit = std::move(found->second);
    page_edits_.erase(found);
    edit.channel->disconnect();
    if (closing_)
        return;
    pumpTasksSoon();
    auto &state = document_->state;
    const auto image = findImage(state, source);
    if (image == state.images.end() || image->document != edit.before ||
        edit.page >= image->document->pages.size() || result->cancelled) {
        refreshEditor();
        return;
    }
    if (!result->error.empty()) {
        recordWarning(result->error.about(source.first.filename().u8string()),
                      WarnedImage{source, edit.page});
        refreshEditor();
        return;
    }
    rememberState(edit.action);
    const auto before = *image;
    const auto &pages_choice = result->document->options;
    if (result->divided) {
        auto &divided = *result->divided;
        image->document = std::move(divided.document);
        image->page_analysis = std::move(divided.page_analysis);
        image->two_page = std::move(divided.two_page);
        image->manual_pages = std::move(divided.manual_pages);
    } else if (!engine::samePagesChoice(pages_choice, image->document->options)) {
        ++settings_revision_;
        copy_setting::Fields fields{};
        fields[copy_setting::PageMode] = true;
        auto analysis = image->analysisOptions(edit.page);
        engine::copyPagesChoice(analysis, pages_choice);
        correctWithSettings(*image, analysis, fields, !pages_choice.boundary);
    } else
        image->document = result->document;
    document_->Modify(true);
    SetStatusText(wxEmptyString);
    const auto redrawn = keepUnchangedPictures(before, *image);
    if (displayed_page_ && !selectedPendingImage() && sourceKey(*displayed_page_) == source) {
        if (!laggingView())
            following_picture_ = displayed_page_;
        stopDisplayedPageRender();
        refreshCropPreview(source, redrawn);
        if (!result->added_points.empty())
            canvas_->selectFirstOf(result->added_points);
    } else {
        for (std::size_t page = 0; page < image->document->pages.size(); ++page)
            queuePreview(*image, page);
        pumpTasks();
    }
    updateSettings();
    refreshEditor();
}

void EditorFrame::settleEdits() {
    while (!page_edits_.empty()) {
        const auto source = page_edits_.begin()->first;
        const auto result = page_edits_.begin()->second.result.get();
        applyPageEdit(source, result);
    }
}

bool EditorFrame::pictureFollows() const {
    const auto &state = document_->state;
    if (!following_picture_ || following_picture_ != displayed_page_ || state.images.empty() ||
        selectedPendingImage() || *following_picture_ != previewKey(state.current()) ||
        !canvas_->hasImage())
        return false;
    return canvas_->shownDocument() != state.current().document;
}

bool EditorFrame::pageChanging() const {
    const auto &state = document_->state;
    if (closing_ || loading_project_ || state.images.empty() || !displayed_page_ ||
        selectedPendingImage() || *displayed_page_ != previewKey(state.current()))
        return false;
    const auto &image = state.current();
    if (!image.document || sourceIsMissing(image.document->source_path))
        return false;
    const auto source = sourceKey(*image.document);
    return page_edits_.count(source) || correctionPending(source, image.page) || pictureFollows();
}

void EditorFrame::previewControlEdit(
    std::function<void(engine::Document &, std::size_t)> operation) {
    if (closing_ || !liveControlPreviewsEnabled() || !editing_control_points_ ||
        !canEditCorrections()) {
        cancelControlPreview();
        return;
    }
    if (live_control_channel_)
        live_control_channel_->disconnect();
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    live_control_channel_ = channel;
    if (!live_control_pixels_)
        live_control_pixels_ = std::make_shared<LiveControlPixels>();
    const auto image = document_->state.current();
    const auto options = previewRendering(image.renderOptions(image.page));
    const auto extent =
        editing_preview_ && editingPreviewMatches(*editing_preview_)
            ? std::optional<dewarper::gui::CropBounds>(editing_preview_->crop_setup.extent)
            : std::nullopt;
    try {
        application().jobs().launchLatest(
            live_control_job_, channel,
            [this, channel, image, options, extent, operation, pixels = live_control_pixels_] {
                const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
                engine::PipelineCallbacks callbacks;
                callbacks.interactive = true;
                callbacks.cancelled = [channel] { return channel->isCancelled(); };
                try {
                    if (pixels->source.bgr.empty())
                        *pixels = LiveControlPixels{engine::sourceImage(*image.document),
                                                    engine::analysisPixels(*image.document),
                                                    engine::grayPixels(*image.document)};
                    if (channel->isCancelled())
                        return;
                    auto document = *image.document;
                    document.image = pixels->source;
                    document.analysis_bgr = pixels->analysis;
                    document.gray = pixels->gray;
                    document.pixel_store.reset();
                    operation(document, image.page);
                    if (channel->isCancelled())
                        return;
                    engine::setCustomCrop(document, image.page, extent);
                    auto rendering = options;
                    rendering.crop.clear();
                    rendering.extra_crop_margin = 0;
                    rendering.diagnostic = false;
                    PreparedPreview preview{engine::renderPreview(document, image.page, rendering,
                                                                  {1000, 1200}, callbacks)};
                    preview.canvas.page_mask.release();
                    preview.rgb = dewarper::gui::displayRgb(preview);
                    postUiCall(channel, [this, image, options, preview = std::move(preview)] {
                        const auto &state = document_->state;
                        if (!closing_ && liveControlPreviewsEnabled() && editing_control_points_ &&
                            !state.images.empty() && displayed_page_ == previewKey(image) &&
                            state.current().document == image.document &&
                            sameRendering(options, previewRendering(
                                                       state.current().renderOptions(image.page))))
                            canvas_->setLiveControlPreview(preview);
                    });
                } catch (const engine::OperationCancelled &) {
                } catch (const std::exception &) {
                    postUiCall(channel, [this] { canvas_->clearLiveControlPreview(); });
                }
            });
    } catch (const std::exception &) {
        cancelControlPreview();
    }
}

void EditorFrame::cancelControlPreview() {
    if (live_control_channel_)
        live_control_channel_->disconnect();
    live_control_channel_.reset();
    live_control_pixels_.reset();
    if (canvas_)
        canvas_->clearLiveControlPreview();
}

void EditorFrame::movePoint(std::uint64_t id, cv::Point2d position) {
    const auto &points = controls();
    const auto point = std::find_if(points.begin(), points.end(),
                                    [id](const auto &control) { return control.id == id; });
    const bool corner = point != points.end() && point->music_corner >= 0;
    const bool guide = point != points.end() && engine::straightGuidePoint(*point);
    if (corner || guide)
        position = documentPlace(position);
    edit(corner  ? _("Move Corner")
         : guide ? _("Move Guide Point")
                 : _("Move Staff Point"),
         [id, position](engine::Document &document, std::size_t page) {
             engine::moveControlPoint(document, page, id, position);
         });
}

void EditorFrame::movePoints(const std::vector<std::uint64_t> &ids, cv::Point2d offset) {
    std::vector<std::pair<std::uint64_t, cv::Point2d>> positions;
    for (const auto &control : controls())
        if (control.music_corner < 0 &&
            std::find(ids.begin(), ids.end(), control.id) != ids.end()) {
            const auto to = control.position + offset;
            positions.emplace_back(control.id,
                                   engine::straightGuidePoint(control) ? documentPlace(to) : to);
        }
    edit(_("Move Staff Points"), [positions](engine::Document &document, std::size_t page) {
        engine::moveControlPointsTo(document, page, positions);
    });
}

bool EditorFrame::musicCornerCorrected(int corner) const {
    const auto &state = document_->state;
    if (state.images.empty())
        return false;
    const auto &image = state.current();
    return engine::musicCornerCorrected(*image.document, image.page, corner);
}

void EditorFrame::resetPoint(std::uint64_t id) {
    edit(_("Reset Corner"), [id](engine::Document &document, std::size_t page) {
        engine::resetControlPoint(document, page, id);
    });
}

void EditorFrame::straightenGuide(int id) {
    if (!canEditCorrections() || !canvas_->canStraightenGuide(id))
        return;
    canvas_->selectGuideEndpoint(id);
    edit(_("Straighten Guide"), [id](engine::Document &document, std::size_t page) {
        engine::straightenGuide(document, page, id);
    });
}

void EditorFrame::resetGuide(int id) {
    edit(_("Reset Guide"), [id](engine::Document &document, std::size_t page) {
        engine::resetGuide(document, page, id);
    });
}

bool EditorFrame::guideResettable(int id) const {
    const auto &state = document_->state;
    if (state.images.empty())
        return false;
    const auto &image = state.current();
    try {
        return image.document && image.page < image.document->pages.size() &&
               engine::guideResettable(*image.document, image.page, id);
    } catch (const std::exception &) {
        return false;
    }
}

void EditorFrame::addGuide(cv::Point2d from, cv::Point2d to, int axis, bool horizontal) {
    from = documentPlace(from);
    to = documentPlace(to);
    edit(
        horizontal ? _("Add Horizontal Guide") : _("Add Vertical Guide"),
        [from, to, axis](engine::Document &document, std::size_t page) {
            engine::addGuide(document, page, from, to, axis);
        },
        true);
}

void EditorFrame::addGuidePoint(int id, cv::Point2d position) {
    position = documentPlace(position);
    edit(
        _("Add Point to Guide"),
        [id, position](engine::Document &document, std::size_t page) {
            engine::addGuidePoint(document, page, id, position);
        },
        true);
}

void EditorFrame::moveGuide(int id, cv::Point2d offset) {
    cv::Point2d middle;
    int count = 0;
    for (const auto &control : controls())
        if (control.guide_id == id && engine::straightGuidePoint(control)) {
            middle += control.position;
            ++count;
        }
    if (count) {
        middle /= count;
        offset = documentPlace(middle + offset) - documentPlace(middle);
    }
    edit(_("Move Guide"), [id, offset](engine::Document &document, std::size_t page) {
        engine::moveGuide(document, page, id, offset);
    });
}

void EditorFrame::bendMusicSide(int side, cv::Point2d from, cv::Point2d to) {
    from = documentPlace(from);
    to = documentPlace(to);
    edit(_("Bend Side"), [side, from, to](engine::Document &document, std::size_t page) {
        engine::bendMusicSide(document, page, side, from, to);
    });
}

void EditorFrame::removeGuide(int id) {
    edit(_("Delete Guide"), [id](engine::Document &document, std::size_t page) {
        engine::removeGuide(document, page, id);
    });
}

void EditorFrame::removePoint(std::uint64_t id) {
    const auto &points = controls();
    const auto point = std::find_if(points.begin(), points.end(),
                                    [id](const auto &control) { return control.id == id; });
    const bool guide = point != points.end() && engine::straightGuidePoint(*point);
    edit(guide ? _("Delete Point") : _("Delete Staff Point"),
         [id](engine::Document &document, std::size_t page) {
             engine::removeControlPoint(document, page, id);
         });
}

void EditorFrame::removePoints(const std::vector<std::uint64_t> &ids) {
    edit(_("Delete Staff Points"), [ids](engine::Document &document, std::size_t page) {
        engine::removeControlPoints(document, page, ids);
    });
}

void EditorFrame::resetControlPoints() {
    edit(_("Reset Staff Points"), [](engine::Document &document, std::size_t page) {
        engine::resetControlPoints(document, page);
    });
}

void EditorFrame::clearControlPoints() {
    edit(_("Delete All Staff Points"), [](engine::Document &document, std::size_t page) {
        engine::clearControlPoints(document, page);
    });
}

void EditorFrame::addPerspectiveRectangle() {
    edit(
        _("Add Perspective Rectangle"),
        [](engine::Document &document, std::size_t page) {
            engine::addPerspectiveRectangle(document, page);
        },
        true);
}

void EditorFrame::removePerspectiveRectangle() {
    edit(_("Delete Perspective Rectangle"), [](engine::Document &document, std::size_t page) {
        engine::removePerspectiveRectangle(document, page);
    });
}

void EditorFrame::resetPerspectiveRectangle() {
    edit(_("Reset Perspective Rectangle"), [](engine::Document &document, std::size_t page) {
        engine::resetPerspectiveRectangle(document, page);
    });
}

const PageFoldsView *EditorFrame::pageFolds() const {
    const auto &state = document_->state;
    if (!page_folds_ || state.images.empty())
        return nullptr;
    const auto &image = state.current();
    if (!image.document || page_folds_->document.lock() != image.document ||
        page_folds_->page != image.page)
        return nullptr;
    if (auto *view = laggingView())
        return view->foldsShown(page_folds_);
    return page_folds_.get();
}

std::optional<dewarper::gui::FoldShape>
EditorFrame::changingBoundary(const engine::Document &picture) const {
    const auto &state = document_->state;
    if (!editing_control_points_ || state.images.empty() || !pageChanging())
        return std::nullopt;
    const auto &image = state.current();
    auto boundary = image.document->options.boundary;
    for (const auto &correction : state.corrections)
        if (correction.image == sourceKey(*image.document) && correction.page == kWholeImage &&
            correction.copy->copied[copy_setting::PageMode])
            boundary = correction.copy->analysis.boundary;
    if (!boundary || boundary->points.empty() || boundary == picture.options.boundary)
        return std::nullopt;
    const std::vector<engine::BoundingFold> line{
        {engine::detail::boundaryLine(picture, *boundary), -1, {}}};
    const auto page = std::min(image.page, picture.pages.size() - 1);
    return dewarper::gui::FoldShape{engine::pageFoldLines(picture, page, line).front(),
                                    engine::pageFoldControlPoints(picture, page, line).front()};
}

bool EditorFrame::pageFoldsEditable() const { return canEditCorrections() && pageFolds(); }

bool EditorFrame::onPageBoundary(std::size_t fold) const {
    const auto *folds = pageFolds();
    return folds && folds->boundary == fold;
}

void EditorFrame::refreshPageFolds() {
    const auto &state = document_->state;
    if (closing_ || busy_ || loading_project_ || state.images.empty() || selectedPendingImage() ||
        !displayed_page_ || *displayed_page_ != previewKey(state.current()))
        return;
    if (editing_preview_requested_ && editingPreviewMatches(*editing_preview_requested_))
        return;
    const auto &image = state.current();
    const bool asked =
        page_folds_asked_.lock() == image.document && page_folds_asked_page_ == image.page;
    const bool retry = asked && !page_folds_channel_ && page_folds_failures_ == 1;
    if (!image.document || sourceIsMissing(image.document->source_path) || pageFolds() ||
        (asked && !retry))
        return;
    if (!asked)
        page_folds_failures_ = 0;
    page_folds_asked_ = image.document;
    page_folds_asked_page_ = image.page;
    if (page_folds_channel_)
        page_folds_channel_->disconnect();
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    page_folds_channel_ = channel;
    if (!page_folds_job_)
        page_folds_job_ = std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
    try {
        application().jobs().launchLatest(
            page_folds_job_, channel,
            [channel, document = image.document, page = image.page, previews = state.previews] {
                const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
                engine::PipelineCallbacks callbacks;
                callbacks.cancelled = [channel] { return channel->isCancelled(); };
                std::shared_ptr<const PageFoldsView> view;
                try {
                    view = dewarper::gui::pageFoldsView(document, page, callbacks, previews);
                } catch (const engine::OperationCancelled &) {
                    return;
                }
                postPayload(channel, kPageFoldsFound, view);
            });
    } catch (const std::exception &error) {
        channel->disconnect();
        page_folds_channel_.reset();
        page_folds_asked_.reset();
        recordWarning(
            wxString::Format(_("Could not start page-fold preparation: %s"), errorText(error)));
    }
}

void EditorFrame::pageFoldsFound(wxThreadEvent &event) {
    if (!page_folds_channel_ || !page_folds_channel_->accepts(event))
        return;
    page_folds_channel_.reset();
    auto folds = event.GetPayload<std::shared_ptr<const PageFoldsView>>();
    if (folds->failed && ++page_folds_failures_ == 1)
        return;
    page_folds_ = std::move(folds);
    canvas_->refreshAccessibility();
    canvas_->Refresh();
}

void EditorFrame::addPageFold(cv::Point2d position) {
    position = documentPlace(position);
    edit(_("Add Page Fold"), [position](engine::Document &document, std::size_t page) {
        engine::addPageFold(document, page, position);
    });
}

void EditorFrame::addPageFoldInView() {
    if (!pageFoldsEditable() || pageFolds()->own >= engine::kMaximumPageFolds)
        return;
    const auto at = canvas_->commandPosition();
    if (!at)
        return;
    showControlPoints();
    addPageFold(*at);
}

void EditorFrame::addPageFoldPoint(std::size_t fold, cv::Point2d position) {
    position = documentPlace(position);
    edit(onPageBoundary(fold) ? _("Add Point to Page Boundary") : _("Add Point to Page Fold"),
         [fold, position](engine::Document &document, std::size_t page) {
             engine::addPageFoldPoint(document, page, fold, position);
         });
}

void EditorFrame::movePageFoldPoint(std::size_t fold, std::size_t point, cv::Point2d position) {
    position = documentPlace(position);
    edit(onPageBoundary(fold) ? _("Move Page Boundary Point") : _("Move Page Fold Point"),
         [fold, point, position](engine::Document &document, std::size_t page) {
             engine::movePageFoldPoint(document, page, fold, point, position);
         });
}

void EditorFrame::removePageFoldPoint(std::size_t fold, std::size_t point) {
    edit(onPageBoundary(fold) ? _("Delete Page Boundary Point") : _("Delete Page Fold Point"),
         [fold, point](engine::Document &document, std::size_t page) {
             engine::removePageFoldPoint(document, page, fold, point);
         });
}

void EditorFrame::straightenPageFold(std::size_t fold) {
    edit(onPageBoundary(fold) ? _("Straighten Page Boundary") : _("Straighten Page Fold"),
         [fold](engine::Document &document, std::size_t page) {
             engine::straightenPageFold(document, page, fold);
         });
}

void EditorFrame::movePageFold(std::size_t fold, cv::Point2d from, cv::Point2d to) {
    from = documentPlace(from);
    to = documentPlace(to);
    edit(onPageBoundary(fold) ? _("Move Page Boundary") : _("Move Page Fold"),
         [fold, from, to](engine::Document &document, std::size_t page) {
             engine::movePageFold(document, page, fold, from, to);
         });
}

void EditorFrame::tiltPageFold(std::size_t fold, cv::Point2d pivot, cv::Point2d from,
                               cv::Point2d to) {
    pivot = documentPlace(pivot);
    from = documentPlace(from);
    to = documentPlace(to);
    edit(onPageBoundary(fold) ? _("Tilt Page Boundary") : _("Tilt Page Fold"),
         [fold, pivot, from, to](engine::Document &document, std::size_t page) {
             engine::tiltPageFold(document, page, fold, pivot, from, to);
         });
}

void EditorFrame::removePageFold(std::size_t fold) {
    const bool manual = document_->state.current().document->options.boundary.has_value();
    edit(manual && onPageBoundary(fold) ? _("Delete Page Boundary") : _("Delete Page Fold"),
         [fold](engine::Document &document, std::size_t page) {
             engine::removePageFold(document, page, fold);
         });
}

void EditorFrame::splitPages(std::optional<cv::Point2d> position) {
    if (position)
        position = documentPlace(*position);
    edit(_("Split into Two Pages"), [position](engine::Document &document, std::size_t page) {
        engine::splitPages(document, page, position);
    });
}

void EditorFrame::removePageFolds() {
    if (!pageFoldsEditable())
        return;
    edit(pageFolds()->own > 1 ? _("Delete Page Folds") : _("Delete Page Fold"),
         [](engine::Document &document, std::size_t page) {
             engine::removePageFolds(document, page);
         });
}

void EditorFrame::resetPageFolds() {
    if (!pageFoldsEditable())
        return;
    edit(_("Reset Page Fold"), [](engine::Document &document, std::size_t page) {
        engine::resetPageFolds(document, page);
    });
}

void EditorFrame::addPoint(cv::Point2d position) {
    if (canvas_->staffPointsLocked())
        return;
    edit(
        _("Add Staff Point"),
        [position](engine::Document &document, std::size_t page) {
            engine::addControlPoint(document, page, position);
        },
        true);
}

void EditorFrame::resumeControlPreview() {
    if (!editing_control_points_ || !editablePage() || canvas_->showsControlPointPreview())
        return;
    if (!showEditingPreview()) {
        canvas_->setLoading(true);
        prepareEditingPreview();
    }
}

void EditorFrame::showControlPoints() {
    if (!editing_control_points_)
        toggleControlEditing();
}
} // namespace dewarper::app
