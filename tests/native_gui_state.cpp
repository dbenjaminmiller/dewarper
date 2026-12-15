#include "../src/gui/project_recovery.hpp"
#include "../src/gui/project_tasks.hpp"
#include "../src/gui/recovery_write.hpp"
#include "../src/gui/project_writer.hpp"
#include "../src/gui/settings_merge.hpp"
#include "../src/gui/settings_copy.hpp"
#include "../src/gui/editor_history.hpp"
#include "../src/gui/settings_flush.hpp"
#include "../src/gui/default_settings.hpp"
#include "../src/gui/bitmap_memory.hpp"
#include "../src/gui/frame_previews.hpp"
#include "../src/gui/settings_editor.hpp"
#include "../src/gui/preview_publication.hpp"
#include "../src/gui/project_files.hpp"
#include "../src/gui/source_availability.hpp"
#include <wx/init.h>
#include <wx/fileconf.h>
#include <fstream>
#include <iostream>
#include <future>
#include <climits>

using namespace dewarper;
using namespace dewarper::gui;
namespace fs = std::filesystem;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
class TestSettingsConfig final {
  public:
    explicit TestSettingsConfig(wxConfigBase &config) {
        closeSettingsFlush();
        previous_ = wxConfigBase::Set(&config);
        settingsChanged();
    }
    ~TestSettingsConfig() {
        closeSettingsFlush();
        wxConfigBase::Set(previous_);
        settingsChanged();
    }

  private:
    wxConfigBase *previous_;
};
void write(const fs::path &path, const std::string &text) {
    std::ofstream output(path);
    output << text;
    if (!output)
        throw std::runtime_error("could not write recovery fixture");
}
void numericValues(const fs::path &root) {
    for (const auto value : {1.23456789012345, 1e-17, 1e17, std::nextafter(1., 2.)}) {
        double parsed = 0.;
        require(canonicalNumber(value).ToCDouble(&parsed) && parsed == value,
                "canonical numeric text changed a finite double");
    }
    require(canonicalNumber(0.7) == "0.7" && canonicalNumber(1.1) == "1.1" &&
                canonicalNumber(1.) == "1" && canonicalNumber(0.1 + 0.7) == "0.7999999999999999" &&
                canonicalNumber(0.1 + 0.2) == "0.30000000000000004" &&
                canonicalNumber(std::nextafter(1., 2.)) == "1.0000000000000002",
            "canonical numeric text was not the shortest that reads back the same");
    require(signedWholeNumber("-20") == -20 && signedWholeNumber("-2147483648") == INT_MIN &&
                signedWholeNumber("2147483647") == INT_MAX && !signedWholeNumber("2147483648") &&
                !signedWholeNumber("-2147483649") && !signedWholeNumber("1.5") &&
                !signedWholeNumber("-"),
            "signed crop-coordinate parsing changed its bounds or accepted an incomplete value");
    require(boundedInteger(INT_MIN) == INT_MIN && boundedInteger(INT_MAX) == INT_MAX &&
                !boundedInteger(double(INT_MAX) + 1.) && !boundedInteger(double(INT_MIN) - 1.) &&
                !boundedInteger(1e300) && !boundedInteger(-1e300) && !boundedInteger(0.5) &&
                !boundedInteger(std::numeric_limits<double>::infinity()) &&
                !boundedInteger(std::numeric_limits<double>::quiet_NaN()),
            "pixel integer conversion narrowed an unrepresentable value");
    const auto file = root / "precise-defaults.ini";
    const double precise = std::nextafter(1.23456789012345, 2.);
    {
        wxFileConfig config("", "", wxString::FromUTF8(file.string().c_str()), "",
                            wxCONFIG_USE_LOCAL_FILE);
        const TestSettingsConfig settings(config);
        default_settings_detail::persist("Scale", precise);
        require(loadDefaultRendering().scale == precise, "Defaults changed a saved ratio");
        config.Flush();
    }
    {
        wxFileConfig config("", "", wxString::FromUTF8(file.string().c_str()), "",
                            wxCONFIG_USE_LOCAL_FILE);
        const TestSettingsConfig settings(config);
        require(loadDefaultRendering().scale == precise, "Defaults lost digits after reopening");
    }
}

void pendingSettingsCopies() {
    using namespace copy_setting;
    BatchProject project;
    ProjectDefaults defaults;
    defaults.analysis.page_count = 2;
    defaults.rendering.width = 900;
    defaults.rendering.height = 1.25;
    initializeProjectDefaults(project, defaults);
    PendingImage pending;
    pending.source = "waiting.tif";
    pending.inspected = true;
    const auto token = pending.applied_settings;
    SettingsCopy copy;
    copy.copied[OutputScale] = copy.copied[CropMargin] = true;
    copy.rendering.scale = 2;
    copy.rendering.extra_crop_margin = 17;
    require(!copyPendingSettings(project, pending, copy), "render copy restarted analysis");
    require(!pending.applied_settings && pending.draft &&
                draftRendering(*pending.draft, "").scale == 2 && pending.draft->width == "900" &&
                draftRendering(*pending.draft, "").height == 1.25 && pending.draft->pages == 2,
            "fresh waiting fields did not follow copied settings or retained defaults");
    require(pending.extra_crop_margin == 17 && pending.export_geometry->scale == 2,
            "pending rendering overrides were not recorded");
    auto document = std::make_shared<Document>();
    document->source_path = pending.source;
    document->pages.resize(2);
    ProjectImage corrected(document);
    project.pending_images = {pending};
    require(mergeCorrectedImage(project, corrected, token),
            "render-only copy rejected an in-flight correction");
    for (std::size_t page = 0; page < 2; ++page)
        require(project.images.back().renderOptions(page).scale == 2 &&
                    project.images.back().renderOptions(page).extra_crop_margin == 17,
                "waiting settings did not reach both corrected pages");
    project.pending_images = {pending};
    require(!mergeCorrectedImage(project, corrected, token) && project.images.size() == 1,
            "an image the project held was merged into it again");
    project.images.clear();

    pending.draft->width = "unfinished";
    pending.draft->music = 2;
    copy.copied.fill(false);
    copy.copied[Music] = true;
    copy.analysis.music = true;
    require(copyPendingSettings(project, pending, copy), "changed analysis did not restart");
    require(pending.draft->music == 1 && pending.draft->width == "unfinished" &&
                pending.applied_settings->width == "900",
            "copy damaged unticked edits or promoted them to applied settings");
    const auto applied = settingsJson(*pending.applied_settings);
    require(!copyPendingSettings(project, pending, copy) &&
                settingsJson(*pending.applied_settings) == applied,
            "unchanged analysis unnecessarily invalidated the worker");
    project.pending_images = {pending};
    require(!mergeCorrectedImage(project, corrected, token),
            "stale analysis result overwrote copied settings");
    require(mergeCorrectedImage(project, corrected, pending.applied_settings),
            "replacement correction was rejected");

    copy.copied.fill(false);
    copy.copied[OutputWidth] = true;
    copy.rendering.width = 1200;
    require(!copyPendingSettings(project, pending, copy) &&
                settingsJson(*pending.applied_settings) == applied &&
                pending.draft->width == "1200",
            "export copy changed a concrete worker token or left its draft stale");
    copy.applied = 3;
    copy.pending = 2;
    require(settingsCopySummary(copy) ==
                "Copied settings to 3 pages and 2 images awaiting processing.",
            "mixed completion omitted waiting images");
    copy.applied = 0;
    copy.pending = 1;
    require(settingsCopySummary(copy) == "Saved settings for 1 image awaiting processing.",
            "pending-only completion promised automatic processing");
    copy.applied = 1;
    copy.pending = 0;
    require(settingsCopySummary(copy) == "Copied settings to 1 page.",
            "ready-only completion changed");
}
void exportOutcomes() {
    ExportBatch batch;
    batch.all_images = true;
    batch.plan.jobs.resize(2);
    batch.remaining = 2;
    ExportOutcome partial;
    partial.files = {"already-written-page-A.png"};
    partial.skipped = true;
    partial.cancelled = true;
    const dewarper::SourceKey spread{"spread.tif", 0};
    batch.record(partial, spread, "spread.tif", {dewarper::Message::verbatim("partial output")});
    require(batch.files == partial.files && batch.skipped == 0 && batch.count == 0 &&
                batch.pages == 0,
            "partial export lost its file or counted a cancellation twice");
    require(!batch.finishTask(TaskOutcome::Stopped) && batch.skipped == 1,
            "stopped export did not wait for its sibling task");
    ExportOutcome complete;
    complete.files = {"complete.png"};
    batch.record(complete, {"complete.tif", 0}, "complete.tif", {});
    require(batch.finishTask(TaskOutcome::Done) && !batch.completelyExported(),
            "partial export was reported as entirely successful");
    batch.retry(0);
    require(batch.remaining == 1 && batch.skipped == 0 && batch.retry_jobs.count(0),
            "export retry lost terminal accounting or output reservation state");
    require(batch.finishTask(TaskOutcome::Failed) && batch.skipped == 1 &&
                batch.files.size() == 2 && !batch.completelyExported(),
            "exceptional retry failure lost files or armed complete export");
    require(batch.takeNotices().warnings ==
                    ExportBatch::ImageWarnings{
                        {spread, dewarper::Message::verbatim("partial output")}} &&
                batch.takeNotices().warnings.empty(),
            "export warnings were dropped, delivered twice or lost their image");
    ExportBatch successful;
    successful.all_images = true;
    successful.plan.jobs.resize(1);
    successful.remaining = 1;
    successful.record(complete, {"complete.tif", 0}, "complete.tif", {});
    require(successful.finishTask(TaskOutcome::Done) && successful.completelyExported(),
            "complete export no longer qualifies for successful completion");
    ExportBatch pages;
    pages.plan.jobs.resize(2);
    pages.remaining = 2;
    ExportOutcome both_pages;
    both_pages.files = {"spread_a.tif", "spread_b.tif"};
    pages.record(both_pages, spread, "spread.tif", {});
    pages.record(complete, {"complete.tif", 0}, "complete.tif", {});
    require(pages.count == 2 && pages.pages == 3,
            "the export's page images were counted as its images");
    require(dewarper::exportSummary(pages.pages, 0, {}).english() == "Exported 3 images.",
            "the export summary did not count the page images written");
}

void recoveryWrites() {
    RecoveryWriteState writes;
    const auto first = *writes.begin(7);
    require(!writes.begin(7), "the same recovery revision was queued twice");
    require(writes.finish(first, false) && writes.ready(7), "failed revision was marked saved");
    require(writes.retryDelayMilliseconds() == 5000, "first retry delay changed");
    for (const int delay : {10000, 20000, 40000, 60000, 60000}) {
        const auto retry = *writes.begin(7);
        require(!writes.finish(first, true), "older attempt completed a newer retry");
        require(writes.finish(retry, false), "retry did not complete");
        require(writes.retryDelayMilliseconds() == delay, "retry backoff was not bounded");
    }
    const auto success = *writes.begin(7);
    require(writes.finish(success, true) && !writes.ready(7) && writes.ready(8),
            "success lost edits made during the write");
    require(writes.failures() == 0, "success did not reset retry backoff");
    const auto obsolete = *writes.begin(8);
    writes.discard(8);
    const auto next = *writes.begin(9);
    require(!writes.finish(obsolete, false), "old failure resurrected a discarded recovery");
    require(writes.finish(next, true), "old completion disturbed a newer write");
    const auto replaced = *writes.begin(10);
    const auto newest = *writes.begin(11);
    require(!writes.finish(replaced, false), "superseded recovery armed a retry");
    require(writes.finish(newest, true) && !writes.ready(11), "newest recovery was not recorded");
}
void historyEntries() {
    EditorHistory history;
    EditorState state;
    state.gui_state["value"] = 1;
    history.markSaved();
    history.record(state, "First edit");
    state.gui_state["value"] = 2;
    require(history.modified() && history.undoAction() == "First edit",
            "history lost edit identity");
    const auto restored = history.undoSnapshot();
    history.acceptUndo(state);
    require(!history.modified() && restored.gui_state["value"] == 1 &&
                history.redoAction() == "First edit",
            "undo did not restore saved position and label");
    state = restored;
    const auto redone = history.redoSnapshot();
    history.acceptRedo(state);
    require(history.modified() && redone.gui_state["value"] == 2, "redo lost its snapshot");
    history.changedOutsideHistory();
    history.forEachSnapshot([](EditorState &entry) { entry.gui_state["imported"] = true; });
    require(history.undoSnapshot().gui_state["imported"] == true,
            "history import merge skipped a snapshot");
    history.acceptUndo(redone);
    history.record(state, "Replacement");
    require(!history.canRedo() && history.undoAction() == "Replacement",
            "new edit retained obsolete redo");
    require(history.retainedBytes() == history.reconciledBytes(),
            "incremental history accounting differs from a full scan");
    const auto before = history.retainedBytes();
    require(before > 0, "history storage was not accounted");
    history.clear();
    require(!history.canUndo() && !history.canRedo() && history.retainedBytes() <= before,
            "clearing history retained entries");
    auto document = std::make_shared<Document>();
    document->pages.resize(1);
    document->pages[0].controls.resize(100);
    const ProjectImage image(document);
    HistoryMemory shared, separate;
    shared.image(image);
    shared.image(image);
    separate.image(image);
    separate.image(ProjectImage(std::make_shared<Document>(*document)));
    require(separate.bytes() > shared.bytes(),
            "shared documents were counted repeatedly in history");
}
void pendingCorrections() {
    EditorState state;
    const auto add_image = [&](const char *source, std::size_t pages) {
        auto document = std::make_shared<Document>();
        document->source_path = source;
        document->pages.resize(pages);
        state.images.emplace_back(document);
    };
    add_image("music.tif", 1);
    add_image("spread.tif", 2);
    const auto correction = [&](const char *source, std::size_t page,
                                SettingsCopy::Operation operation) {
        auto copy = std::make_shared<SettingsCopy>();
        copy->operation = operation;
        state.corrections.push_back({newCorrectionId(), {source, 0}, page, copy});
        return copy;
    };
    auto import = correction("music.tif", 0, SettingsCopy::Operation::CopySettings);
    import->import = true;
    import->copied[copy_setting::Music] = import->copied[copy_setting::AnalysisSize] = true;
    import->analysis.music = true;
    import->analysis.analysis_size = 2048;
    auto mode = correction("spread.tif", kWholeImage, SettingsCopy::Operation::CopySettings);
    mode->copied[copy_setting::PageMode] = mode->copied[copy_setting::Rotation] = true;
    mode->copied[copy_setting::CropMode] = true;
    mode->analysis.page_count = 1;
    mode->delete_boundary = true;
    mode->rendering.quarter_turns = 3;
    mode->rendering.width = 1200;
    mode->crop_mode = 4;
    mode->chosen[{"spread.tif", 0}] = {1};
    correction("spread.tif", 1, SettingsCopy::Operation::CorrectAgain);
    correction("removed.tif", 0, SettingsCopy::Operation::CorrectAgain);
    correction("music.tif", 4, SettingsCopy::Operation::ResetControlPoints);
    state.storeDrafts();
    require(state.gui_state.at("pending_corrections").size() == 5,
            "the corrections still to be made were not saved");
    auto saved = static_cast<const Project &>(state);
    saved.gui_state = nlohmann::json::parse(state.gui_state.dump());
    auto damaged = saved.gui_state.at("pending_corrections").at(0);
    damaged["analysis"]["analysis_size"] = "12";
    saved.gui_state["pending_corrections"].push_back(damaged);
    const EditorState restored(saved);
    require(restored.corrections.size() == 3,
            "a correction of no image, of no page, or a damaged one was read");
    const auto &first = restored.corrections[0], &second = restored.corrections[1],
               &third = restored.corrections[2];
    require(first.image == SourceKey{"music.tif", 0} && first.page == 0 && first.copy->import &&
                first.copy->operation == SettingsCopy::Operation::CopySettings &&
                first.copy->copied[copy_setting::Music] &&
                first.copy->copied[copy_setting::AnalysisSize] &&
                !first.copy->copied[copy_setting::Crinkles] && first.copy->analysis.music == true &&
                first.copy->analysis.analysis_size == 2048 && first.id != state.corrections[0].id,
            "an Import change still to be made did not read back as it was saved");
    require(second.page == kWholeImage && second.copy->analysis.page_count == 1 &&
                second.copy->delete_boundary && !first.copy->delete_boundary &&
                second.copy->copied[copy_setting::PageMode] &&
                second.copy->rendering.quarter_turns == 3 && second.copy->rendering.width == 1200 &&
                second.copy->crop_mode == 4 &&
                second.copy->chosen.at({"spread.tif", 0}) == std::set<std::size_t>{1},
            "a page mode change still to be made did not read back as it was saved");
    require(third.page == 1 && third.copy->operation == SettingsCopy::Operation::CorrectAgain,
            "Correct Again still to be made did not read back as it was saved");
    auto done = restored;
    done.corrections.clear();
    done.storeDrafts();
    const EditorState older(static_cast<const Project &>(done));
    require(!done.gui_state.contains("pending_corrections") && older.corrections.empty(),
            "a project without corrections still to be made saved or read some");
}

void draftSourceIndex() {
    EditorState state;
    for (std::size_t i = 0; i < 2001; ++i) {
        auto document = std::make_shared<Document>();
        document->source_path = std::to_string(i / 3) + ".tif";
        document->source_frame = i % 3;
        document->pages.resize(1);
        state.images.emplace_back(document);
        auto draft = settingsDraftOf(document->options, {});
        draft.scale = std::to_string(i + 1);
        state.drafts[{sourceKey(*document), 1, 0}] = std::move(draft);
    }
    state.images.push_back(state.images.front());
    state.drafts[{{"removed.tif", 0}, 1, 0}] = {};
    const auto start = std::chrono::steady_clock::now();
    std::size_t linear_sum = 0;
    for (const auto &[key, draft] : state.drafts)
        if (const auto found = state.imageOf(std::get<0>(key)))
            linear_sum += *found;
    const auto indexed_start = std::chrono::steady_clock::now();
    const auto indices = state.sourceIndices();
    std::size_t indexed_sum = 0;
    for (const auto &[key, draft] : state.drafts)
        if (const auto found = EditorState::imageIndex(indices, std::get<0>(key)))
            indexed_sum += *found;
    const auto end = std::chrono::steady_clock::now();
    require(linear_sum == indexed_sum && indices.size() == 2001 &&
                EditorState::imageIndex(indices, {"0.tif", 0}) == 0,
            "draft lookup changed first-source or frame identity");
    state.storeDrafts();
    EditorState restored(static_cast<const Project &>(state));
    auto expected = state.drafts;
    expected.erase({{"removed.tif", 0}, 1, 0});
    require(restored.drafts.size() == expected.size(),
            "draft conversion lost a source or retained a removed source");
    for (const auto &[key, draft] : expected)
        require(settingsJson(restored.drafts.at(key)) == settingsJson(draft),
                "indexed draft conversion changed field text or source identity");
    std::cout << "draft lookup 2001 sources: linear "
              << std::chrono::duration<double, std::milli>(indexed_start - start).count()
              << " ms; indexed "
              << std::chrono::duration<double, std::milli>(end - indexed_start).count() << " ms\n";
}

void historyAccountingProfile() {
    EditorState state;
    for (int i = 0; i < 2001; ++i) {
        auto document = std::make_shared<Document>();
        document->source_path = std::to_string(i) + ".tif";
        document->pages.resize(1);
        document->pages[0].controls.resize(32);
        state.images.emplace_back(document);
    }
    EditorHistory history;
    const auto started = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) {
        state.gui_state["edit"] = i;
        history.record(state, "Edit");
    }
    const auto incremental = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i)
        require(history.retainedBytes() == history.reconciledBytes(),
                "large history accounting differs from full reconciliation");
    const auto reconciled = std::chrono::steady_clock::now();
    for (int i = 0; i < 60; ++i)
        history.acceptUndo(state);
    require(history.retainedBytes() == history.reconciledBytes(), "undo changed memory accounting");
    history.forEachSnapshot(
        [](EditorState &entry) { entry.gui_state["background_import"] = "preserved"; });
    require(history.retainedBytes() == history.reconciledBytes(),
            "background merge changed memory accounting");
    for (int i = 0; i < 30; ++i)
        history.acceptRedo(state);
    history.record(state, "Replacement");
    require(history.retainedBytes() == history.reconciledBytes() && !history.canRedo(),
            "replacing redo lost incremental history ownership");
    std::cout << "history 2001 sources, 100 entries: append "
              << std::chrono::duration<double, std::milli>(incremental - started).count()
              << " ms; 100 full reconciliations "
              << std::chrono::duration<double, std::milli>(reconciled - incremental).count()
              << " ms\n";
}

void framePreviewAccounting() {
    PreviewPixelMemory memory;
    FramePreviews<int> rendered(memory), originals(memory);
    PreparedPreview first, second, third;
    first.bgr = cv::Mat(10, 20, CV_8UC3);
    first.rgb = first.bgr;
    second.bgr = cv::Mat(10, 20, CV_8UC3);
    third.bgr = cv::Mat(10, 20, CV_8UC3);
    rendered.set(1, first);
    rendered.set(1, rendered.at(1));
    require(rendered.at(1).bgr.data == first.bgr.data,
            "replacing a preview with itself invalidated its pixels");
    originals.set(1, first);
    require(memory.bytes() == 600, "shared preview planes or caches were counted twice");
    rendered.set(2, second);
    rendered.set(3, third);
    require(memory.bytes() == 1800 && rendered.logicalBytes() == 2400,
            "preview accounting missed independent buffers");
    rendered.touch(2);
    rendered.trim(1200, 1);
    require(rendered.count(1) && !rendered.count(2) && !rendered.count(3),
            "preview budget evicted its pin or retained stale buffers");
    require(memory.bytes() == 600, "evicted preview allocations stayed accounted");
    rendered.set(1, second);
    require(memory.bytes() == 1200,
            "replacement released a shared original still retained elsewhere");
    originals.clear();
    require(memory.bytes() == 600, "original release did not update shared preview accounting");
    rendered.clear();
    require(memory.bytes() == 0 && rendered.logicalBytes() == 0,
            "cleared previews retained accounting or pixels");
}

void numericDraftOwnership() {
    NumberEdits edits;
    const SettingsPage first{"book.tif", 1, 0, 2}, second{"book.tif", 1, 1, 2};
    edits.set(first, NumberSetting::Scale, "1.2500");
    edits.set(second, NumberSetting::Scale, "2");
    edits.set(first, NumberSetting::Height, "-");
    require(edits.find(first, NumberSetting::Scale)->text == "1.2500" &&
                edits.find(first, NumberSetting::Height)->text == "-" &&
                edits.find(second, NumberSetting::Scale)->text == "2",
            "numeric drafts lost complete or incomplete spelling or page identity");
    edits.erase(first, NumberSetting::Scale);
    require(!edits.find(first, NumberSetting::Scale) &&
                edits.find(second, NumberSetting::Scale)->text == "2",
            "committing one page discarded another page's draft");
    require(!OutputSizing::parse("-", "1", "") && !OutputSizing::parse("1", "1", "7") &&
                OutputSizing::parse("1.25", "1", "")->scale == 1.25,
            "output sizing accepted incomplete/invalid text or changed valid input");
    const SettingsPage whole{"book.tif", 1, 0, 1};
    edits.set(whole, NumberSetting::Scale, "1e");
    edits.set(first, NumberSetting::Scale, "1,5");
    require(edits.find(whole, NumberSetting::Scale)->text == "1e",
            "a spread draft replaced the retained whole-page spelling");
    require(edits.find(first, NumberSetting::Scale)->text == "1,5",
            "localized draft text was replaced by canonical formatting");
    RenderOptions baseline;
    baseline.crop_background = "paper";
    baseline.layer_crops = true;
    baseline.content_handwriting = true;
    baseline.extra_crop_margin = 10;
    baseline.quarter_turns = 3;
    auto draft = settingsDraftOf({}, baseline);
    draft.scale = "1.375";
    const auto applied = renderingWithDraft(baseline, draft);
    require(applied.scale == 1.375 && applied.crop_background == "paper" && applied.layer_crops &&
                applied.content_handwriting && applied.extra_crop_margin == 10 &&
                applied.quarter_turns == 3,
            "partial settings application lost untouched rendering choices");
}

void previewPublication() {
    const PreviewPage key{"page.tif", 0, 0}, other{"other.tif", 0, 0};
    auto document = std::make_shared<Document>();
    document->source_path = "page.tif";
    document->pages.resize(1);
    ProjectImage image(document);
    RenderOptions options;
    const auto decide = [&](PreviewPurpose purpose, const ProjectImage *current,
                            const RenderOptions &applied, bool pending, const PreviewPage &selected,
                            bool editing = false) {
        return previewDisposition(key, purpose, document, options, current, applied, pending,
                                  selected, editing);
    };
    require(decide(PreviewPurpose::Original, nullptr, options, true, key) ==
                    PreviewDisposition::Display &&
                decide(PreviewPurpose::Original, &image, options, true, key) ==
                    PreviewDisposition::Discard &&
                decide(PreviewPurpose::Original, nullptr, options, false, key) ==
                    PreviewDisposition::Discard,
            "raw preview eligibility ignored correction/removal state");
    require(decide(PreviewPurpose::Corrected, &image, options, false, key) ==
                    PreviewDisposition::Display &&
                decide(PreviewPurpose::Corrected, &image, options, false, other) ==
                    PreviewDisposition::Retain &&
                decide(PreviewPurpose::Corrected, &image, options, false, key, true) ==
                    PreviewDisposition::Retain,
            "corrected preview disturbed another page or editing context");
    auto changed = options;
    changed.extra_crop_margin = 42;
    require(decide(PreviewPurpose::Corrected, &image, changed, false, key) ==
                PreviewDisposition::Discard,
            "stale render options remained eligible");
    ProjectImage replaced(std::make_shared<Document>(*document));
    require(decide(PreviewPurpose::Corrected, &replaced, options, false, key) ==
                PreviewDisposition::Discard,
            "stale document geometry remained eligible");
}

void selectedSourceFirst(const fs::path &root) {
    const auto selected = root / "selected.tif", missing = root / "missing.tif";
    write(selected, "source");
    BatchProject project;
    for (const auto &path : {selected, missing}) {
        auto document = std::make_shared<Document>();
        document->source_path = path;
        project.images.emplace_back(document);
    }
    project.pending_images.push_back({missing, 1});
    const auto selected_ready = SourceAvailability::selectedFirst(project, selected);
    require(selected_ready.missing.empty() &&
                selected_ready.unchecked == std::set<fs::path>{missing},
            "opening inspected unrelated sources before selected-page publication");
    const auto selected_missing = SourceAvailability::selectedFirst(project, missing);
    require(selected_missing.missing == std::set<fs::path>{missing} &&
                selected_missing.unchecked == std::set<fs::path>{selected},
            "selected source availability was not checked or duplicate paths remained");
    require(selected_ready.warnings.empty() && selected_missing.warnings.empty(),
            "a source there, or missing, was warned about as one that cannot be examined");
#ifndef _WIN32
    const auto locked = root / "locked-folder";
    fs::create_directories(locked);
    const auto denied = locked / "denied.tif", unreadable = root / "unreadable.tif";
    write(denied, "source");
    write(unreadable, "source");
    BatchProject shut;
    for (const auto &path : {denied, unreadable}) {
        auto document = std::make_shared<Document>();
        document->source_path = path;
        shut.images.emplace_back(document);
    }
    fs::permissions(locked, fs::perms::none);
    fs::permissions(unreadable, fs::perms::none);
    const bool privileged = std::ifstream(unreadable).good();
    std::optional<SourceAvailability> folder_shut, file_shut;
    std::string failure;
    try {
        folder_shut = SourceAvailability::selectedFirst(shut, denied);
        file_shut = SourceAvailability::selectedFirst(shut, unreadable);
    } catch (const std::exception &error) {
        failure = error.what();
    }
    fs::permissions(locked, fs::perms::owner_all);
    fs::permissions(unreadable, fs::perms::owner_read | fs::perms::owner_write);
    require(failure.empty(), "a source that cannot be examined stopped the project's opening");
    const auto shut_out = [](const SourceAvailability &found, const fs::path &source) {
        return found.missing == std::set<fs::path>{source} && found.warnings.size() == 1 &&
               found.warnings[0].subject() == source.filename().u8string() &&
               found.warnings[0].english().find("permission was denied") != std::string::npos;
    };
    require(privileged || (shut_out(*folder_shut, denied) && shut_out(*file_shut, unreadable)),
            "a source that cannot be examined was not missing, or no warning said why");
#endif
}

void interruptedRestore(const fs::path &root) {
    const auto sessions = root / "interrupted";
    fs::remove_all(sessions);
    fs::create_directories(sessions);
    fs::path kept, described, folder;
    {
        RecoverySession session;
        session.open(sessions);
        require(session.active(), "a recovery session could not be opened");
        kept = session.file("project-1");
        described = kept;
        described.replace_extension(".json");
        folder = kept.parent_path();
        write(kept, "payload");
        write(described, recoveryAbout("/projects/restored.dewarper", "restored").dump());
        write(session.file("project-2"), "payload");
        fs::remove(session.file("project-2"));
        session.close();
    }
    require(fs::exists(kept) && fs::exists(described),
            "the session's end removed a recovery file that a restore left");
    RecoverySession next;
    next.open(sessions);
    const auto found = next.abandoned(sessions);
    require(found.size() == 1 && found[0].file == kept &&
                found[0].original == "/projects/restored.dewarper" && found[0].name == "restored",
            "a recovery file that a restore left was not offered at the next launch");
    next.discardAbandoned();
    next.close();
    require(!fs::exists(folder) && fs::is_empty(sessions),
            "a recovery file offered and declined stayed, or the sessions' folders did");
}

void bitmapAccounting() {
    wxBitmap bitmap(3, 4, 32), shared = bitmap, other(3, 4, 32);
    require(bitmap.IsOk() && other.IsOk(), "bitmap accounting fixture did not allocate");
    BitmapMemory memory;
    memory.add(bitmap);
    memory.add(shared);
    memory.add(wxBitmap{});
    require(memory.bytes() == 3 * 4 * 4, "shared thumbnail was counted twice");
    memory.add(other);
    require(memory.bytes() == 2 * 3 * 4 * 4, "independent thumbnail was not counted");
}
void settingsFlush(const fs::path &root) {
    class CountingConfig final : public wxFileConfig {
      public:
        explicit CountingConfig(const fs::path &path)
            : wxFileConfig("Dewarper-check", "", wxString::FromUTF8(path.u8string().c_str()), "",
                           wxCONFIG_USE_LOCAL_FILE) {}
        bool Flush(bool = false) override {
            ++flushes;
            return true;
        }
        int flushes = 0;
    } config(root / "debounced-settings.ini");
    const TestSettingsConfig settings(config);
    for (int value : {1, 2, 3}) {
        config.Write("value", value);
        scheduleSettingsFlush();
    }
    require(config.flushes == 0 && config.ReadLong("value", 0) == 3,
            "debounce delayed in-memory settings or flushed every edit");
    flushSettings();
    require(config.flushes == 1, "closing preferences did not flush the latest edit once");
    scheduleSettingsFlush();
    closeSettingsFlush();
    require(config.flushes == 2, "application exit did not flush pending settings");
}
void orientationDefault(const fs::path &root) {
    wxFileConfig config("Dewarper-check", "",
                        wxString::FromUTF8((root / "orientation.ini").u8string().c_str()), "",
                        wxCONFIG_USE_LOCAL_FILE);
    const TestSettingsConfig settings(config);
    const auto key = default_settings_detail::key;
    for (const bool detect : {true, false}) {
        config.Write(key("DetectOrientation"), detect);
        upgradeOrientationDefault();
        require(orientationChoice(loadDefaultAnalysis()) == (detect ? 0 : 1) &&
                    !config.HasEntry(key("DetectOrientation")),
                "an alpha's orientation default was not kept");
    }
}
void contentDefault(const fs::path &root) {
    wxFileConfig config("Dewarper-check", "",
                        wxString::FromUTF8((root / "content.ini").u8string().c_str()), "",
                        wxCONFIG_USE_LOCAL_FILE);
    const TestSettingsConfig settings(config);
    const auto key = default_settings_detail::key;
    config.Write(key("Music"), static_cast<long>(kUncorrectedContent));
    upgradeContentDefault();
    auto analysis = loadDefaultAnalysis();
    require(analysis.correction == Correction::None && !analysis.music &&
                config.ReadLong(key("Music"), -1) == 0,
            "a Content default of No Auto-Correction did not become Correction type None");
    config.Write(key("Music"), 1L);
    config.Write(key("Correction"), 1L);
    settingsChanged();
    upgradeContentDefault();
    analysis = loadDefaultAnalysis();
    require(analysis.correction == Correction::Perspective && analysis.music == true,
            "a Correction type default of Perspective Only was not kept");
}
void resetDefaults(const fs::path &root) {
    wxFileConfig config("Dewarper-check", "",
                        wxString::FromUTF8((root / "defaults.ini").u8string().c_str()), "",
                        wxCONFIG_USE_LOCAL_FILE);
    const TestSettingsConfig settings(config);
    const auto key = default_settings_detail::key;
    for (const auto *name : {"PageCount", "Correction", "Music", "Crinkled"})
        config.Write(key(name), 2L);
    config.Write(key("Orientation"), 4L);
    config.Write(key("AnalysisSize"), 1200L);
    config.Write(key("Diagnostic"), true);
    config.Write(key("DiagnosticsDirectory"), "retained-diagnostics");
    config.Write(key("Crop"), 4L);
    config.Write(key("ExtraCropMargin"), 25L);
    config.Write(key("CropBackground"), "#123456");
    config.Write(key("Scale"), 2.5);
    config.Write(key("Height"), 1.25);
    config.Write(key("Width"), 900L);
    config.Write(key("ExportDestination"), 1L);
    config.Write(key("ExportDespiteWarnings"), false);
    config.Write(key("OverwriteExisting"), true);
    config.Write(key("ObsoleteSetting"), "obsolete");
    config.Write("EnableDiagnostics", false);
    config.Write("LayerCropping", false);
    config.Write(kIgnoreTiffThumbnailsKey, false);
    config.Write(kSynthesizePaperKey, false);
    config.Write("UseGpuForPreviews", false);
    config.Write("UseGpuForCorrections", false);
    config.Write("UseGpuForExports", false);
    config.Write("SimultaneousImages", 3L);
    config.Write("/RecentProjects/file1", "retained.dewarper");
    settingsChanged();

    const auto applied_analysis = loadDefaultAnalysis();
    const auto applied_rendering = loadDefaultRendering();
    const auto applied_draft = settingsDraftOf(applied_analysis, applied_rendering);
    require(applied_analysis.orientation == 1 && applied_rendering.crop == "content" &&
                !loadDefaultDiagnosticsDirectory().empty() &&
                loadDefaultExportDestination() == ExportDestination::SourceFolder &&
                loadDefaultOverwriteExisting() && !loadDefaultExportDespiteWarnings(),
            "Defaults reset fixture did not prime all readers");
    resetDefaultSettings();
    require(!config.HasGroup("/Defaults"), "reset retained Defaults entries or groups");
    const auto analysis = loadDefaultAnalysis();
    const auto rendering = loadDefaultRendering();
    require(!analysis.page_count && analysis.correction == Correction::Full && !analysis.music &&
                !analysis.crinkled && !analysis.orientation &&
                analysis.analysis_size == AnalysisOptions{}.analysis_size,
            "reset did not restore factory import defaults");
    require(rendering.height == 1 && rendering.scale == 1 && !rendering.width &&
                rendering.crop.empty() && rendering.extra_crop_margin == 0 &&
                rendering.crop_background == "photographed" && !rendering.diagnostic &&
                loadDefaultDiagnosticsDirectory().empty(),
            "reset did not restore sizing, crop and hidden diagnostic defaults");
    require(loadDefaultExportDestination() == ExportDestination::SourceSubfolder &&
                !loadDefaultOverwriteExisting() && loadDefaultExportDespiteWarnings(),
            "reset did not restore factory export defaults");
    require(!diagnosticsEnabled() && !ignoreTiffThumbnails() && !synthesizePaperExpansion() &&
                rendering.layer_crops && !config.ReadBool("LayerCropping", true) &&
                !config.ReadBool("UseGpuForPreviews", true) &&
                !config.ReadBool("UseGpuForCorrections", true) &&
                !config.ReadBool("UseGpuForExports", true) &&
                config.ReadLong("SimultaneousImages", 0) == 3 &&
                config.Read("/RecentProjects/file1", "") == "retained.dewarper",
            "Defaults reset changed General preferences or recent projects");
    require(applied_analysis.analysis_size == 1200 && applied_rendering.width == 900 &&
                applied_draft.scale == "2.5" && applied_draft.height == "1.25",
            "reset changed an existing applied settings/draft snapshot");
    resetDefaultSettings();
    require(loadDefaultAnalysis().analysis_size == AnalysisOptions{}.analysis_size &&
                !loadDefaultRendering().width,
            "reset of already-factory defaults was not idempotent");
    for (const auto &[stored, crop] : std::vector<std::pair<long, std::string>>{
             {3, ""}, {6, ""}, {-1, ""}, {1, "tight"}, {5, "content"}}) {
        config.Write(key("Crop"), stored);
        settingsChanged();
        const auto message = "a stored Crop default of " + std::to_string(stored) +
                             " did not read as " + (crop.empty() ? std::string("None") : crop);
        require(default_settings_detail::cropChoice() == cropModeIndex(crop) &&
                    loadDefaultRendering().crop == crop,
                message.c_str());
    }
    resetDefaultSettings();
}
void coalescedRecovery() {
    ProjectWriter writer;
    std::promise<void> started, release;
    auto gate = release.get_future().share();
    std::vector<int> order;
    writer.enqueue([&] {
        started.set_value();
        gate.wait();
        order.push_back(0);
    });
    started.get_future().wait();
    writer.enqueueRecovery([&] { order.push_back(1); });
    writer.enqueueRecovery([&] { order.push_back(2); });
    writer.enqueue([&] { order.push_back(3); });
    writer.enqueueRecovery([&] { order.push_back(4); });
    writer.enqueueRecovery([&] { order.push_back(5); });
    writer.enqueue([&] { order.push_back(6); });
    writer.enqueueRecovery([&] { order.push_back(7); });
    release.set_value();
    ProjectWriter::waitForAll();
    require(order == std::vector<int>({0, 2, 3, 5, 6, 7}),
            "recovery coalescing changed explicit-save/removal order");
}
void abandonedRecovery(const fs::path &root) {
    const auto session = root / "session-abandoned";
    fs::create_directories(session);
    write(session / "missing.dewarper", "payload");
    write(session / "broken.dewarper", "payload");
    write(session / "broken.json", "{truncated");
    write(session / "wrong-type.dewarper", "payload");
    write(session / "wrong-type.json", R"({"project":12,"name":false})");
    write(session / "valid.dewarper", "payload");
    write(session / "valid.json", R"({"project":"/old/project.dewarper","name":"My project"})");
    const auto unknown = root / "session-unknown";
    fs::create_directories(unknown);
    write(unknown / "unrecognized.backup", "must survive");
    fs::create_directories(root / "session-empty");
    const auto active = root / "session-active";
    fs::create_directories(active);
    write(active / "active.dewarper", "payload");
    SessionLock lock;
    require(lock.take(active / "session.lock"), "fixture could not lock active session");
    RecoverySession recovery;
    auto found = recovery.abandoned(root);
    require(found.size() == 4, "missing or corrupt metadata hid a recovery payload");
    for (const auto &item : found)
        if (item.file.stem() == "valid")
            require(item.original == "/old/project.dewarper" && item.name == "My project",
                    "valid metadata was not retained");
        else
            require(item.original.empty() && item.name == item.file.stem().u8string(),
                    "invalid metadata did not use a safe fallback");
    require(fs::exists(unknown / "unrecognized.backup"), "unknown file was discarded");
    require(!fs::exists(root / "session-empty"), "empty session was not removed");
    recovery.discardAbandoned({session});
    require(fs::exists(session / "missing.dewarper"), "kept recovery was discarded");
    found = recovery.abandoned(root);
    require(found.size() == 4, "kept recovery was not offered on the next launch");
    recovery.discardAbandoned();
    require(!fs::exists(session) && fs::exists(active / "active.dewarper"),
            "explicit discard removed a running session, or retained a declined session");
}
void settingsMerges() {
    auto document = std::make_shared<Document>();
    document->pages.resize(2);
    document->options.page_count = 2;
    ProjectImage original(document);
    original.page_rendering.resize(2);
    original.page_analysis.resize(2);
    original.page_enabled = {true, true};
    auto changed = original;
    changed.page = 1;
    require(sameImageSettings(original, changed), "page navigation invalidated work");
    changed.renderOptions(0).scale = 2;
    require(!sameImageSettings(original, changed), "render edit was not detected");
    changed = original;
    changed.setPageEnabled(1, false);
    require(!sameImageSettings(original, changed), "enabled edit was not detected");
    changed = original;
    changed.analysisOptions(1).orientation = 0;
    require(!sameImageSettings(original, changed), "sibling orientation edit was not detected");
    changed = original;
    changed.one_page = PageModeState{document};
    require(!sameImageSettings(original, changed), "cached page-mode edit was not detected");
    auto draft = settingsDraftOf(original.analysisOptions(0), original.renderOptions(0));
    draft.pages = 2;
    changed = original;
    changed.renderOptions(0).scale = 3;
    auto fields = unchangedCopyFields(original, 0, draft, changed, 0, draft);
    require(!fields[copy_setting::OutputScale] && fields[copy_setting::OutputWidth],
            "retry did not preserve the newer field independently");
    changed = original;
    auto typed = draft;
    typed.width = "2048";
    typed.music = 2;
    fields = unchangedCopyFields(original, 0, draft, changed, 0, typed);
    require(!fields[copy_setting::OutputWidth] && !fields[copy_setting::Music] &&
                fields[copy_setting::OutputScale],
            "unapplied edits were not protected");
    changed.document = std::make_shared<Document>(*original.document);
    changed.document->options.page_count = 1;
    changed.document->pages.resize(1);
    changed.page_rendering.resize(1);
    changed.page_analysis.resize(1);
    changed.page_enabled.resize(1);
    typed.pages = 1;
    fields = unchangedCopyFields(original, 0, draft, changed, 0, typed);
    require(!fields[copy_setting::PageMode], "newer page-mode choice was overwritten on retry");
    std::string current = "2048";
    mergeCopiedDraftField(current, std::string(), std::string("1000"));
    require(current == "2048", "late typed field was overwritten");
    current.clear();
    mergeCopiedDraftField(current, std::string(), std::string("1000"));
    require(current == "1000", "unchanged draft did not follow copied settings");
}
void projectFileNames() {
    const auto saved = [](const char *chosen) {
        return withProjectExtension(fs::u8path(chosen)).generic_u8string();
    };
    require(saved("Pisne 2.0") == "Pisne 2.0.dewarper" && saved("Pisne") == "Pisne.dewarper",
            "a name without the projects' extension did not keep all of itself before it");
    require(saved("Pisne 2.0.dewarper") == "Pisne 2.0.dewarper" &&
                saved("My.Project.dewarper") == "My.Project.dewarper",
            "a name with the projects' extension was given it again");
    require(saved("PROJECT.DEWARPER") == "PROJECT.DEWARPER" &&
                saved("Project.Dewarper") == "Project.Dewarper",
            "the projects' extension in capitals was taken for another");
    require(saved(".dewarper") == ".dewarper.dewarper" && saved(".hidden") == ".hidden.dewarper",
            "a period beginning a name was taken to begin an extension");
    require(saved("scan.tif") == "scan.tif.dewarper" &&
                saved("archive.dewarper.bak") == "archive.dewarper.bak.dewarper" &&
                saved("Pisne 2.0.dewarperx") == "Pisne 2.0.dewarperx.dewarper" &&
                saved("Pisne.") == "Pisne..dewarper",
            "another extension was replaced, or taken for the projects'");
    require(saved("folder.dewarper/Pisne") == "folder.dewarper/Pisne.dewarper" &&
                saved("a.b/Pisne 2.0") == "a.b/Pisne 2.0.dewarper",
            "a folder's extension was taken for the file's");
    require(saved("P\xC3\xADse\xC5\x88 2.0") == "P\xC3\xADse\xC5\x88 2.0.dewarper",
            "a name in other letters was not given the projects' extension");
    require(saved("folder/") == "folder/", "a path that names no file was given a name");
    require(hasProjectExtension(fs::u8path("x.dewarper")) &&
                !hasProjectExtension(fs::u8path(".dewarper")) &&
                !hasProjectExtension(fs::u8path("dewarper")) &&
                !hasProjectExtension(fs::u8path("x.dewarper.tif")),
            "a project's extension was found where its name has none");
}
} // namespace
int main(int argc, char **argv) {
    try {
        wxInitializer initialized;
        require(bool(initialized), "wx initialization failed");
        require(argc == 2, "pass a scratch folder");
        const auto root = fs::path(argv[1]) / "gui-state-recovery";
        fs::remove_all(root);
        fs::create_directories(root);
        numericValues(root);
        numericDraftOwnership();
        previewPublication();
        selectedSourceFirst(root);
        exportOutcomes();
        recoveryWrites();
        pendingSettingsCopies();
        historyEntries();
        pendingCorrections();
        historyAccountingProfile();
        draftSourceIndex();
        coalescedRecovery();
        settingsFlush(root);
        orientationDefault(root);
        contentDefault(root);
        resetDefaults(root);
        bitmapAccounting();
        framePreviewAccounting();
        abandonedRecovery(root);
        interruptedRestore(root);
        settingsMerges();
        projectFileNames();
        fs::remove_all(root);
        std::cout << "PASS: recovery payload discovery/retention, serialized retry/backoff, "
                     "stale completion rejection, settings/draft merge contracts and saved "
                     "projects' file names\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "GUI state check: " << error.what() << '\n';
        return 1;
    }
}
