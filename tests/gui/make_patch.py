#!/usr/bin/env python3
import argparse
import difflib
from pathlib import Path


def generate(root: Path) -> str:
    changes: dict[str, str] = {}

    def replace(path: str, before: str, after: str) -> None:
        text = changes.get(path, (root / path).read_text())
        if text.count(before) != 1:
            raise RuntimeError(f"GUI test hook is out of date: {path}: {before!r}")
        changes[path] = text.replace(before, after)

    app = "src/gui/dewarper_app.cpp"
    frame = "src/gui/editor_frame.hpp"
    project = "src/gui/editor_project.cpp"
    document = "src/gui/project_document.cpp"
    exports = "src/gui/editor_export.cpp"
    replace(
        "CMakeLists.txt",
        'option(DEWARPER_BUILD_GUI "Build the wxWidgets desktop application" ON)',
        'option(DEWARPER_BUILD_GUI "Build the wxWidgets desktop application" ON)\n'
        'option(DEWARPER_GUI_SELF_TEST "Build isolated GUI checks" ON)',
    )
    replace(
        "CMakeLists.txt",
        "  set_target_properties(Dewarper PROPERTIES\n",
        "  if(DEWARPER_GUI_SELF_TEST)\n"
        "    target_compile_definitions(Dewarper PRIVATE DEWARPER_GUI_SELF_TEST)\n"
        "    if(DEWARPER_ML)\n"
        "      target_compile_definitions(Dewarper PRIVATE DEWARPER_SELF_TEST_MODELS=1)\n"
        "    endif()\n"
        "  endif()\n"
        "  set_target_properties(Dewarper PROPERTIES\n",
    )
    replace(
        app,
        "#include <wx/config.h>",
        "#include <wx/config.h>\n#include <wx/fileconf.h>\n"
        "#include <fstream>\n#include <opencv2/imgcodecs.hpp>\n"
        "#include <wx/dcscreen.h>\n#include <wx/display.h>\n#include <wx/dynlib.h>\n#include <wx/notebook.h>\n"
        "#include <wx/process.h>\n#include <wx/settings.h>\n#include <wx/spinctrl.h>\n"
        "#include <wx/stdpaths.h>\n#include <wx/treectrl.h>\n#include <wx/treelist.h>\n"
        "#include \"system_icons.hpp\"\n"
        "#include \"../model_runtime.hpp\"\n"
        "#ifdef __WXGTK__\n#include <gtk/gtk.h>\n#include \"../../tests/native_key_input.hpp\"\n#endif",
    )
    replace(
        frame,
        "class EditorFrame final : public wxDocChildFrame, public dewarper::gui::CanvasCommands {",
        "inline std::atomic<bool> self_test_hold_source_checks{false};\n"
        "inline std::atomic<bool> self_test_source_check_waiting{false};\n"
        "inline std::atomic<bool> self_test_hold_pictures{false};\n"
        "inline std::atomic<bool> self_test_hold_corrections{false};\n"
        "inline std::atomic<bool> self_test_out_of_memory{false};\n"
        "inline int self_test_folds_answered = 0;\n"
        "inline void selfTestHold(const std::atomic<bool> &hold,\n"
        "                         const std::shared_ptr<dewarper::gui::WorkerChannel> &channel) {\n"
        "    while (hold && !channel->isCancelled())\n"
        "        std::this_thread::sleep_for(std::chrono::milliseconds(2));\n"
        "}\n"
        "class EditorFrame final : public wxDocChildFrame, public dewarper::gui::CanvasCommands {\n"
        "    friend class CorrectnessSelfTest;",
    )
    previews = "src/gui/editor_previews.cpp"
    tasks = "src/gui/editor_tasks.cpp"
    replace(
        frame,
        "inline std::atomic<bool> self_test_hold_corrections{false};\n",
        "inline std::atomic<bool> self_test_hold_corrections{false};\n"
        "inline std::map<PreviewKey, int> self_test_pictures_stored;\n",
    )
    replace(
        previews,
        "void EditorFrame::storePreview(const PreviewKey &key, PreparedPreview preview) {\n",
        "void EditorFrame::storePreview(const PreviewKey &key, PreparedPreview preview) {\n"
        "    ++self_test_pictures_stored[key];\n",
    )
    replace(
        previews,
        "             previews = document_->state.previews] {\n"
        "                const ",
        "             previews = document_->state.previews] {\n"
        "                selfTestHold(self_test_hold_pictures, channel);\n"
        "                const ",
    )
    replace(
        previews,
        "            [channel, result, image, previews = document_->state.previews] {\n",
        "            [channel, result, image, previews = document_->state.previews] {\n"
        "                selfTestHold(self_test_hold_pictures, channel);\n",
    )
    replace(
        previews,
        "            display_job_, channel, [channel, result, show_placeholder, previews = state.previews] {\n",
        "            display_job_, channel, [channel, result, show_placeholder, previews = state.previews] {\n"
        "                selfTestHold(self_test_hold_pictures, channel);\n",
    )
    replace(
        tasks,
        "                previews = document_->state.previews] {\n"
        "            engine::PipelineCallbacks callbacks;\n"
        "            callbacks.cancelled = [channel] { return channel->isCancelled(); };\n"
        "            const auto rendering = previewRendering(options);",
        "                previews = document_->state.previews] {\n"
        "            selfTestHold(self_test_hold_pictures, channel);\n"
        "            engine::PipelineCallbacks callbacks;\n"
        "            callbacks.cancelled = [channel] { return channel->isCancelled(); };\n"
        "            const auto rendering = previewRendering(options);",
    )
    replace(
        tasks,
        "                interactive]() mutable {\n",
        "                interactive]() mutable {\n"
        "            selfTestHold(self_test_hold_corrections, channel);\n",
    )
    replace(
        project,
        "        application().jobs().launch(channel, [this, channel, sources = unchecked_sources_] {",
        "        application().jobs().launch(channel, [this, channel, sources = unchecked_sources_] {\n"
        "            self_test_source_check_waiting = true;\n"
        "            while (self_test_hold_source_checks && !channel->isCancelled())\n"
        "                std::this_thread::sleep_for(std::chrono::milliseconds(2));\n"
        "            self_test_source_check_waiting = false;",
    )
    replace(
        "src/gui/editor_corrections.cpp",
        "    if (!page_folds_channel_ || !page_folds_channel_->accepts(event))\n"
        "        return;\n",
        "    if (!page_folds_channel_ || !page_folds_channel_->accepts(event))\n"
        "        return;\n"
        "    ++self_test_folds_answered;\n",
    )
    folds = "src/gui/page_folds_view.hpp"
    replace(folds, "#include <cmath>", "#include <atomic>\n#include <cmath>")
    replace(
        folds,
        "inline constexpr int kPageFoldsViewRevision = 3;",
        "inline constexpr int kPageFoldsViewRevision = 3;\n"
        "inline std::atomic<int> self_test_fold_failures{0};",
    )
    replace(
        folds,
        "    try {\n"
        "        auto location = previews->location(document, page, {}, {1, 1}, callbacks);",
        "    try {\n"
        "        if (self_test_fold_failures > 0) {\n"
        "            --self_test_fold_failures;\n"
        "            throw std::runtime_error(\"unreadable for a moment\");\n"
        "        }\n"
        "        auto location = previews->location(document, page, {}, {1, 1}, callbacks);",
    )
    replace(
        "src/gui/updater.hpp",
        "inline bool configured() { return availability() == Availability::Ready; }",
        "inline bool self_test_updater_ready = false;\n"
        "inline int self_test_update_checks = 0;\n"
        "inline bool configured() {\n"
        "    return self_test_updater_ready || availability() == Availability::Ready;\n"
        "}",
    )
    replace(
        "src/gui/updater_macos.mm",
        "void checkNow() {\n    if (canCheck())",
        "void checkNow() {\n"
        "    ++self_test_update_checks;\n"
        "    if (self_test_updater_ready)\n"
        "        return;\n"
        "    if (canCheck())",
    )
    replace(
        "src/gui/updater_macos.mm",
        "void checkNow() {}",
        "void checkNow() { ++self_test_update_checks; }",
    )
    replace(
        "src/gui/updater_windows.cpp",
        "void checkNow() {\n    if (started)",
        "void checkNow() {\n"
        "    ++self_test_update_checks;\n"
        "    if (self_test_updater_ready)\n"
        "        return;\n"
        "    if (started)",
    )
    replace(
        project,
        "    WorkerResult result;\n"
        "    result.state = loadEditorProject(path, cache_project, defaults, callbacks);\n",
        "    WorkerResult result;\n"
        "    if (self_test_out_of_memory.exchange(false))\n"
        "        throw std::bad_alloc();\n"
        "    result.state = loadEditorProject(path, cache_project, defaults, callbacks);\n",
    )
    replace(
        "src/gui/image_canvas.hpp",
        "    bool hasImage() const { return image_.IsOk(); }",
        "    bool hasImage() const { return image_.IsOk(); }\n"
        "    void selfTestPan(bool active) {\n"
        "        pan_start_ = active ? std::optional<wxPoint>(wxPoint(0,0)) : std::nullopt;\n"
        "    }\n"
        "    wxImage selfTestImage() const { return image_; }\n"
        "    bool selfTestDetailRequested() const { return detail_requested_.has_value(); }\n"
        "    bool selfTestLivePreviewRequested() const { return live_preview_requested_; }\n"
        "    bool selfTestLivePreviewShown() const { return live_preview_.has_value(); }\n"
        "    wxPoint selfTestViewportPoint(wxPoint p) const { return viewportPoint(p); }\n"
        "    wxSize selfTestViewportSize() const { return viewportSize(); }\n"
        "    wxSize selfTestAvailableSize() const { return availableSize(); }\n"
        "    wxSize selfTestPadding() const { return imagePadding(); }\n"
        "    wxPoint selfTestInView(cv::Point2d page) const {\n"
        "        return viewportPoint(windowPoint(pointOnCanvas(page)));\n"
        "    }\n"
        "    wxPoint selfTestOnCanvas(cv::Point2d page) const {\n"
        "        return windowPoint(pointOnCanvas(page));\n"
        "    }\n"
        "    FoldShape selfTestFoldShape(std::size_t fold) const { return foldShape(fold); }\n"
        "    FoldShape selfTestChangingBoundary() const { return changingBoundary(); }\n"
        "    void selfTestScrollToAnchor(cv::Point2d page, wxPoint anchor) {\n"
        "        scrollToAnchor(page, anchor);\n"
        "    }\n"
        "    bool selfTestZoomedKept() const { return zoomed_.IsOk(); }\n"
        "    const void *selfTestZoomedId() const {\n"
        "        return zoomed_.IsOk() ? static_cast<const void *>(zoomed_.GetRefData()) : nullptr;\n"
        "    }\n"
        "    bool selfTestSpinning() const { return loading_ || loading_indicator_->IsShown(); }\n"
        "    bool selfTestEditingEnabled() const { return editing_enabled_; }\n"
        "    wxButton *selfTestApplyButton() const { return apply_button_; }\n"
        "    std::pair<wxColour, wxColour> selfTestHandleLook(cv::Point2d page) {\n"
        "        const auto at = pointOnCanvas(page);\n"
        "        wxBitmap bitmap(at.x + 16, at.y + 16);\n"
        "        const auto drawn = [&](bool handles) {\n"
        "            {\n"
        "                wxMemoryDC dc(bitmap);\n"
        "                if (handles) drawContent(dc); else drawImage(dc);\n"
        "            }\n"
        "            const auto image = bitmap.ConvertToImage();\n"
        "            return wxColour(image.GetRed(at.x, at.y), image.GetGreen(at.x, at.y),\n"
        "                            image.GetBlue(at.x, at.y));\n"
        "        };\n"
        "        return {drawn(false), drawn(true)};\n"
        "    }\n"
        "    std::optional<wxColour> self_test_fill_;\n"
        "    void selfTestFill(std::optional<wxColour> fill) { self_test_fill_ = fill; Refresh(); }\n"
        "    cv::Point2d selfTestPageAt(wxPoint p) const { return pageAt(p); }\n"
        "    void selfTestDrawOffscreen() {\n"
        "        wxBitmap bitmap(wxSize(64, 64)); wxMemoryDC dc(bitmap); drawImage(dc);\n"
        "    }\n"
        "    std::string selfTestDrag() const {\n"
        "        if (dragged_) return \"point \" + std::to_string(dragged_->id);\n"
        "        if (side_drag_) return \"side\";\n"
        "        if (guide_drag_) return \"guide\";\n"
        "        if (pan_start_) return \"pan\";\n"
        "        return \"none\";\n"
        "    }\n"
        "    void selfTestRequestDetail() { requestDetail(); }\n"
        "    void selfTestSelectIn(wxRect rect, bool add) { selectPointsIn(rect, add); }\n"
        "    std::shared_ptr<AccessibleItems> selfTestAccessibility() const { return accessible_items_; }\n"
        "    std::optional<std::uint64_t> selfTestContextControl(wxPoint p) {\n"
        "        const auto target = contextMenuTarget(p);\n"
        "        return target.control ? std::optional<std::uint64_t>(target.control->id) : std::nullopt;\n"
        "    }\n"
        "    std::unique_ptr<wxMenu> selfTestContextMenu(wxPoint p) {\n"
        "        auto menu = std::make_unique<wxMenu>();\n"
        "        populateContextMenu(*menu, contextMenuTarget(p)); return menu;\n"
        "    }\n"
        "    std::unique_ptr<wxMenu> selfTestAccessibleContextMenu(std::size_t index) {\n"
        "        const auto target = accessibleContextMenuTarget(index);\n"
        "        if (!target) return {};\n"
        "        auto menu = std::make_unique<wxMenu>();\n"
        "        populateContextMenu(*menu, *target); return menu;\n"
        "    }",
    )
    replace(
        "src/gui/image_canvas.cpp",
        "    dc.Clear();\n    PrepareDC(dc);\n    drawContent(dc);\n",
        "    dc.Clear();\n"
        "    if (self_test_fill_) {\n"
        "        dc.SetBackground(wxBrush(*self_test_fill_));\n"
        "        dc.Clear();\n"
        "        return;\n"
        "    }\n"
        "    PrepareDC(dc);\n    drawContent(dc);\n",
    )
    replace(
        "src/gui/default_settings.hpp",
        "inline bool confirmResetDefaults(wxWindow *owner) {\n",
        "inline std::optional<bool> self_test_reset_answer;\n"
        "inline bool confirmResetDefaults(wxWindow *owner) {\n"
        "    if (self_test_reset_answer)\n"
        "        return *std::exchange(self_test_reset_answer, std::nullopt);\n",
    )
    replace(
        "src/gui/task_window.hpp",
        "    static std::pair<wxString, StateIcon> shownState(",
        "  public:\n    static std::pair<wxString, StateIcon> shownState(",
    )
    replace(
        "src/gui/image_sidebar.hpp",
        "    void setRows(std::vector<ImageSidebarRow> rows) {",
        "    std::shared_ptr<AccessibleItems> selfTestAccessibility() const { return accessible_items_; }\n"
        "    inline static std::size_t self_test_full_updates = 0;\n"
        "    void selfTestScrollToRow(std::size_t row) {\n"
        "#ifdef __WXOSX__\n"
        "        scroll_view_->scrollToVisible(rowRect(row));\n"
        "#else\n"
        "        ScrollToRow(row);\n"
        "#endif\n"
        "    }\n"
        "    void selfTestViewportMoved() { notifyViewportSoon(); }\n"
        "    void setRows(std::vector<ImageSidebarRow> rows) {\n"
        "        ++self_test_full_updates;",
    )
    replace(
        "src/gui/project_recovery.hpp",
        "inline std::filesystem::path recoveryFolder() {",
        "inline std::filesystem::path recoveryFolder() {\n"
        "    if (const char *checks = std::getenv(\"DEWARPER_SELF_TEST\"))\n"
        "        return std::filesystem::u8path(checks) / \"Recovery\";",
    )
    replace(
        document,
        "    frame->Show();\n    application().parentFrame()->Hide();\n    Activate(true);",
        "    if (!std::getenv(\"DEWARPER_SELF_TEST_HIDDEN\")) frame->Show();\n"
        "    application().parentFrame()->Hide();\n"
        "    if (!std::getenv(\"DEWARPER_SELF_TEST_HIDDEN\")) Activate(true);",
    )
    checks = (Path(__file__).parent / "app_checks.cpp").read_text()
    checks = checks.replace("    // PLATFORM_CHECKS",
                            (Path(__file__).parent / "platform_checks.cpp").read_text())
    checks = checks.replace("    // LAYOUT_CHECKS",
                            (Path(__file__).parent / "layout_checks.cpp").read_text())
    checks = checks.replace("    // BOUNDARY_CHECKS",
                            (Path(__file__).parent / "boundary_checks.cpp").read_text())
    checks = checks.replace("    // MEMORY_CHECKS",
                            (Path(__file__).parent / "memory_checks.cpp").read_text())
    replace(
        "src/gui/preview_cache.hpp",
        "  private:\n",
        "    struct SelfTestEntries {\n"
        "        std::size_t entries = 0, bytes = 0, gone = 0, gone_bytes = 0;\n"
        "    };\n"
        "    SelfTestEntries selfTestEntries() const {\n"
        "        std::lock_guard<std::mutex> lock(state_->mutex);\n"
        "        SelfTestEntries counted;\n"
        "        for (const auto &entry : state_->entries) {\n"
        "            ++counted.entries;\n"
        "            counted.bytes += entry.bytes();\n"
        "            if (entry.document.expired()) {\n"
        "                ++counted.gone;\n"
        "                counted.gone_bytes += entry.bytes();\n"
        "            }\n"
        "        }\n"
        "        return counted;\n"
        "    }\n\n"
        "  private:\n",
    )
    replace(
        "src/gui/system_memory.hpp",
        "#include <algorithm>",
        "#include <algorithm>\n#include <atomic>\n#include <chrono>",
    )
    replace(
        "src/gui/system_memory.hpp",
        "inline void returnFreedMemory() noexcept {",
        "inline std::atomic<int> self_test_releases{0};\n"
        "inline std::atomic<std::size_t> self_test_relieved{0};\n"
        "inline std::atomic<std::chrono::steady_clock::rep> self_test_released_at{0};\n"
        "inline void returnFreedMemory() noexcept {",
    )
    replace(
        "src/gui/system_memory.hpp",
        "    malloc_zone_pressure_relief(nullptr, 0);",
        "    self_test_relieved = malloc_zone_pressure_relief(nullptr, 0);",
    )
    replace(
        app,
        "        dewarper::gui::returnFreedMemory();\n",
        "        dewarper::gui::returnFreedMemory();\n"
        "        dewarper::gui::self_test_released_at =\n"
        "            std::chrono::steady_clock::now().time_since_epoch().count();\n"
        "        ++dewarper::gui::self_test_releases;\n",
    )
    replace(
        app,
        "#include <wx/config.h>",
        "#include <wx/config.h>\n#include <iomanip>\n#include <map>\n#include <sstream>\n"
        "#if defined(__linux__)\n#include <malloc.h>\n"
        "#elif defined(__APPLE__)\n"
        "#include <mach/mach.h>\n#include <malloc/malloc.h>\n#include <unistd.h>\n"
        "#elif defined(_WIN32)\n#include <wx/msw/wrapwin.h>\n#include <commctrl.h>\n#include <psapi.h>\n"
        "#endif",
    )
    replace(app, "bool DewarperApp::OnInit() {", checks + "\nbool DewarperApp::OnInit() {")
    replace(
        app,
        '    SetVendorName("Dewarper");',
        '''    SetVendorName("Dewarper");
    wxString test_folder;
    wxLog *log_before_test = nullptr;
    if (wxGetEnv("DEWARPER_SELF_TEST", &test_folder)) {
        fs::create_directories(filePath(test_folder));
        wxConfigBase::Set(new wxFileConfig("Dewarper", wxEmptyString,
            displayPath(filePath(test_folder) / "settings.ini"), wxEmptyString,
            wxCONFIG_USE_LOCAL_FILE));
        log_before_test = wxLog::SetActiveTarget(new StartupLog);
    }''',
    )
    replace(
        app,
        "    SetTopWindow(parent_);",
        '''    SetTopWindow(parent_);
    if (!test_folder.empty()) {
        delete wxLog::SetActiveTarget(log_before_test);
        CallAfter([this, test_folder] {
            newProject();
            auto *document = static_cast<DewarperDocument *>(manager_->GetCurrentDocument());
            if (!std::getenv("DEWARPER_SELF_TEST_HIDDEN")) document->editor()->Show();
            new CorrectnessSelfTest(document->editor(), filePath(test_folder));
        });
        return true;
    }''',
    )
    replace(
        "src/gui/background_job.hpp",
        "class BackgroundJobs {\n  public:",
        "class BackgroundJobs {\n  public:\n"
        "    inline static std::atomic<bool> self_test_fail_next{false};\n"
        "    inline static std::atomic<bool> self_test_hold_tasks{false};\n"
        "    inline static std::atomic<int> self_test_held_tasks{0};\n"
        "    inline static std::atomic<bool> self_test_hold_threads{false};",
    )
    replace(
        "src/gui/background_job.hpp",
        "    void launch(std::shared_ptr<WorkerChannel> channel, std::function<void()> work,\n"
        "                JobPlace place = JobPlace::Thread) {",
        "    void launch(std::shared_ptr<WorkerChannel> channel, std::function<void()> work,\n"
        "                JobPlace place = JobPlace::Thread) {\n"
        "        if (self_test_fail_next.exchange(false))\n"
        "            throw std::system_error(\n"
        "                std::make_error_code(std::errc::resource_unavailable_try_again));",
    )
    replace(
        "src/gui/background_job.hpp",
        "            arena->enqueue([state = state_, job, number] {",
        "            arena->enqueue([state = state_, job, number] {\n"
        "                ++self_test_held_tasks;\n"
        "                while (self_test_hold_tasks && !job->channel->isCancelled())\n"
        "                    std::this_thread::sleep_for(std::chrono::milliseconds(2));\n"
        "                --self_test_held_tasks;",
    )
    replace(
        "src/gui/background_job.hpp",
        "                                 work = std::move(work)]() mutable {\n",
        "                                 work = std::move(work)]() mutable {\n"
        "                        while (self_test_hold_threads && !channel->isCancelled())\n"
        "                            std::this_thread::sleep_for(std::chrono::milliseconds(2));\n",
    )
    replace(
        "src/gui/macos_window.hpp",
        "void useWindowMenuOf(wxMenuBar *bar);",
        "void useWindowMenuOf(wxMenuBar *bar);\n"
        "struct SelfTestWindowMenu {\n"
        "    std::vector<wxString> items;\n"
        "    bool on_screen = false;\n"
        "    bool windows_open = true;\n"
        "    bool arranging_for_open = true;\n"
        "    bool single_separators = true;\n"
        "};\n"
        "SelfTestWindowMenu selfTestWindowMenu();",
    )
    replace(
        "src/gui/macos_window.hpp",
        "void useSeamlessTitleBar(wxTopLevelWindow *window);",
        "void useSeamlessTitleBar(wxTopLevelWindow *window);\n"
        "bool selfTestSeamlessTitleBar(wxTopLevelWindow *window);\n"
        "bool selfTestSnapshot(wxTopLevelWindow *window, bool dark, const std::string &png);\n"
        "bool selfTestSnapshot(wxWindow *window, const wxRect &area, bool dark, const std::string &png);\n"
        "struct SelfTestCheckRow {\n    wxString label;\n    int level = 0, state = 0;\n};\n"
        "std::vector<SelfTestCheckRow> selfTestCheckRows(wxTopLevelWindow *window);\n"
        "void selfTestPressCheckRow(wxTopLevelWindow *window, int row);\n"
        "bool selfTestKeyInCheckRow(wxTopLevelWindow *window, int row, char key);\n"
        "bool selfTestToolbarWhole(wxTopLevelWindow *window);\n"
        "std::string selfTestSheetText(wxTopLevelWindow *owner);\n"
        "bool selfTestSnapshotSheet(wxTopLevelWindow *owner, const std::string &png);\n"
        "void selfTestEndSheet(wxTopLevelWindow *owner, int button = 0);\n"
        "std::vector<std::string> selfTestAccessibleButtons(wxWindow *window);\n"
        "std::vector<std::pair<std::string, bool>> selfTestSheetButtons(wxTopLevelWindow *owner);\n"
        "bool selfTestPressSheetButton(wxTopLevelWindow *owner, const std::string &title);",
    )
    replace(
        "src/gui/macos_window.mm",
        "void useSeamlessTitleBar(wxTopLevelWindow *window) {",
        """static NSOutlineView *selfTestOutline(NSView *view) {
    if ([view isKindOfClass:[NSOutlineView class]])
        return static_cast<NSOutlineView *>(view);
    for (NSView *child in view.subviews)
        if (NSOutlineView *found = selfTestOutline(child))
            return found;
    return nil;
}
static NSOutlineView *selfTestOutline(wxTopLevelWindow *window) {
    NSView *content = static_cast<NSWindow *>(window->GetWXWindow()).contentView;
    [content layoutSubtreeIfNeeded];
    return selfTestOutline(content);
}
static NSButton *selfTestCheckBox(NSOutlineView *outline, NSInteger row) {
    return [outline viewAtColumn:0 row:row makeIfNecessary:YES].subviews.firstObject;
}
std::vector<SelfTestCheckRow> selfTestCheckRows(wxTopLevelWindow *window) {
    std::vector<SelfTestCheckRow> rows;
    NSOutlineView *outline = selfTestOutline(window);
    for (NSInteger row = 0; row < outline.numberOfRows; ++row) {
        NSButton *box = selfTestCheckBox(outline, row);
        rows.push_back({wxText(box.title), static_cast<int>([outline levelForRow:row]),
                        static_cast<int>(box.state)});
    }
    return rows;
}
void selfTestPressCheckRow(wxTopLevelWindow *window, int row) {
    [selfTestCheckBox(selfTestOutline(window), row) performClick:nil];
}
bool selfTestKeyInCheckRow(wxTopLevelWindow *window, int row, char key) {
    NSOutlineView *outline = selfTestOutline(window);
    if (![outline.window makeFirstResponder:outline])
        return false;
    [outline selectRowIndexes:[NSIndexSet indexSetWithIndex:static_cast<NSUInteger>(row)]
         byExtendingSelection:NO];
    NSString *text = [NSString stringWithFormat:@"%c", key];
    [NSApp sendEvent:[NSEvent keyEventWithType:NSEventTypeKeyDown
                                      location:NSZeroPoint
                                 modifierFlags:0
                                     timestamp:0
                                  windowNumber:outline.window.windowNumber
                                       context:nil
                                    characters:text
                   charactersIgnoringModifiers:text
                                     isARepeat:NO
                                       keyCode:key == 27 ? 53 : 49]];
    return true;
}

bool selfTestSnapshot(wxTopLevelWindow *window, bool dark, const std::string &png) {
    NSWindow *native_window = static_cast<NSWindow *>(window->GetWXWindow());
    native_window.appearance =
        [NSAppearance appearanceNamed:dark ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua];
    NSView *frame = native_window.contentView.superview;
    [frame layoutSubtreeIfNeeded];
    [frame displayIfNeeded];
    NSBitmapImageRep *image = [frame bitmapImageRepForCachingDisplayInRect:frame.bounds];
    [frame cacheDisplayInRect:frame.bounds toBitmapImageRep:image];
    native_window.appearance = nil;
    NSData *data = [image representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    return [data writeToFile:[NSString stringWithUTF8String:png.c_str()] atomically:YES];
}

bool selfTestSnapshot(wxWindow *window, const wxRect &area, bool dark, const std::string &png) {
    NSView *view = static_cast<NSView *>(window->GetHandle());
    NSWindow *native_window = view.window;
    native_window.appearance =
        [NSAppearance appearanceNamed:dark ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua];
    NSRect rect = NSMakeRect(area.x, area.y, area.width, area.height);
    if (!view.isFlipped)
        rect.origin.y = view.bounds.size.height - NSMaxY(rect);
    NSBitmapImageRep *image = [view bitmapImageRepForCachingDisplayInRect:rect];
    [view cacheDisplayInRect:rect toBitmapImageRep:image];
    native_window.appearance = nil;
    NSData *data = [image representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    return [data writeToFile:[NSString stringWithUTF8String:png.c_str()] atomically:YES];
}

bool selfTestToolbarWhole(wxTopLevelWindow *window) {
    NSToolbar *toolbar = static_cast<NSWindow *>(window->GetWXWindow()).toolbar;
    return toolbar.items.count > 0 && toolbar.visibleItems.count == toolbar.items.count;
}

static void selfTestCollectText(NSView *view, std::string &text) {
    if ([view isKindOfClass:NSTextField.class])
        text += std::string(((NSTextField *)view).stringValue.UTF8String ?: "") + "\\n";
    for (NSView *child in view.subviews)
        selfTestCollectText(child, text);
}

std::string selfTestSheetText(wxTopLevelWindow *owner) {
    std::string text;
    if (NSWindow *sheet = static_cast<NSWindow *>(owner->GetWXWindow()).attachedSheet)
        selfTestCollectText(sheet.contentView, text);
    return text;
}

bool selfTestSnapshotSheet(wxTopLevelWindow *owner, const std::string &png) {
    NSWindow *sheet = static_cast<NSWindow *>(owner->GetWXWindow()).attachedSheet;
    NSView *frame = sheet.contentView.superview ?: sheet.contentView;
    if (!frame)
        return false;
    [frame layoutSubtreeIfNeeded];
    [frame displayIfNeeded];
    NSBitmapImageRep *image = [frame bitmapImageRepForCachingDisplayInRect:frame.bounds];
    [frame cacheDisplayInRect:frame.bounds toBitmapImageRep:image];
    NSData *data = [image representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    return [data writeToFile:[NSString stringWithUTF8String:png.c_str()] atomically:YES];
}

void selfTestEndSheet(wxTopLevelWindow *owner, int button) {
    NSWindow *window = static_cast<NSWindow *>(owner->GetWXWindow());
    if (NSWindow *sheet = window.attachedSheet)
        [window endSheet:sheet returnCode:NSAlertFirstButtonReturn + button];
}

static void selfTestCollectButtons(id element, std::vector<std::string> &names) {
    for (id child in NSAccessibilityUnignoredChildren([element accessibilityChildren] ?: @[])) {
        if ([[child accessibilityRole] isEqual:NSAccessibilityButtonRole])
            names.push_back(([child accessibilityTitle] ?: [child accessibilityLabel] ?: @"").UTF8String);
        selfTestCollectButtons(child, names);
    }
}

std::vector<std::string> selfTestAccessibleButtons(wxWindow *window) {
    std::vector<std::string> names;
    selfTestCollectButtons(static_cast<NSView *>(window->GetHandle()), names);
    return names;
}

static void selfTestCollectSheetButtons(NSView *view, NSMutableArray<NSButton *> *buttons) {
    if ([view isKindOfClass:NSButton.class] && !view.hiddenOrHasHiddenAncestor)
        [buttons addObject:(NSButton *)view];
    for (NSView *child in view.subviews)
        selfTestCollectSheetButtons(child, buttons);
}

static NSMutableArray<NSButton *> *selfTestButtons(wxTopLevelWindow *owner) {
    NSMutableArray<NSButton *> *buttons = [NSMutableArray array];
    if (NSWindow *sheet = static_cast<NSWindow *>(owner->GetWXWindow()).attachedSheet)
        selfTestCollectSheetButtons(sheet.contentView, buttons);
    return buttons;
}

std::vector<std::pair<std::string, bool>> selfTestSheetButtons(wxTopLevelWindow *owner) {
    std::vector<std::pair<std::string, bool>> buttons;
    NSWindow *sheet = static_cast<NSWindow *>(owner->GetWXWindow()).attachedSheet;
    for (NSButton *button in selfTestButtons(owner))
        buttons.emplace_back(button.title.UTF8String ?: "", sheet.defaultButtonCell == button.cell);
    return buttons;
}

bool selfTestPressSheetButton(wxTopLevelWindow *owner, const std::string &title) {
    for (NSButton *button in selfTestButtons(owner))
        if ([button.title isEqualToString:[NSString stringWithUTF8String:title.c_str()]]) {
            [button performClick:nil];
            return true;
        }
    return false;
}

bool selfTestSeamlessTitleBar(wxTopLevelWindow *window) {
    NSWindow *native_window = static_cast<NSWindow *>(window->GetWXWindow());
    bool separator_none = true;
    if (@available(macOS 11.0, *))
        separator_none = native_window.titlebarSeparatorStyle == NSTitlebarSeparatorStyleNone;
    return native_window.titlebarAppearsTransparent &&
           native_window.titleVisibility == NSWindowTitleHidden && separator_none;
}

void useSeamlessTitleBar(wxTopLevelWindow *window) {""",
    )
    replace(
        "src/gui/application.hpp",
        "    void showAboutWindow();",
        "    void showAboutWindow();\n"
        "    wxDialog *selfTestAboutWindow() const { return about_.get(); }",
    )
    replace(
        "src/gui/application.hpp",
        "    dewarper::gui::RecoverySession &recovery() { return recovery_; }",
        "    dewarper::gui::RecoverySession &recovery() { return recovery_; }\n"
        "    std::vector<fs::path> selfTestRestore(\n"
        "        const std::vector<dewarper::gui::Recovery> &recoveries) {\n"
        "        return restore(recoveries);\n"
        "    }",
    )
    replace(
        "src/gui/macos_window.mm",
        "void useWindowMenuOf(wxMenuBar *bar) {",
        """SelfTestWindowMenu selfTestWindowMenu() {
    SelfTestWindowMenu result;
    NSMenu *menu = NSApp.windowsMenu;
    if ([menu.delegate respondsToSelector:@selector(menuNeedsUpdate:)])
        [menu.delegate menuNeedsUpdate:menu];
    [menu update];
    for (NSMenuItem *top in NSApp.mainMenu.itemArray)
        result.on_screen = result.on_screen || top.submenu == menu;
    Class wx_item = NSClassFromString(@"wxNSMenuItem");
    NSWindow *front = NSApp.keyWindow ?: NSApp.mainWindow;
    for (NSWindow *window in NSApp.orderedWindows)
        if (!front && window.visible)
            front = window;
    bool separator_before = false;
    for (NSMenuItem *item in menu.itemArray) {
        result.items.push_back(wxString::Format(
            "%s | %s", wxString(item.title.UTF8String ?: ""),
            item.separatorItem ? wxString("separator")
            : item.action      ? wxString(NSStringFromSelector(item.action).UTF8String)
                               : wxString("-")));
        if (item.separatorItem) {
            result.single_separators = result.single_separators && !separator_before;
            separator_before = true;
            continue;
        }
        separator_before = false;
        if ([item.target isKindOfClass:NSWindow.class]) {
            NSWindow *window = item.target;
            result.windows_open = result.windows_open && (window.visible || window.miniaturized);
        } else if (![item isKindOfClass:wx_item]) {
            result.arranging_for_open = result.arranging_for_open && front && front.visible;
        }
    }
    return result;
}

void useWindowMenuOf(wxMenuBar *bar) {""",
    )
    replace(
        exports,
        "    dewarper::gui::prepareNotifications();",
        "",
    )
    replace(
        exports,
        "void EditorFrame::notifyExportEnded(const ExportBatch &batch) {",
        "void EditorFrame::notifyExportEnded(const ExportBatch &batch) {\n    return;",
    )
    return "".join(
        "".join(
            difflib.unified_diff(
                (root / path).read_text().splitlines(True),
                text.splitlines(True),
                fromfile="a/" + path,
                tofile="b/" + path,
            )
        )
        for path, text in changes.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(generate(Path(__file__).resolve().parents[2]))
    print(args.output)


if __name__ == "__main__":
    main()
