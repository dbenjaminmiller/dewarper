#include "editor_frame.hpp"
#include "about_window.hpp"
#include "app_menus.hpp"
#include "app_text.hpp"
#include "macos_window.hpp"
#include "preferences_window.hpp"
#if DEWARPER_UPDATER
#include "updater.hpp"
#endif
#include "dewarper/page_folds.hpp"

#include <wx/wx.h>

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

namespace dewarper::app {
void EditorFrame::makeMenus() {
    auto *bar = new wxMenuBar;
    auto *file = new wxMenu;
    file->Append(kNewProject, withShortcut(_("&New"), "Ctrl+N"));
    file->Append(kOpenDocuments, withShortcut(_(L"&Open…"), "Ctrl+O"));
    recent_menu_ = appendRecentMenu(file, this);
    file->AppendSeparator();
    file->Append(wxID_CLOSE, withShortcut(_("&Close"), "Ctrl+W"));
    file->Append(wxID_SAVE, withShortcut(_("&Save"), "Ctrl+S"));
    file->Append(wxID_SAVEAS, withShortcut(_(L"Save &As…"), "Ctrl+Shift+S"));
#ifdef __WXOSX__
    file->Append(wxID_REVERT, _("Revert to Saved"));
#else
    file->Append(wxID_REVERT, _("&Revert"));
#endif
    file->AppendSeparator();
    file->Append(kAddImages, withShortcut(_(L"Add &Images…"), "Ctrl+Shift+I"));
    file->Append(kExport, withShortcut(_("&Export Image"), "Ctrl+E"));
    file->Append(kExportAll, withShortcut(_("Export A&ll Images"), "Ctrl+Shift+E"));
#ifdef __WXOSX__
    file->Append(kShowExports, _("Show Exported Files in Finder"));
#elif defined(__WXMSW__)
    file->Append(kShowExports, _("Show Exported Files in File Ex&plorer"));
#else
    file->Append(kShowExports, _("Open Export Fol&der"));
#endif
    appendApplicationItems(file);
    bar->Append(file, _("&File"));
    auto *edit = new wxMenu;
    edit->Append(kUndo, historyItemLabel(false, {}));
    edit->Append(kRedo, historyItemLabel(true, {}));
    edit->AppendSeparator();
    appendStandardEditingItems(edit);
    edit->AppendSeparator();
#ifdef __WXOSX__
    edit->Append(kRemoveImage, withShortcut(_("Remove from Project"), "Ctrl+Back"));
#else
    edit->Append(kRemoveImage, _("Re&move from Project"));
#endif
    edit->AppendSeparator();
    edit->Append(kRestore, _("Restore Tab &Defaults"));
    appendPreferencesItem(edit);
    bar->Append(edit, _("&Edit"));
    auto *view = new wxMenu;
    appendZoomItems(view, true);
    view->AppendSeparator();
    view->Append(kShowWarnings, _("Show &Warnings"));
#ifndef __WXOSX__
    view->Append(kShowTasks, _("Show &Queue"));
#endif
#ifdef __WXOSX__
    view->AppendSeparator();
    dewarper::gui::useSystemFullScreenCommand(
        view, view->Append(kFullScreen, withShortcut(_("Enter Full Screen"), "RawCtrl+Ctrl+F")));
#endif
    bar->Append(view, _("&View"));
    auto *image_menu = new wxMenu;
    image_menu->Append(kCorrectAndPreview, _("Correct and Pre&view"));
    image_menu->Append(kCorrectAgain, _("Correct A&gain"));
    image_menu->Append(kCopySettings, _(L"C&opy Settings To…"));
    image_menu->AppendSeparator();
    image_menu->Append(kRotateLeft, withShortcut(_("Rotate &Left"), "Ctrl+L"));
    image_menu->Append(kRotateRight, withShortcut(_("Rotate &Right"), "Ctrl+R"));
    image_menu->AppendCheckItem(kCustomCrop, withShortcut(_("Edit &Crop"), "Ctrl+K"));
    image_menu->Append(kResetCrop, _("Rese&t Crop"));
    image_menu->AppendSeparator();
    image_menu->Append(kCorrectionsMenu, _("Corr&ections"), makeCorrectionsMenu());
    image_menu->AppendSeparator();
    image_menu->Append(kTogglePage, _("&Disable Page"));
    image_menu->AppendSeparator();
    image_menu->Append(kPauseQueue, _("&Pause Queue"));
    image_menu->Append(kQueueCorrections, _("&Queue Corrections"));
    bar->Append(image_menu, _("&Image"));
    appendToolsMenu(bar);
    appendWindowAndHelpMenus(bar);
#ifdef __WXOSX__
    wxMenu *window = nullptr;
    if (bar->FindItem(kBringToFront, &window) && window) {
        window->Insert(3, kShowTasks, withShortcut(_("Show Queue"), "Ctrl+Alt+L"));
        window->InsertSeparator(4);
    }
#endif
    SetMenuBar(bar);
    Bind(wxEVT_MENU, [](wxCommandEvent &) { application().newProject(); }, kNewProject);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { openDialog(); }, kOpenDocuments);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { Close(); }, wxID_CLOSE);
    Bind(wxEVT_UPDATE_UI, [](wxUpdateUIEvent &event) { event.Enable(true); }, wxID_CLOSE);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { addImagesDialog(); }, kAddImages);
    Bind(wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(!busy_); }, kAddImages);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { exportImage(); }, kExport);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.SetText(withShortcut(image_list_->GetSelectedCount() > 1
                                           ? _("&Export Selected Images")
                                           : _("&Export Image"),
                                       "Ctrl+E"));
            event.Enable(canExportCurrent());
        },
        kExport);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { exportAllImages(); }, kExportAll);
    Bind(
        wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(canExportAll()); },
        kExportAll);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { revealExports(); }, kShowExports);
    Bind(
        wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(!last_exports_.empty()); },
        kShowExports);

    bindHistoryItem(kUndo, false);
    bindHistoryItem(kRedo, true);
    for (const int id : {wxID_CUT, wxID_COPY, wxID_PASTE, wxID_SELECTALL})
        Bind(
            wxEVT_MENU,
            [this, id](wxCommandEvent &event) {
                auto *focus = wxWindow::FindFocus();
                if (id == wxID_SELECTALL && focus == image_list_) {
                    image_list_->SelectAll();
                    refreshEditor();
                    return;
                }
                if (id == wxID_SELECTALL && focus == canvas_ && editing_control_points_) {
                    canvas_->selectAllPoints();
                    return;
                }
                if (id == wxID_COPY && warnings_tree_ && focus &&
                    (focus == warnings_tree_ || warnings_tree_->IsDescendant(focus))) {
                    copySelectedWarnings();
                    return;
                }
                const auto edit_text = [id](auto *text) {
                    if (id == wxID_CUT)
                        text->Cut();
                    else if (id == wxID_COPY)
                        text->Copy();
                    else if (id == wxID_PASTE)
                        text->Paste();
                    else
                        text->SelectAll();
                };
                if (withFocusedTextField(edit_text))
                    return;
                event.Skip();
            },
            id);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { removeImage(); }, kRemoveImage);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            auto *focus = wxWindow::FindFocus();
            const bool editing_text =
                dynamic_cast<wxTextEntry *>(focus) || dynamic_cast<NumberField *>(focus);
            event.Enable(!busy_ && image_list_->GetSelectedCount() > 0 && !editing_text);
        },
        kRemoveImage);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) { restoreTabDefaults(settings_tabs_->GetSelection()); }, kRestore);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            const int tab = settings_tabs_->GetSelection();
            event.Enable(canRestoreTabDefaults(tab) && !tabShowsDefaults(tab));
        },
        kRestore);

    Bind(wxEVT_MENU, [this](wxCommandEvent &) { stepZoom(true); }, wxID_ZOOM_IN);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { stepZoom(false); }, wxID_ZOOM_OUT);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { canvas_->actualSize(); }, wxID_ZOOM_100);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { canvas_->fitToWindow(); }, wxID_ZOOM_FIT);
    for (int id : {wxID_ZOOM_IN, wxID_ZOOM_OUT, wxID_ZOOM_100, wxID_ZOOM_FIT})
        Bind(
            wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(canvas_->hasImage()); },
            id);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { showWarnings(); }, kShowWarnings);
    Bind(
        wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(!shown_warnings_.empty()); },
        kShowWarnings);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (task_window_ && task_window_->IsShown())
                task_window_->Close();
            else
                showTasks();
        },
        kShowTasks);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            const bool shown = task_window_ && task_window_->IsShown();
#ifdef __WXOSX__
            event.SetText(withShortcut(shown ? _("Hide Queue") : _("Show Queue"), "Ctrl+Alt+L"));
#else
            event.SetText(shown ? _("Hide &Queue") : _("Show &Queue"));
#endif
        },
        kShowTasks);
#ifdef __WXOSX__
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.SetText(withShortcut(
                IsFullScreen() ? _("Exit Full Screen") : _("Enter Full Screen"), "RawCtrl+Ctrl+F"));
        },
        kFullScreen);
#endif

    Bind(wxEVT_MENU, [this](wxCommandEvent &) { correctAndPreview(); }, kCorrectAndPreview);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.Enable(correct_panel_->IsShown() && correct_button_->IsShown() && !busy_);
        },
        kCorrectAndPreview);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { correctAgain(commandPages()); }, kCorrectAgain);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) { event.Enable(canCorrectAgain(commandPages())); },
        kCorrectAgain);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { applySettingsToImages(); }, kCopySettings);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) { event.Enable(apply_settings_button_->IsEnabled()); },
        kCopySettings);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { rotatePages(commandPages(), 1); }, kRotateLeft);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { rotatePages(commandPages(), -1); }, kRotateRight);
    for (const int id : {kRotateLeft, kRotateRight})
        Bind(
            wxEVT_UPDATE_UI,
            [this](wxUpdateUIEvent &event) { event.Enable(canRotatePages(commandPages())); }, id);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { toggleControlEditing(); }, kEditControls);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.Enable(edit_controls_button_->IsEnabled());
            event.Check(editing_control_points_);
        },
        kEditControls);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (editingCrop())
                finishCropEditing(true);
            else
                beginCropEditing();
        },
        kCustomCrop);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.Enable(edit_crop_button_->IsEnabled());
            event.Check(editingCrop());
        },
        kCustomCrop);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { resetCrop(); }, kResetCrop);
    Bind(
        wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(canResetCrop()); },
        kResetCrop);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (const auto enabled = displayedPageEnabled())
                setPagesEnabled(commandPages(), !*enabled);
        },
        kTogglePage);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            const auto enabled = displayedPageEnabled();
            const bool several = commandPages().size() > 1;
            event.SetText(enabled && !*enabled
                              ? (several ? _("&Enable Pages") : _("&Enable Page"))
                              : (several ? _("&Disable Pages") : _("&Disable Page")));
            event.Enable(enabled && !loading_project_ && !busy_);
        },
        kTogglePage);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { setTasksPaused(!tasks_.paused()); }, kPauseQueue);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.SetText(tasks_.paused() ? _("Res&ume Queue") : _("&Pause Queue"));
            event.Enable(tasks_.listedRemaining() > 0);
        },
        kPauseQueue);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { requeueCorrections(); }, kQueueCorrections);
    Bind(
        wxEVT_UPDATE_UI, [this](wxUpdateUIEvent &event) { event.Enable(canRequeueCorrections()); },
        kQueueCorrections);

    Bind(wxEVT_MENU, [this](wxCommandEvent &) { showPreferences(this); }, wxID_PREFERENCES);
    Bind(wxEVT_MENU, [](wxCommandEvent &) { application().requestQuit(); }, wxID_EXIT);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { showAbout(this); }, wxID_ABOUT);
#if DEWARPER_UPDATER
    Bind(
        wxEVT_MENU, [](wxCommandEvent &) { dewarper::gui::updates::checkNow(); }, kCheckForUpdates);
    Bind(
        wxEVT_UPDATE_UI,
        [](wxUpdateUIEvent &event) { event.Enable(dewarper::gui::updates::canCheck()); },
        kCheckForUpdates);
#endif
}

void EditorFrame::bindHistoryItem(int id, bool redo) {
    Bind(
        wxEVT_MENU,
        [this, redo](wxCommandEvent &) {
            if (!withFocusedTextField([redo](auto *text) {
                    if (redo && text->CanRedo())
                        text->Redo();
                    else if (!redo && text->CanUndo())
                        text->Undo();
                }))
                stepHistory(redo);
        },
        id);
    Bind(
        wxEVT_UPDATE_UI,
        [this, redo](wxUpdateUIEvent &event) {
            if (withFocusedTextField([&event, redo](auto *text) {
                    event.Enable(redo ? text->CanRedo() : text->CanUndo());
                    event.SetText(historyItemLabel(redo, {}));
                }))
                return;
            if (crop_editing_) {
                const auto &editor = crop_editing_->editor;
                const bool can = editor && (redo ? editor->canRedo() : editor->canUndo());
                event.Enable(can);
                event.SetText(historyItemLabel(redo, can ? _("Crop Change") : wxString()));
                return;
            }
            event.Enable(!busy_ && (redo ? history_.canRedo() : history_.canUndo()));
            event.SetText(
                historyItemLabel(redo, redo ? history_.redoAction() : history_.undoAction()));
        },
        id);
}

wxMenu *EditorFrame::makeCorrectionsMenu() {
#ifdef __WXOSX__
    const wxString point = "\tRawCtrl+Ctrl+P", horizontal = "\tRawCtrl+Ctrl+H",
                   vertical = "\tRawCtrl+Ctrl+J", straighten = "\tRawCtrl+Ctrl+S";
#else
    const wxString point = "\tCtrl+Shift+D", horizontal = "\tCtrl+Shift+H",
                   vertical = "\tCtrl+Shift+J", straighten = "\tCtrl+Shift+T";
#endif
    auto *menu = new wxMenu;
    menu->AppendCheckItem(kEditControls, withShortcut(_("Edit &Control Points"), "Ctrl+Enter"));
    menu->Append(kMenuApplyChanges, withShortcut(_("Appl&y Changes"), "Ctrl+Shift+Enter"));
    menu->AppendSeparator();
    menu->Append(kMenuAddControlPoint, _("Add Staff &Point") + point);
    menu->Append(kMenuAddGuidePoint, _("Add Point to &Guide"));
    menu->Append(kMenuAddHorizontalGuide, _("Add Hori&zontal Guide") + horizontal);
    menu->Append(kMenuAddVerticalGuide, _("Add &Vertical Guide") + vertical);
    menu->AppendSeparator();
    menu->Append(kMenuStraightenGuide, _("Straig&hten Guide") + straighten);
    menu->Append(kMenuResetGuide, _("&Reset Guide"));
    menu->Append(kMenuRemoveGuide, _("Delete G&uide"));
    menu->Append(kMenuDeletePoint, _("&Delete Staff Point"));
    menu->Append(kMenuResetCorner, _("Reset C&orner"));
    menu->AppendSeparator();
    menu->Append(kMenuAddRectangle, _("Add Perspective R&ectangle"));
    menu->Append(kMenuRemoveRectangle, _("Delete Perspective Rec&tangle"));
    menu->Append(kMenuResetRectangle, _("Reset Perspective Recta&ngle"));
    menu->AppendSeparator();
    menu->Append(kAddFold, _("Add Page &Fold"));
    menu->Append(kRemoveFold, _("Delete P&age Fold"));
    menu->Append(kResetFold, _("Re&set Page Fold"));
    menu->Append(kSplitPages, _("Split into T&wo Pages"));
    menu->AppendSeparator();
    menu->Append(kMenuResetControlPoints, _("Reset Staff Po&ints"));
    menu->Append(kMenuClearControlPoints, _("Delete A&ll Staff Points"));
    menu->AppendCheckItem(kMenuLockStaffPoints, _("Loc&k Staff Points"));

    const auto enable = [this](int id, std::function<bool()> available) {
        Bind(
            wxEVT_UPDATE_UI,
            [available = std::move(available)](wxUpdateUIEvent &event) {
                event.Enable(available());
            },
            id);
    };
    const auto can_add = [this] { return canEditCorrections() && canvas_->hasImage(); };
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { applyChanges(); }, kMenuApplyChanges);
    enable(kMenuApplyChanges, [this] { return laggingView() != nullptr; });
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            const auto at = canvas_->commandPosition();
            if (at && !canvas_->staffPointsLocked()) {
                showControlPoints();
                addPoint(*at);
            }
        },
        kMenuAddControlPoint);
    enable(kMenuAddControlPoint,
           [this, can_add] { return can_add() && !canvas_->staffPointsLocked(); });
    for (const bool across : {true, false}) {
        const int id = across ? kMenuAddHorizontalGuide : kMenuAddVerticalGuide;
        Bind(
            wxEVT_MENU,
            [this, across](wxCommandEvent &) {
                if (const auto at = canvas_->commandPosition()) {
                    showControlPoints();
                    const auto guide = canvas_->guideThrough(*at, across);
                    addGuide(guide.from, guide.to, guide.axis, across);
                }
            },
            id);
        enable(id, can_add);
    }
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            const auto chosen = canvas_->chosenPoint();
            if (!chosen || !engine::straightGuidePoint(*chosen))
                return;
            std::vector<cv::Point2d> points;
            for (const auto &control : controls())
                if (control.guide_id == chosen->guide_id && engine::straightGuidePoint(control))
                    points.push_back(control.position);
            const bool across = chosen->guide_axis == 1;
            std::sort(points.begin(), points.end(), [across](cv::Point2d a, cv::Point2d b) {
                return across ? a.x < b.x : a.y < b.y;
            });
            if (points.size() < 2)
                return;
            std::size_t widest = 1;
            for (std::size_t i = 2; i < points.size(); ++i)
                if (cv::norm(points[i] - points[i - 1]) >
                    cv::norm(points[widest] - points[widest - 1]))
                    widest = i;
            addGuidePoint(chosen->guide_id, (points[widest] + points[widest - 1]) * .5);
        },
        kMenuAddGuidePoint);
    enable(kMenuAddGuidePoint, [this] {
        const auto chosen = canvas_->chosenPoint();
        return canEditCorrections() && chosen && engine::straightGuidePoint(*chosen);
    });

    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (const auto chosen = canvas_->chosenPoint(); chosen && chosen->guide_id >= 0)
                straightenGuide(chosen->guide_id);
        },
        kMenuStraightenGuide);
    enable(kMenuStraightenGuide, [this] {
        const auto chosen = canvas_->chosenPoint();
        return canEditCorrections() && chosen && chosen->music_corner < 0 &&
               canvas_->canStraightenGuide(chosen->guide_id);
    });
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (const auto chosen = canvas_->chosenPoint(); chosen && chosen->guide_id >= 0)
                resetGuide(chosen->guide_id);
        },
        kMenuResetGuide);
    enable(kMenuResetGuide, [this] {
        const auto chosen = canvas_->chosenPoint();
        return canEditCorrections() && chosen && chosen->guide_id >= 0 &&
               chosen->music_corner < 0 && guideResettable(chosen->guide_id);
    });
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            const auto chosen = canvas_->chosenPoint();
            if (!chosen || chosen->guide_id < 0 || chosen->music_corner >= 0)
                return;
            canvas_->releasePoint();
            removeGuide(chosen->guide_id);
        },
        kMenuRemoveGuide);
    enable(kMenuRemoveGuide, [this] {
        const auto chosen = canvas_->chosenPoint();
        return canEditCorrections() && chosen && chosen->guide_id >= 0 && chosen->music_corner < 0;
    });
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            const auto ids = canvas_->deletablePoints();
            if (ids.empty())
                return;
            canvas_->releasePoint();
            if (ids.size() > 1)
                removePoints(ids);
            else
                removePoint(ids.front());
        },
        kMenuDeletePoint);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            const auto ids = canvas_->deletablePoints();
            event.Enable(canEditCorrections() && !ids.empty());
            const auto &points = controls();
            const auto point =
                ids.size() == 1
                    ? std::find_if(points.begin(), points.end(),
                                   [&](const auto &control) { return control.id == ids.front(); })
                    : points.end();
            event.SetText(ids.size() > 1 ? _("&Delete Staff Points")
                          : point != points.end() && engine::straightGuidePoint(*point)
                              ? _("&Delete Point")
                              : _("&Delete Staff Point"));
        },
        kMenuDeletePoint);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (const auto chosen = canvas_->chosenPoint(); chosen && chosen->music_corner >= 0)
                resetPoint(chosen->id);
        },
        kMenuResetCorner);
    enable(kMenuResetCorner, [this] {
        const auto chosen = canvas_->chosenPoint();
        return canEditCorrections() && chosen && chosen->music_corner >= 0 &&
               (chosen->edited || musicCornerCorrected(chosen->music_corner));
    });

    const auto page_has = [this](bool (*test)(const engine::Document &, std::size_t)) {
        return [this, test] {
            const auto &state = document_->state;
            return canEditCorrections() && !state.images.empty() &&
                   test(*state.current().document, state.current().page);
        };
    };
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            showControlPoints();
            addPerspectiveRectangle();
        },
        kMenuAddRectangle);
    enable(kMenuAddRectangle, page_has([](const engine::Document &document, std::size_t page) {
               return !engine::perspectiveRectangleShown(document, page);
           }));
    Bind(
        wxEVT_MENU, [this](wxCommandEvent &) { removePerspectiveRectangle(); },
        kMenuRemoveRectangle);
    enable(kMenuRemoveRectangle, page_has(engine::perspectiveRectangleShown));
    Bind(
        wxEVT_MENU, [this](wxCommandEvent &) { resetPerspectiveRectangle(); }, kMenuResetRectangle);
    enable(kMenuResetRectangle, page_has(engine::perspectiveRectangleResettable));
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { addPageFoldInView(); }, kAddFold);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { removePageFolds(); }, kRemoveFold);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { resetPageFolds(); }, kResetFold);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            showControlPoints();
            splitPages();
        },
        kSplitPages);
    enable(kSplitPages, page_has([](const engine::Document &document, std::size_t) {
               return !document.options.boundary;
           }));
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.Enable(pageFoldsEditable() && pageFolds()->own < engine::kMaximumPageFolds);
        },
        kAddFold);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) { event.Enable(pageFoldsEditable() && pageFolds()->own); },
        kRemoveFold);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            event.Enable(pageFoldsEditable() && pageFolds()->resettable);
        },
        kResetFold);
    Bind(
        wxEVT_MENU, [this](wxCommandEvent &) { resetControlPointsOf(commandPages()); },
        kMenuResetControlPoints);
    enable(kMenuResetControlPoints, [this] { return canResetControlPoints(commandPages()); });
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { clearControlPoints(); }, kMenuClearControlPoints);
    enable(kMenuClearControlPoints, page_has(engine::controlPointsClearable));
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { toggleStaffPointsLock(); }, kMenuLockStaffPoints);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) { event.Check(canvas_->staffPointsLocked()); },
        kMenuLockStaffPoints);
    return menu;
}
} // namespace dewarper::app
