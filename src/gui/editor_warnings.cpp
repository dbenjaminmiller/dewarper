#include "editor_frame.hpp"
#include "accessibility.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "macos_window.hpp"
#include "system_colours.hpp"
#if DEWARPER_UPDATER
#include "updater.hpp"
#endif

#include <wx/wx.h>
#include <wx/clipbrd.h>
#include <wx/dataobj.h>
#include <wx/dataview.h>
#include <wx/treectrl.h>
#include <wx/msgdlg.h>

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {
struct WarnedItem final : wxTreeItemData {
    explicit WarnedItem(dewarper::app::WarnedImage target) : image(std::move(target)) {}
    dewarper::app::WarnedImage image;
};

#ifdef __WXOSX__
constexpr int kImageIcon = 0, kWarningIcon = 1;
#else
constexpr int kImageIcon = -1, kWarningIcon = -1;
#endif

#ifdef __WXMSW__
using WarningRows = wxArrayTreeItemIds;
wxTreeItemId groupOf(const wxTreeCtrl &tree, const wxTreeItemId &row) {
    const auto parent = tree.GetItemParent(row);
    return parent == tree.GetRootItem() ? wxTreeItemId() : parent;
}
bool isGroup(const wxTreeCtrl &tree, const wxTreeItemId &row) { return tree.ItemHasChildren(row); }
std::vector<wxTreeItemId> rowsIn(const wxTreeCtrl &tree, const wxTreeItemId &group) {
    std::vector<wxTreeItemId> rows;
    wxTreeItemIdValue cookie;
    for (auto row = tree.GetFirstChild(group, cookie); row.IsOk();
         row = tree.GetNextChild(group, cookie))
        rows.push_back(row);
    return rows;
}
#else
using WarningRows = wxDataViewItemArray;
wxDataViewItem groupOf(const wxDataViewTreeCtrl &tree, const wxDataViewItem &row) {
    return tree.GetModel()->GetParent(row);
}
bool isGroup(const wxDataViewTreeCtrl &tree, const wxDataViewItem &row) {
    return tree.IsContainer(row);
}
std::vector<wxDataViewItem> rowsIn(const wxDataViewTreeCtrl &tree, const wxDataViewItem &group) {
    std::vector<wxDataViewItem> rows;
    for (int row = 0; row < tree.GetChildCount(group); ++row)
        rows.push_back(tree.GetNthChild(group, row));
    return rows;
}
#endif
} // namespace

namespace dewarper::app {
void EditorFrame::showError(const engine::Message &message) { recordWarning(message); }

void EditorFrame::recordWarning(const engine::Message &message,
                                const std::optional<WarnedImage> &image) {
    recordWarning(displayText(message.text()), displayText(message.subject()), message.english(),
                  image);
}

void EditorFrame::recordWarning(const wxString &text, const wxString &subject,
                                const std::string &english,
                                const std::optional<WarnedImage> &image) {
    const ShownWarning warning{subject, text, english, image};
    const auto found = std::find(warnings_.begin(), warnings_.end(), warning);
    const auto index = static_cast<std::size_t>(found - warnings_.begin());
    if (found == warnings_.end())
        warnings_.push_back(warning);
    refreshWarnings();
    if (std::binary_search(shown_warnings_.begin(), shown_warnings_.end(), index))
        SetStatusText(warning.line());
}

void EditorFrame::showExportStopped(engine::WriteError::Reason reason,
                                    const engine::Message &message) {
    using Reason = engine::WriteError::Reason;
    const wxString cause =
        reason == Reason::DiskFull ? _("The disk is full.")
        : reason == Reason::NoPermission
            ? _("You lack permission to write to the destination; choose another output "
                "destination.")
            : displayText(message.line());
    showWriteAlert(_("An error occurred and the export stopped."), cause);
}

void EditorFrame::showSaveFailed(engine::WriteError::Reason reason,
                                 const engine::Message &message) {
    using Reason = engine::WriteError::Reason;
    const wxString cause =
        reason == Reason::DiskFull ? _("The disk is full.")
        : reason == Reason::NoPermission
            ? _("You lack permission to write to this location; choose another location.")
            : displayText(message.line());
    showWriteAlert(_("An error occurred and the project was not saved."), cause);
}

void EditorFrame::showWriteAlert(const wxString &what, const wxString &cause, bool newer_project) {
    SetStatusText(what);
    waiting_alerts_.push_back({what, cause, newer_project});
    showWaitingAlerts();
}

void EditorFrame::showWaitingAlerts() {
    if (document_->presenting_dialog) {
        alert_timer_.StartOnce(250);
        return;
    }
    while (!waiting_alerts_.empty() && !closing_) {
        const auto alert = waiting_alerts_.front();
        waiting_alerts_.pop_front();
#ifdef __WXOSX__
        wxMessageDialog dialog(this, alert.what, "Dewarper", wxOK | wxICON_NONE);
#else
        wxMessageDialog dialog(this, alert.what, "Dewarper", wxOK | wxICON_ERROR);
#endif
        dialog.SetExtendedMessage(alert.cause);
#if DEWARPER_UPDATER
        if (alert.newer_project && dewarper::gui::updates::configured()) {
            dialog.SetMessageDialogStyle(dialog.GetMessageDialogStyle() | wxHELP);
#ifdef __WXOSX__
            dialog.SetHelpLabel(_(L"Check for Updates…"));
#else
            dialog.SetHelpLabel(_(L"Check for &Updates…"));
#endif
        }
        if (showSheet(dialog) == wxID_HELP)
            dewarper::gui::updates::checkNow();
#else
        showSheet(dialog);
#endif
    }
}

void EditorFrame::recordWarnings(const std::vector<ReportedWarning> &warnings) {
    if (warnings.empty())
        return;
    for (const auto &reported : warnings) {
        const auto &message = reported.message;
        const ShownWarning warning{displayText(message.subject()), displayText(message.text()),
                                   message.english(), reported.image};
        if (std::find(warnings_.begin(), warnings_.end(), warning) == warnings_.end())
            warnings_.push_back(warning);
    }
    refreshWarnings();
}

void EditorFrame::recordWarnings(const std::vector<engine::Message> &messages) {
    std::vector<ReportedWarning> warnings;
    for (const auto &message : messages)
        warnings.push_back({message, std::nullopt});
    recordWarnings(warnings);
}

std::function<bool(const ShownWarning &)> EditorFrame::warningShown() const {
    struct Images {
        std::optional<EditorState::SourceIndices> corrected;
        std::map<SourceKey, bool> waiting;
    };
    auto images = std::make_shared<Images>();
    return [this, images](const ShownWarning &warning) {
        if (!warning.image)
            return true;
        const auto &state = document_->state;
        if (!images->corrected) {
            images->corrected = state.sourceIndices();
            for (const auto &image : state.pending_images)
                images->waiting.emplace(image.key(), image.enabled);
        }
        const auto &[source, page] = *warning.image;
        if (const auto found = images->corrected->find(source); found != images->corrected->end()) {
            const auto &image = state.images[found->second];
            const auto pages = image.document->pages.size();
            if (page && *page < pages)
                return image.pageEnabled(*page);
            for (std::size_t each = 0; each < pages; ++each)
                if (image.pageEnabled(each))
                    return true;
            return false;
        }
        const auto found = images->waiting.find(source);
        return found != images->waiting.end() && found->second;
    };
}

void EditorFrame::clearWarnings() {
    const auto &state = document_->state;
    std::vector<std::string> unreviewed;
    if (!closing_ && stateSettled())
        for (const auto &image : state.images)
            for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
                if (!image.pageEnabled(page))
                    continue;
                std::vector<std::string> warnings;
                try {
                    warnings = engine::processingWarnings(state, image, page);
                } catch (const std::exception &) {
                    continue;
                }
                if (std::any_of(warnings.begin(), warnings.end(), [](const std::string &warning) {
                        return engine::isCropReviewWarning(warning);
                    }))
                    unreviewed.push_back(cropModeKey(image, page));
            }
    if (!unreviewed.empty()) {
        rememberState(_("Clear Warnings"));
        for (const auto &key : unreviewed)
            recordCropReview(key);
        document_->Modify(true);
    }
    forgetWarnings(warningShown());
    SetStatusText(wxEmptyString);
    if (!unreviewed.empty())
        refreshEditor();
}

void EditorFrame::forgetReviewedCropWarnings(const engine::ProjectImage &reviewed,
                                             std::size_t reviewed_page) {
    const auto source = sourceKey(*reviewed.document);
    const auto image_name = displayText(reviewed.document->source_path.filename().u8string());
    std::set<std::string> given, named, anywhere;
    const auto &state = document_->state;
    for (const auto &image : state.images) {
        const bool same_image = sourceKey(*image.document) == source;
        const bool same_name =
            displayText(image.document->source_path.filename().u8string()) == image_name;
        for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
            std::vector<std::string> warnings;
            try {
                warnings = engine::processingWarnings(state, image, page);
            } catch (const std::exception &) {
                continue;
            }
            for (const auto &warning : warnings)
                if (engine::isCropReviewWarning(warning)) {
                    anywhere.insert(warning);
                    if (same_name)
                        named.insert(warning);
                    if (same_image)
                        given.insert(warning);
                }
        }
    }
    forgetWarnings([&](const ShownWarning &warning) {
        if (!engine::isCropReviewWarning(warning.english))
            return false;
        if (!warning.image)
            return warning.subject.empty()
                       ? !anywhere.count(warning.english)
                       : warning.subject == image_name && !named.count(warning.english);
        if (warning.image->source != source)
            return false;
        return warning.image->page ? *warning.image->page == reviewed_page
                                   : !given.count(warning.english);
    });
}

void EditorFrame::forgetWarnings(const std::function<bool(const ShownWarning &)> &which) {
    if (std::none_of(warnings_.begin(), warnings_.end(), which))
        return;
    const auto status = GetStatusBar() ? GetStatusBar()->GetStatusText() : wxString();
    if (std::any_of(warnings_.begin(), warnings_.end(), [&](const ShownWarning &warning) {
            return which(warning) && warning.line() == status;
        }))
        SetStatusText(wxEmptyString);
    warnings_.erase(std::remove_if(warnings_.begin(), warnings_.end(), which), warnings_.end());
    if (warnings_tree_)
        clearWarningRows();
    warnings_listed_.clear();
    refreshWarnings();
}

void EditorFrame::forgetWarningsOf(const std::set<SourceKey> &images) {
    forgetWarnings([&](const ShownWarning &warning) {
        return warning.image && images.count(warning.image->source);
    });
    for (const auto &image : images) {
        const auto found = source_change_warnings_.find(image.first);
        if (found == source_change_warnings_.end())
            continue;
        found->second.images.erase(image);
        if (found->second.images.empty())
            source_change_warnings_.erase(found);
    }
}

void EditorFrame::relocateWarnings(const std::vector<engine::SourceRelocation> &relocations) {
    const auto relocate = [&](fs::path &source) {
        for (const auto &relocation : relocations)
            if (source == relocation.from)
                source = relocation.to;
    };
    for (auto &warning : warnings_)
        if (warning.image)
            relocate(warning.image->source.first);
    std::map<fs::path, SourceChangeWarning> moved;
    for (const auto &[file, shown] : source_change_warnings_) {
        auto source = file;
        relocate(source);
        auto &warning = moved[source];
        warning.warning = shown.warning;
        if (warning.warning.image)
            relocate(warning.warning.image->source.first);
        for (auto image : shown.images) {
            relocate(image.first);
            warning.images.insert(std::move(image));
        }
    }
    source_change_warnings_ = std::move(moved);
    refreshWarnings();
}

void EditorFrame::showSourceChange(const SourceKey &key, const engine::Message &error) {
    auto &shown = source_change_warnings_[key.first];
    const auto previous = shown.warning;
    forgetWarnings([&](const ShownWarning &warning) { return warning == previous; });
    shown.images.insert(key);
    const auto message = error.about(key.first.filename().u8string());
    shown.warning = {displayText(message.subject()), displayText(message.text()), message.english(),
                     WarnedImage{key, std::nullopt}};
    recordWarning(message, shown.warning.image);
}

void EditorFrame::sourceReadUnchanged(const SourceKey &key) {
    const auto found = source_change_warnings_.find(key.first);
    if (found == source_change_warnings_.end() || !found->second.images.erase(key) ||
        !found->second.images.empty())
        return;
    const auto warning = found->second.warning;
    source_change_warnings_.erase(found);
    forgetWarnings([&](const ShownWarning &shown) { return shown == warning; });
}

void EditorFrame::refreshWarnings() {
    std::vector<std::size_t> shown;
    const auto counts = warningShown();
    for (std::size_t index = 0; index < warnings_.size(); ++index)
        if (counts(warnings_[index]))
            shown.push_back(index);
    if (shown.size() != shown_warnings_.size() || warnings_button_->IsShown() == shown.empty()) {
        warnings_button_->SetLabel(buttonLabel(wxString::Format(
            wxPLURAL("&Warnings (%zu)", "&Warnings (%zu)", shown.size()), shown.size())));
        warnings_button_->Show(!shown.empty());
        layoutStatusArea();
    }
    shown_warnings_ = std::move(shown);
    if (warnings_count_) {
        const auto count =
            wxString::Format(wxPLURAL("%zu warning", "%zu warnings", shown_warnings_.size()),
                             shown_warnings_.size());
        if (warnings_count_->GetLabel() != count) {
            warnings_count_->SetLabel(count);
            warnings_count_->GetParent()->Layout();
        }
    }
    const bool restart =
        warnings_listed_.size() > shown_warnings_.size() ||
        !std::equal(warnings_listed_.begin(), warnings_listed_.end(), shown_warnings_.begin());
    const auto first = shown_warnings_.begin() +
                       static_cast<std::ptrdiff_t>(restart ? 0 : warnings_listed_.size());
    if (!warnings_tree_ || (!restart && first == shown_warnings_.end()))
        return;
    warnings_tree_->Freeze();
    if (restart)
        clearWarningRows();
    for (auto index = first; index != shown_warnings_.end(); ++index)
        listWarning(warnings_[*index]);
    warnings_tree_->Thaw();
    warnings_listed_ = shown_warnings_;
}

void EditorFrame::clearWarningRows() {
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
    const wxDataViewItem root;
    while (const int rows = warnings_tree_->GetChildCount(root))
        warnings_tree_->DeleteItem(warnings_tree_->GetNthChild(root, rows - 1));
#else
    warnings_tree_->DeleteAllItems();
#endif
#ifdef __WXMSW__
    warnings_tree_->AddRoot(wxEmptyString);
#endif
    warning_groups_.clear();
}

void EditorFrame::listWarning(const ShownWarning &warning) {
#ifdef __WXMSW__
    const auto root = warnings_tree_->GetRootItem();
#else
    const wxDataViewItem root;
#endif
    auto parent = root;
    if (!warning.subject.empty()) {
        auto group = warning_groups_.find(warning.subject);
        if (group == warning_groups_.end()) {
#ifdef __WXMSW__
            const auto row =
                warnings_tree_->AppendItem(root, warning.subject, kImageIcon, kImageIcon);
#else
            const auto row =
                warnings_tree_->AppendContainer(root, warning.subject, kImageIcon, kImageIcon);
#endif
            group = warning_groups_.emplace(warning.subject, row).first;
        }
        parent = group->second;
    }
    auto *target = warning.image ? new WarnedItem(*warning.image) : nullptr;
#ifdef __WXMSW__
    warnings_tree_->AppendItem(parent, warning.text, kWarningIcon, kWarningIcon, target);
#else
    warnings_tree_->AppendItem(parent, warning.text, kWarningIcon, target);
#endif
    if (parent != root && !warnings_tree_->IsExpanded(parent))
        warnings_tree_->Expand(parent);
}

void EditorFrame::copySelectedWarnings() {
    if (!warnings_tree_)
        return;
    wxString text;
    const auto add = [&](const WarningRow &row) {
        const auto group = groupOf(*warnings_tree_, row);
        text += ShownWarning{group.IsOk() ? warnings_tree_->GetItemText(group) : wxString(),
                             warnings_tree_->GetItemText(row),
                             {}}
                    .line() +
                "\n";
    };
    WarningRows selected;
    warnings_tree_->GetSelections(selected);
    for (std::size_t index = 0; index < selected.size(); ++index) {
        const WarningRow row = selected[index];
        if (isGroup(*warnings_tree_, row)) {
            for (const auto &child : rowsIn(*warnings_tree_, row))
                add(child);
        } else if (const auto group = groupOf(*warnings_tree_, row);
                   !group.IsOk() || !warnings_tree_->IsSelected(group))
            add(row);
    }
    if (!text.empty() && wxTheClipboard->Open()) {
        wxTheClipboard->SetData(new wxTextDataObject(text));
        wxTheClipboard->Close();
    }
}

std::optional<WarnedImage> EditorFrame::warningTarget(const WarningRow &row) const {
    if (!warnings_tree_ || !row.IsOk())
        return std::nullopt;
    const auto target = [this](const WarningRow &leaf) -> std::optional<WarnedImage> {
        if (const auto *data = dynamic_cast<const WarnedItem *>(warnings_tree_->GetItemData(leaf)))
            return data->image;
        return std::nullopt;
    };
    if (!isGroup(*warnings_tree_, row))
        return target(row);
    std::optional<WarnedImage> first;
    for (const auto &child : rowsIn(*warnings_tree_, row)) {
        const auto image = target(child);
        if (image && (!first || (image->source == first->source &&
                                 image->page.value_or(0) < first->page.value_or(0))))
            first = image;
    }
    return first;
}

void EditorFrame::showWarningMenu(const std::optional<WarnedImage> &target) {
    wxMenu menu;
    const int reveal = wxWindow::NewControlId();
    menu.Append(reveal, _("Reveal"));
    menu.Enable(reveal, target.has_value());
    menu.AppendSeparator();
    menu.Append(wxID_COPY, _("Copy"));
    WarningRows selected;
    menu.Enable(wxID_COPY, warnings_tree_->GetSelections(selected) > 0);
    menu.Bind(wxEVT_MENU, [this, target](wxCommandEvent &) { revealWarnedImage(*target); }, reveal);
    menu.Bind(wxEVT_MENU, [this](wxCommandEvent &) { copySelectedWarnings(); }, wxID_COPY);
    warnings_window_->PopupMenu(&menu);
}

void EditorFrame::revealWarnedImage(const WarnedImage &warned) {
    if (busy_)
        return;
    std::optional<std::size_t> found;
    for (std::size_t row = 0; row < sidebar_pages_.size(); ++row) {
        const auto &entry = sidebar_pages_[row];
        if (entry.source != warned.source)
            continue;
        if (!found)
            found = row;
        if (warned.page && entry.page == *warned.page) {
            found = row;
            break;
        }
    }
    if (!found)
        return;
    image_list_->selectOnly(static_cast<int>(*found));
    selectImage();
    Raise();
}

void EditorFrame::showWarnings() {
    if (warnings_window_) {
        warnings_window_->Show();
        warnings_window_->Raise();
        return;
    }
#ifdef __WXOSX__
    auto *palette =
        new wxFrame(this, wxID_ANY, _("Warnings"), wxDefaultPosition, dipSize(this, 560, 380),
                    (wxDEFAULT_FRAME_STYLE & ~(wxMINIMIZE_BOX | wxMAXIMIZE_BOX)) |
                        wxFRAME_TOOL_WINDOW | wxFRAME_FLOAT_ON_PARENT);
    warnings_window_ = palette;
    palette->SetName("WarningsWindow");
    auto *panel = new wxPanel(palette);
    auto *layout = new wxBoxSizer(wxVERTICAL);
    warnings_tree_ = new wxDataViewTreeCtrl(panel, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                            wxDV_NO_HEADER | wxDV_MULTIPLE);
    warnings_tree_->SetImages(
        {dewarper::gui::systemSymbolIcon("photo", _("Image"),
                                         dewarper::gui::SymbolColour::Secondary),
         dewarper::gui::systemSymbolIcon("exclamationmark.triangle.fill", _("Warning"),
                                         dewarper::gui::SymbolColour::Multicolour)});
    dewarper::gui::useInsetListStyle(warnings_tree_);
    warnings_tree_->SetRowHeight(dipPixels(this, 24));
    warnings_tree_->GetColumn(0)->GetRenderer()->EnableEllipsize(wxELLIPSIZE_END);
    layout->Add(warnings_tree_, 1, wxEXPAND);
    auto *bar = new wxBoxSizer(wxHORIZONTAL);
    auto *clear_warnings = new wxButton(panel, wxID_CLEAR, _("Clear Warnings"));
    clear_warnings->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
    warnings_count_ = new wxStaticText(panel, wxID_ANY, wxEmptyString);
    warnings_count_->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
    dewarper::gui::useSecondaryText(warnings_count_);
    bar->Add(clear_warnings, 0, wxALIGN_CENTER_VERTICAL);
    bar->AddStretchSpacer();
    bar->Add(warnings_count_, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(bar, 0, wxEXPAND | wxALL, dipPixels(this, 8));
    panel->SetSizer(layout);
    clear_warnings->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { clearWarnings(); });
    palette->Bind(wxEVT_CHAR_HOOK, [this](wxKeyEvent &event) {
        if (event.GetKeyCode() == WXK_ESCAPE && !event.HasAnyModifiers())
            warnings_window_->Close();
        else
            event.Skip();
    });
    palette->Bind(wxEVT_ACTIVATE, [this](wxActivateEvent &event) {
        if (event.GetActive())
            GetMenuBar()->MacInstallMenuBar();
        else
            event.Skip();
    });
#else
    auto *dialog = new wxDialog(this, wxID_ANY, _("Warnings"), wxDefaultPosition,
                                dipSize(this, 720, 420), wxDEFAULT_DIALOG_STYLE | wxRESIZE_BORDER);
    warnings_window_ = dialog;
    auto *layout = new wxBoxSizer(wxVERTICAL);
#ifdef __WXMSW__
    warnings_tree_ = new wxTreeCtrl(dialog, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                    wxTR_HIDE_ROOT | wxTR_HAS_BUTTONS | wxTR_LINES_AT_ROOT |
                                        wxTR_NO_LINES | wxTR_MULTIPLE);
    warnings_tree_->AddRoot(wxEmptyString);
#else
    warnings_tree_ = new wxDataViewTreeCtrl(dialog, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                            wxDV_NO_HEADER | wxDV_MULTIPLE);
#endif
    layout->Add(warnings_tree_, 1, wxEXPAND | wxALL, dipPixels(this, 12));
    auto *buttons = new wxBoxSizer(wxHORIZONTAL);
    auto *clear = new wxButton(dialog, wxID_CLEAR, buttonLabel(_("C&lear Warnings")));
    warnings_count_ = new wxStaticText(dialog, wxID_ANY, wxEmptyString);
    dewarper::gui::useSecondaryText(warnings_count_);
    auto *close = new wxButton(dialog, wxID_CLOSE, _("Close"));
    plainDialogButtons(dialog);
    close->SetDefault();
    dialog->SetEscapeId(wxID_CLOSE);
    buttons->Add(clear, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, dipPixels(this, 12));
    buttons->Add(warnings_count_, 0, wxALIGN_CENTER_VERTICAL);
    buttons->AddStretchSpacer();
    buttons->Add(close, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(buttons, 0, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, dipPixels(this, 12));
    dialog->SetSizer(layout);
    clear->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { clearWarnings(); });
    close->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { warnings_window_->Close(); });
    dialog->Bind(wxEVT_CHAR_HOOK, [this](wxKeyEvent &event) {
        if (event.GetModifiers() == wxMOD_CONTROL && event.GetKeyCode() == 'C')
            copySelectedWarnings();
        else
            event.Skip();
    });
#endif
    dewarper::gui::setAccessibleName(warnings_tree_, _("Warnings"));
#ifdef __WXMSW__
    warnings_tree_->Bind(wxEVT_TREE_ITEM_ACTIVATED, [this](wxTreeEvent &event) {
        if (const auto target = warningTarget(event.GetItem()))
            revealWarnedImage(*target);
    });
    warnings_tree_->Bind(wxEVT_TREE_ITEM_MENU, [this](wxTreeEvent &event) {
        showWarningMenu(warningTarget(event.GetItem()));
    });
#else
    warnings_tree_->Bind(wxEVT_DATAVIEW_ITEM_ACTIVATED, [this](wxDataViewEvent &event) {
        if (const auto target = warningTarget(event.GetItem()))
            revealWarnedImage(*target);
    });
    warnings_tree_->Bind(wxEVT_DATAVIEW_ITEM_CONTEXT_MENU, [this](wxDataViewEvent &event) {
        showWarningMenu(warningTarget(event.GetItem()));
    });
#endif
    warnings_window_->Bind(wxEVT_CLOSE_WINDOW, [this](wxCloseEvent &) {
        auto *window = warnings_window_;
        warnings_window_ = nullptr;
        warnings_tree_ = nullptr;
        warnings_count_ = nullptr;
        warnings_listed_.clear();
        warning_groups_.clear();
        window->Destroy();
    });
    dewarper::gui::disableNativeTabbing(warnings_window_);
    bindWindowCloseShortcut(warnings_window_);
    refreshWarnings();
    warnings_window_->CentreOnParent();
    warnings_window_->Show();
}
} // namespace dewarper::app
