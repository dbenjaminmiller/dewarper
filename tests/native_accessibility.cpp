#include "../src/gui/accessible_items.hpp"
#include <wx/app.h>
#include <wx/frame.h>
#include <wx/panel.h>
#ifdef __WXMSW__
#include <wx/access.h>
#else
#include <gtk/gtk.h>
#endif
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

class FocusedTestPanel final : public wxPanel {
  public:
    using wxPanel::wxPanel;
    bool HasFocus() const override { return true; }
};

class AccessibilityTestApp final : public wxApp {
  public:
    bool OnInit() override { return true; }
};
wxIMPLEMENT_APP_NO_MAIN(AccessibilityTestApp);
int main(int argc, char **argv) {
    if (!wxEntryStart(argc, argv) || !wxTheApp->CallOnInit())
        return 1;
    std::string failure;
    wxTheApp->CallAfter([&] {
        try {
            using namespace dewarper::gui;
            const auto require = [](bool value, const char *message) {
                if (!value)
                    throw std::runtime_error(message);
            };
            auto frame =
                std::make_unique<wxFrame>(nullptr, wxID_ANY, "Private accessibility check");
            auto *panel = new FocusedTestPanel(frame.get());
            auto items = std::make_shared<AccessibleItems>();
            items->window = panel;
            items->name = "Project images";
            items->list = true;
            std::vector<wxString> identities{"first", "second"};
            std::size_t selected = 0;
            std::set<std::size_t> selected_rows{0};
            items->count = [&] { return identities.size(); };
            int item_reads = 0;
            items->item = [&](std::size_t index) {
                ++item_reads;
                AccessibleItem item{identities.at(index), wxString::Format("Page %zu", index + 1),
                                    "Ready", wxRect(0, 30 * index, 300, 30),
                                    selected_rows.count(index) != 0};
                item.focused = index == selected;
                return item;
            };
            items->select = [&](std::size_t index, AccessibleSelection action) {
                selected = index;
                if (action == AccessibleSelection::Replace)
                    selected_rows = {index};
                else if (action == AccessibleSelection::Add)
                    selected_rows.insert(index);
                else if (action == AccessibleSelection::Remove)
                    selected_rows.erase(index);
                return true;
            };
#ifndef __WXMSW__
            auto *other = new wxPanel(frame.get());
            auto *original = gtk_widget_get_accessible(GTK_WIDGET(other->GetHandle()));
#endif
            installAccessibleItems(items);
#ifdef __WXMSW__
            auto *object = panel->GetAccessible();
            int count = 0;
            wxString name, value;
            require(object && object->GetChildCount(&count) == wxACC_OK && count == 2,
                    "row count missing");
            require(object->GetName(2, &name) == wxACC_OK && name == "Page 2", "row name missing");
            require(object->GetValue(2, &value) == wxACC_OK && value == "Ready",
                    "row value missing");
            require(object->DoDefaultAction(2) == wxACC_OK && selected == 1, "row action failed");
            wxVariant selection;
            require(object->GetSelections(&selection) == wxACC_OK && selection.GetCount() == 1 &&
                        selection[0].GetLong() == 2,
                    "selection enumeration failed");
            selected_rows = {0, 1};
            long first_state = 0, second_state = 0;
            int focused_child = 0;
            wxAccessible *focused_object = nullptr;
            require(object->GetState(1, &first_state) == wxACC_OK &&
                        object->GetState(2, &second_state) == wxACC_OK &&
                        !(first_state & wxACC_STATE_SYSTEM_FOCUSED) &&
                        (second_state & wxACC_STATE_SYSTEM_FOCUSED) &&
                        object->GetFocus(&focused_child, &focused_object) == wxACC_OK &&
                        focused_child == 2,
                    "multiple selected rows hid the current focused row");
            selected_rows = {0};
            require(object->GetState(2, &second_state) == wxACC_OK &&
                        (second_state & wxACC_STATE_SYSTEM_FOCUSED) &&
                        !(second_state & wxACC_STATE_SYSTEM_SELECTED) &&
                        object->GetFocus(&focused_child, &focused_object) == wxACC_OK &&
                        focused_child == 2,
                    "unselected current row lost native focus");
            identities.resize(2001, "extra");
            require(object->GetChildCount(&count) == wxACC_OK && count == 2001,
                    "large list lost rows");
            items->window = nullptr;
            require(object->DoDefaultAction(1) == wxACC_FAIL, "detached action remained live");
#else
            auto *object = gtk_widget_get_accessible(GTK_WIDGET(panel->GetHandle()));
            notifyAccessibleItems(items, true);
            require(item_reads == 0, "unobserved accessibility tree constructed all children");
            require(gtk_widget_get_accessible(GTK_WIDGET(other->GetHandle())) == original,
                    "unrelated widget provider changed");
            require(atk_object_get_n_accessible_children(object) == 2, "row count missing");
            auto *first = atk_object_ref_accessible_child(object, 0);
            auto *second = atk_object_ref_accessible_child(object, 1);
            struct ChangeCounts {
                int added = 0, removed = 0;
                bool published = true;
            } changes;
            g_signal_connect(
                object, "children-changed::add",
                G_CALLBACK(+[](AtkObject *parent, guint index, AtkObject *child, gpointer data) {
                    ++static_cast<ChangeCounts *>(data)->added;
                    auto *queried = atk_object_ref_accessible_child(parent, index);
                    if (queried != child)
                        static_cast<ChangeCounts *>(data)->published = false;
                    if (queried)
                        g_object_unref(queried);
                }),
                &changes);
            g_signal_connect(object, "children-changed::remove",
                             G_CALLBACK(+[](AtkObject *, guint, AtkObject *, gpointer data) {
                                 ++static_cast<ChangeCounts *>(data)->removed;
                             }),
                             &changes);
            int focus_events = 0;
            for (auto *child : {first, second})
                g_signal_connect(child, "state-change::focused",
                                 G_CALLBACK(+[](AtkObject *, const gchar *, gboolean,
                                                gpointer data) { ++*static_cast<int *>(data); }),
                                 &focus_events);
            require(std::string(atk_object_get_name(second)) == "Page 2", "row name missing");
            require(std::string(atk_object_get_description(second)) == "Ready",
                    "row value missing");
            require(atk_action_do_action(ATK_ACTION(second), 0) && selected == 1,
                    "row action failed");
            int menus = 0;
            std::size_t menu_target = 0;
            require(atk_action_get_n_actions(ATK_ACTION(second)) == 1 &&
                        !atk_action_do_action(ATK_ACTION(second), 1),
                    "missing menu action was exposed");
            items->show_menu = [&](std::size_t index) {
                menu_target = index;
                ++menus;
                return true;
            };
            require(atk_action_get_n_actions(ATK_ACTION(second)) == 2 &&
                        std::string(atk_action_get_name(ATK_ACTION(second), 1)) == "popup" &&
                        atk_action_do_action(ATK_ACTION(second), 1) && menus == 0,
                    "native menu action did not defer its popup");
            wxTheApp->ProcessPendingEvents();
            require(menus == 1 && menu_target == 1, "menu targeted the wrong accessible row");
            require(atk_action_do_action(ATK_ACTION(second), 1), "second menu request failed");
            identities[1] = "changed while queued";
            wxTheApp->ProcessPendingEvents();
            require(menus == 1 && !atk_action_do_action(ATK_ACTION(second), 1),
                    "obsolete menu request activated a replacement row");
            identities[1] = "second";
            require(atk_action_do_action(ATK_ACTION(second), 1), "disabled-menu fixture failed");
            panel->Disable();
            wxTheApp->ProcessPendingEvents();
            require(menus == 1 && !atk_action_do_action(ATK_ACTION(second), 1),
                    "disabled provider opened a menu");
            panel->Enable();
            require(atk_selection_get_selection_count(ATK_SELECTION(object)) == 1 &&
                        atk_selection_is_child_selected(ATK_SELECTION(object), 1),
                    "selection enumeration failed");
            require(atk_selection_select_all_selection(ATK_SELECTION(object)) &&
                        atk_selection_get_selection_count(ATK_SELECTION(object)) == 2,
                    "select all failed");
            selected = 1;
            const auto focused = [](AtkObject *object) {
                auto *states = atk_object_ref_state_set(object);
                const bool value = atk_state_set_contains_state(states, ATK_STATE_FOCUSED);
                g_object_unref(states);
                return value;
            };
            require(!focused(first) && focused(second),
                    "multiple selected rows hid the current focused row");
            notifyAccessibleItems(items);
            require(focus_events == 1, "initial focused child did not emit a native state event");
            selected_rows = {0};
            require(!focused(first) && focused(second) &&
                        !atk_selection_is_child_selected(ATK_SELECTION(object), 1),
                    "unselected current row lost native focus");
            require(items->activate(0, identities[0], AccessibleSelection::Focus),
                    "focus-only row action failed");
            notifyAccessibleItems(items);
            require(focus_events == 3, "focus-only movement did not announce both changed states");
            require(atk_selection_clear_selection(ATK_SELECTION(object)) &&
                        atk_selection_get_selection_count(ATK_SELECTION(object)) == 0,
                    "clear selection failed");
            require(atk_action_do_action(ATK_ACTION(second), 0), "selection restore failed");
            identities[0] = "replacement";
            notifyAccessibleItems(items, true);
            require(changes.added == 1 && changes.removed == 1 && changes.published,
                    "identity replacement did not emit child removal and addition");
            require(!atk_action_do_action(ATK_ACTION(first), 0) && selected == 1,
                    "stale row action was delivered");
            auto *replacement = atk_object_ref_accessible_child(object, 0);
            require(atk_action_do_action(ATK_ACTION(replacement), 0) && selected == 0,
                    "replacement row action failed");
            identities.resize(2001, "extra");
            notifyAccessibleItems(items, true);
            require(atk_object_get_n_accessible_children(object) == 2001 && changes.added == 2000 &&
                        changes.published,
                    "large list additions were not announced");
            identities.resize(1);
            notifyAccessibleItems(items, true);
            require(atk_object_get_n_accessible_children(object) == 1 && changes.removed == 2001 &&
                        changes.published,
                    "removed rows were not announced");
            items->window = nullptr;
            require(!atk_action_do_action(ATK_ACTION(second), 0), "detached action remained live");
            g_object_unref(first);
            g_object_unref(second);
            g_object_unref(replacement);
#endif
            require(!frame->IsShown(), "test displayed a window");
        } catch (const std::exception &error) {
            failure = error.what();
        }
        wxTheApp->ExitMainLoop();
    });
    wxTheApp->OnRun();
    wxTheApp->OnExit();
    wxEntryCleanup();
    if (!failure.empty()) {
        std::cerr << failure << '\n';
        return 1;
    }
    std::cout << "native accessibility row, action and lifetime checks passed\n";
    return 0;
}
