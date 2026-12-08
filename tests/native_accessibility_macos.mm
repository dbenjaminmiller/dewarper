#include "../src/gui/accessible_items.hpp"
#include <wx/app.h>
#include <wx/frame.h>
#include <wx/panel.h>
#import <AppKit/AppKit.h>
#include <iostream>
#include <stdexcept>
#include <set>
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
    @autoreleasepool {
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
                auto *panel = new FocusedTestPanel(frame.get(), wxID_ANY, wxDefaultPosition,
                                                   wxSize(300, 200));
                auto items = std::make_shared<AccessibleItems>();
                items->window = panel;
                items->name = "Project images";
                items->list = true;
                std::vector<wxString> identities{"first", "second"};
                std::size_t selected = 0;
                std::set<std::size_t> selected_rows{0};
                items->count = [&] { return identities.size(); };
                items->item = [&](std::size_t index) {
                    AccessibleItem item{
                        identities.at(index), wxString::Format("Page %zu", index + 1), "Ready",
                        wxRect(0, 30 * index, 300, 30), selected_rows.count(index) != 0};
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
                installAccessibleItems(items);
                NSView *view = static_cast<NSView *>(panel->GetHandle());
                id collection = view.accessibilityChildren.firstObject;
                require(collection && [[collection accessibilityRole]
                                          isEqualToString:NSAccessibilityListRole],
                        "list role missing");
                NSArray *children = [collection accessibilityChildren];
                require(children.count == 2, "accessible rows missing");
                id first = [children.firstObject retain];
                id second = children.lastObject;
                require([[second accessibilityLabel] isEqualToString:@"Page 2"],
                        "row name missing");
                require([[second accessibilityValue] isEqualToString:@"Ready"],
                        "row value missing");
                require([second accessibilityPerformPress] && selected == 1,
                        "row action not delivered");
                require(items->focusedIndex() == std::optional<std::size_t>(1) &&
                            items->current(1, "second") && !items->current(1, "first") &&
                            !items->current(2, "second"),
                        "the focused row or a row's identity was not found");
                notifyAccessibleItems(items);
                int menus = 0;
                std::size_t menu_target = 0;
                require(![second accessibilityPerformShowMenu], "missing menu action was accepted");
                items->show_menu = [&](std::size_t index) {
                    menu_target = index;
                    ++menus;
                    return true;
                };
                require([second isAccessibilitySelectorAllowed:@selector(
                                                                   accessibilityPerformShowMenu)] &&
                            [second accessibilityPerformShowMenu] && menus == 0,
                        "menu action did not defer its native popup");
                wxTheApp->ProcessPendingEvents();
                require(menus == 1 && menu_target == 1, "menu targeted the wrong accessible row");
                require([second accessibilityPerformShowMenu], "second menu request failed");
                identities[1] = "changed while queued";
                wxTheApp->ProcessPendingEvents();
                require(menus == 1 && ![second accessibilityPerformShowMenu],
                        "obsolete menu request activated a replacement row");
                identities[1] = "second";
                require([second accessibilityPerformShowMenu], "disabled-menu fixture failed");
                panel->Disable();
                wxTheApp->ProcessPendingEvents();
                require(menus == 1 && ![second accessibilityPerformShowMenu] &&
                            !items->current(1, "second"),
                        "disabled provider opened a menu");
                panel->Enable();
                require([second isAccessibilitySelected], "selection state not current");
                require([[collection accessibilitySelectedRows] count] == 1,
                        "selected rows missing");
                [collection setAccessibilitySelectedRows:@[ first, second ]];
                require(selected_rows == std::set<std::size_t>({0, 1}) &&
                            ![first isAccessibilityFocused] && [second isAccessibilityFocused],
                        "multiple selected rows hid the current focused row");
                selected_rows = {0};
                require(![first isAccessibilityFocused] && [second isAccessibilityFocused] &&
                            ![second isAccessibilitySelected],
                        "unselected current row lost native focus");
                [collection setAccessibilitySelectedRows:@[]];
                require(selected_rows.empty(), "empty selected rows did not clear selection");
                [collection setAccessibilitySelectedRows:@[ second ]];
                auto *other = new wxPanel(frame.get());
                auto other_items = std::make_shared<AccessibleItems>(*items);
                other_items->window = other;
                int foreign_actions = 0;
                other_items->select = [&](std::size_t, AccessibleSelection) {
                    ++foreign_actions;
                    return true;
                };
                installAccessibleItems(other_items);
                NSView *other_view = static_cast<NSView *>(other->GetHandle());
                id other_collection = other_view.accessibilityChildren.firstObject;
                id other_child = [[other_collection accessibilityChildren] firstObject];
                [collection setAccessibilitySelectedRows:@[ other_child ]];
                require(foreign_actions == 0 && selected_rows == std::set<std::size_t>{1},
                        "selected rows activated another accessibility collection");
                const auto bounds = [second accessibilityFrame];
                require(bounds.size.width == 300 && bounds.size.height == 30,
                        "row bounds incorrect");
                identities[0] = "replacement";
                require(![first accessibilityPerformPress] && selected == 1,
                        "stale row activated replacement");
                require(
                    [[[collection accessibilityChildren] firstObject] accessibilityPerformPress],
                    "replacement row could not activate");
                require(selected == 0, "replacement row selected wrong item");
                identities.resize(2001, "extra");
                require([[collection accessibilityChildren] count] == 2001,
                        "large collection lost rows");
                items->window = nullptr;
                require(![first accessibilityPerformPress] && ![first isAccessibilityEnabled],
                        "detached provider retained a live action");
                [first release];
                require(!frame->IsShown(), "accessibility check displayed a window");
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
        std::cout << "native accessibility row, action, identity and lifetime checks passed\n";
        return 0;
    }
}
