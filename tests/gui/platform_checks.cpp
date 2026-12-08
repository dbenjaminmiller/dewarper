static std::vector<wxWindow *> descendants(wxWindow *parent) {
    std::vector<wxWindow *> result;
    for (auto *child : parent->GetChildren()) {
        result.push_back(child);
        auto nested = descendants(child);
        result.insert(result.end(), nested.begin(), nested.end());
    }
    return result;
}
static wxString accessibleName(wxWindow *window) {
#ifdef __WXGTK__
    const auto *name =
        atk_object_get_name(gtk_widget_get_accessible(GTK_WIDGET(window->GetHandle())));
    return name ? wxString::FromUTF8(name) : wxString();
#elif wxUSE_ACCESSIBILITY
    wxString name;
    if (auto *accessible = window->GetAccessible())
        accessible->GetName(wxACC_SELF, &name);
    return name;
#else
    return {};
#endif
}
template <class T> static T *controlNamed(wxWindow *parent, const wxString &name) {
    for (auto *child : descendants(parent)) {
        auto *control = dynamic_cast<T *>(child);
        if (!control)
            continue;
        const auto *labelled = dynamic_cast<wxControl *>(control);
        if ((labelled && labelled->GetLabelText() == name) || accessibleName(control) == name)
            return control;
    }
    return nullptr;
}
void checkPreferencesMenu(wxMenuBar *bar, const std::string &window) {
    check(window + " has application menu commands", bar && bar->FindItem(wxID_PREFERENCES));
#if defined(__WXGTK__)
    wxMenu *menu = nullptr;
    const auto *preferences = bar->FindItem(wxID_PREFERENCES, &menu);
    const int edit = bar->FindMenu(_("&Edit"));
    const auto *quit = bar->FindItem(wxID_EXIT);
    check(window + " uses Edit Preferences and GTK shortcuts",
          edit != wxNOT_FOUND && menu == bar->GetMenu(edit) &&
              preferences->GetItemLabelText() == wxStripMenuCodes(_(L"Prefere&nces…")) &&
              preferences->GetItemLabel().AfterFirst('\t') == "Ctrl+," && quit &&
              quit->GetItemLabelText() == wxStripMenuCodes(_("&Quit")) &&
              quit->GetItemLabel().AfterFirst('\t') == "Ctrl+Q" &&
              bar->FindMenu(_("&Tools")) == wxNOT_FOUND);
#elif defined(__WXMSW__)
    wxMenu *menu = nullptr;
    const auto *preferences = bar->FindItem(wxID_PREFERENCES, &menu);
    const int tools = bar->FindMenu(_("&Tools"));
    check(window + " retains Windows Options and Exit",
          tools != wxNOT_FOUND && menu == bar->GetMenu(tools) &&
              preferences->GetItemLabelText() == wxStripMenuCodes(_(L"&Options…")) &&
              bar->FindItem(wxID_EXIT)->GetItemLabelText() == wxStripMenuCodes(_("E&xit")));
#endif
}
bool settledFor(int milliseconds) const {
    return std::chrono::steady_clock::now() - *started_ > std::chrono::milliseconds(milliseconds);
}
#ifndef __WXOSX__
void checkMnemonics(wxWindow *page, const std::string &name) {
    std::set<wxUniChar> keys;
    for (auto *child : descendants(page)) {
        if (!dynamic_cast<wxStaticText *>(child) && !dynamic_cast<wxCheckBox *>(child) &&
            !dynamic_cast<wxRadioButton *>(child) && !dynamic_cast<wxButton *>(child))
            continue;
        const auto label = child->GetLabel();
        for (std::size_t i = 0; i + 1 < label.size(); ++i) {
            if (label[i] != '&')
                continue;
            if (label[i + 1] == '&') {
                ++i;
                continue;
            }
            check(name + " unique mnemonic: " + label.ToStdString(),
                  keys.insert(wxString(label[i + 1]).Lower()[0]).second);
            break;
        }
    }
}
void capturePreferences(wxWindow &dialog, const char *name) {
#ifdef __WXGTK__
    dialog.Update();
    auto *root = gdk_get_default_root_window();
    gdk_display_sync(gdk_window_get_display(root));
    const auto position = dialog.GetScreenPosition();
    const auto size = dialog.GetSize();
    const auto save = [this, root](const wxRect &area, const std::string &filename) {
        auto *pixels = gdk_pixbuf_get_from_window(root, area.x, area.y, area.width, area.height);
        if (!pixels)
            throw std::runtime_error("native screen capture failed: " + filename);
        GError *error = nullptr;
        const bool saved =
            gdk_pixbuf_save(pixels, (folder_ / filename).string().c_str(), "png", &error, nullptr);
        g_object_unref(pixels);
        const std::string reason = error ? error->message : "screen image save failed";
        if (error)
            g_error_free(error);
        if (!saved)
            throw std::runtime_error(reason);
    };
    save(wxRect(position, size), name);
    if (dynamic_cast<wxDialog *>(&dialog)) {
        save(wxRect(0, 0, gdk_window_get_width(root), gdk_window_get_height(root)),
             std::string("screen-") + name);
        auto *tabs = controlNamed<wxNotebook>(&dialog, wxEmptyString);
        auto *widget = gtk_widget_get_toplevel(GTK_WIDGET(dialog.GetHandle()));
        int x = 0, y = 0;
        gdk_window_get_origin(gtk_widget_get_window(widget), &x, &y);
        std::ofstream(folder_ / (std::string(name) + ".json"))
            << nlohmann::json{{"wx_rectangle", {position.x, position.y, size.x, size.y}},
                              {"native_origin", {x, y}},
                              {"tab", tabs ? tabs->GetSelection() : -1}}
                   .dump(2);
    }
#else
    if (!underWine())
        return;
    dialog.Show();
    wxBitmap picture(dialog.GetClientSize(), 24);
    wxMemoryDC canvas(picture);
    const auto windows = descendants(&dialog);
    const std::function<void(HWND)> print = [&](HWND window) {
        if (!IsWindowVisible(window))
            return;
        RECT client;
        GetClientRect(window, &client);
        POINT origin{0, 0};
        MapWindowPoints(window, dialog.GetHWND(), &origin, 1);
        if (client.right > 0 && client.bottom > 0) {
            wxBitmap own(client.right, client.bottom, 24);
            wxMemoryDC drawing(own);
            drawing.Blit(0, 0, client.right, client.bottom, &canvas, origin.x, origin.y);
            const auto dc = reinterpret_cast<WPARAM>(drawing.GetHDC());
            const auto known = std::find_if(windows.begin(), windows.end(), [&](wxWindow *each) {
                return each->GetHWND() == window;
            });
            if (known != windows.end() && dynamic_cast<wxControl *>(*known)) {
                (*known)->MSWDefWindowProc(WM_PRINTCLIENT, dc, PRF_CLIENT);
            } else {
                SendMessageW(window, WM_ERASEBKGND, dc, 0);
                SendMessageW(window, WM_PRINTCLIENT, dc, PRF_CLIENT);
            }
            canvas.Blit(origin.x, origin.y, client.right, client.bottom, &drawing, 0, 0);
        }
        std::vector<HWND> children;
        for (HWND child = GetWindow(window, GW_CHILD); child; child = GetWindow(child, GW_HWNDNEXT))
            children.push_back(child);
        for (auto child = children.rbegin(); child != children.rend(); ++child)
            print(*child);
    };
    print(dialog.GetHWND());
    canvas.SelectObject(wxNullBitmap);
    check(
        std::string(name) + " drawn",
        picture.ConvertToImage().SaveFile(wxString((folder_ / name).wstring()), wxBITMAP_TYPE_PNG));
#endif
}
void checkFooter(wxDialog &dialog, const std::string &name) {
    auto *close = dialog.FindWindow(wxID_CLOSE);
    auto *reset = controlNamed<wxButton>(&dialog, wxControl::RemoveMnemonics(_("Reset Defaul&ts")));
    const wxRect client(wxPoint(0, 0), dialog.GetClientSize());
    check(name + " keeps the Close and Reset Defaults footer visible",
          close && reset && client.Contains(close->GetRect()) && client.Contains(reset->GetRect()));
}
static wxNotebook *preferenceTabs(wxDialog &dialog) {
    for (auto *child : dialog.GetChildren())
        if (auto *tabs = dynamic_cast<wxNotebook *>(child))
            return tabs;
    return nullptr;
}
static constexpr int kShortTabs = wxCHECK_VERSION(3, 1, 0) ? 0 : 12;
struct PageArea {
    wxSize content, shown;
    bool down() const { return content.y > shown.y + kShortTabs; }
    bool across() const { return content.x > shown.x; }
};
static PageArea pageArea(wxDialog &dialog, std::size_t index) {
    auto *page = preferenceTabs(dialog)->GetPage(index);
    return {page->GetSizer()->CalcMin(), page->GetClientSize()};
}
wxRect preferencesWorkArea() const {
    const int screen = wxDisplay::GetFromWindow(frame_);
    return wxDisplay(screen == wxNOT_FOUND ? 0 : screen).GetClientArea();
}
void recordPreferences(wxDialog &dialog, const std::string &phase) {
    auto *tabs = preferenceTabs(dialog);
    const auto size = dialog.GetSize(), minimum = dialog.GetMinSize();
    const auto work_area = preferencesWorkArea();
    std::string pages_text;
    nlohmann::json pages = nlohmann::json::array();
    for (std::size_t i = 0; i < tabs->GetPageCount(); ++i) {
        auto *page = tabs->GetPage(i);
        const auto area = pageArea(dialog, i);
        const auto window = page->GetSize(), border = page->GetWindowBorderSize();
        const int scroll_bar = wxSystemSettings::GetMetric(wxSYS_VSCROLL_X, page);
        pages.push_back({{"content", {area.content.x, area.content.y}},
                         {"shown", {area.shown.x, area.shown.y}},
                         {"window", {window.x, window.y}},
                         {"border", {border.x, border.y}},
                         {"scroll_bar_metric", scroll_bar},
                         {"scrolls_down", area.down()},
                         {"scrolls_across", area.across()}});
        pages_text +=
            wxString::Format(" | %s content %dx%d shown %dx%d window %dx%d%s%s",
                             tabs->GetPageText(i), area.content.x, area.content.y, area.shown.x,
                             area.shown.y, window.x, window.y, area.down() ? " scrolls down" : "",
                             area.across() ? " scrolls ACROSS" : "")
                .ToStdString();
    }
    preferences_geometry_.push_back(
        {{"phase", phase},
         {"dialog", {size.x, size.y}},
         {"client", {dialog.GetClientSize().x, dialog.GetClientSize().y}},
         {"minimum", {minimum.x, minimum.y}},
         {"work_area", {work_area.x, work_area.y, work_area.width, work_area.height}},
         {"selected", tabs->GetSelection()},
         {"pages", pages}});
    std::ofstream(folder_ / "preferences-geometry.json") << preferences_geometry_.dump(2);
    std::printf("SELF-TEST preferences %s: dialog %dx%d minimum %dx%d%s\n", phase.c_str(), size.x,
                size.y, minimum.x, minimum.y, pages_text.c_str());
    std::fflush(stdout);
}
void checkOpened(wxDialog &dialog, std::size_t page, const std::string &name,
                 const wxRect &work_area) {
    const auto size = dialog.GetSize();
    const auto area = pageArea(dialog, page);
    const bool wide = size.x < work_area.width, tall = size.y < work_area.height;
    check(name + " opens whole where the work area allows",
          size.x <= work_area.width && size.y <= work_area.height && (!wide || !area.across()) &&
              (!wide || !tall || !area.down()));
}
void checkWhole(wxDialog &dialog, std::size_t page, const std::string &name) {
    const auto area = pageArea(dialog, page);
    check(name + " shows its whole page without scrolling", !area.down() && !area.across());
}
void checkNarrowest(wxDialog &dialog, std::size_t page, const std::string &name) {
    const auto area = pageArea(dialog, page);
    check(name + " scrolls only down at the minimum size",
          dialog.GetSize().x == dialog.GetMinSize().x && area.down() && !area.across());
}
void setDiagnostics(bool enabled) {
    wxConfigBase::Get()->Write("EnableDiagnostics", enabled);
    wxConfigBase::Get()->Flush();
    dewarper::gui::settingsChanged();
    application().diagnosticsPreferenceChanged();
}
#endif
#ifdef __WXGTK__
void focusContextTarget(wxWindow *target) {
#if !defined(wxUSE_ACTIVITYINDICATOR) || !wxUSE_ACTIVITYINDICATOR
    if (target == frame_->canvas_) {
        dewarper::gui::LoadingIndicator *indicator = nullptr;
        for (auto *child : target->GetChildren())
            if (auto *candidate = dynamic_cast<dewarper::gui::LoadingIndicator *>(child))
                indicator = candidate;
        check("fallback loading indicator does not take keyboard focus",
              indicator && !indicator->AcceptsFocus());
    }
#endif
    auto *widget = GTK_WIDGET(target->GetHandle());
    auto *top = gtk_widget_get_toplevel(widget);
    const auto trace = [this, target, widget, top](const char *phase) {
        auto *wx_focus = wxWindow::FindFocus();
        auto *native_focus = gtk_window_get_focus(GTK_WINDOW(top));
        const auto wx_class =
            wx_focus ? wxString(wx_focus->GetClassInfo()->GetClassName()) : "none";
        const auto wx_name = wx_focus ? wx_focus->GetName() : "none";
        std::printf("SELF-TEST focus %s target=%p canvas=%d sidebar=%d accepts=%d can-accept=%d "
                    "shown=%d wx-focus=%p class=%s name=%s native-focus=%p/%s\n",
                    phase, static_cast<void *>(target), target == frame_->canvas_,
                    target == frame_->image_list_, target->AcceptsFocus(), target->CanAcceptFocus(),
                    target->IsShownOnScreen(), static_cast<void *>(wx_focus),
                    wx_class.ToUTF8().data(), wx_name.ToUTF8().data(),
                    static_cast<void *>(native_focus),
                    native_focus ? G_OBJECT_TYPE_NAME(native_focus) : "none");
        const auto describe = [](auto &&self, GtkWidget *node, int depth) -> void {
            std::printf("SELF-TEST focus native depth=%d widget=%p/%s can-focus=%d visible=%d "
                        "mapped=%d sensitive=%d has-focus=%d\n",
                        depth, static_cast<void *>(node), G_OBJECT_TYPE_NAME(node),
                        gtk_widget_get_can_focus(node), gtk_widget_get_visible(node),
                        gtk_widget_get_mapped(node), gtk_widget_get_sensitive(node),
                        gtk_widget_has_focus(node));
            if (depth < 3 && GTK_IS_CONTAINER(node)) {
                auto *children = gtk_container_get_children(GTK_CONTAINER(node));
                for (auto *item = children; item; item = item->next)
                    self(self, GTK_WIDGET(item->data), depth + 1);
                g_list_free(children);
            }
        };
        describe(describe, widget, 0);
    };
    trace("before native activation");
    gdk_window_focus(gtk_widget_get_window(top), GDK_CURRENT_TIME);
    gdk_display_sync(gtk_widget_get_display(widget));
    wxYieldIfNeeded();
    trace("after native activation");
    target->SetFocus();
    trace("after wx focus");
    wxYieldIfNeeded();
    trace("after event delivery");
    auto *focused = gtk_window_get_focus(GTK_WINDOW(top));
    check("private display directs context input to its native target",
          target->HasFocus() && focused &&
              (focused == widget || gtk_widget_is_ancestor(focused, widget)));
}
void addContextKeySteps(wxWindow *target, const std::string &name) {
    struct ContextCheck {
        wxEvtHandler handler;
        int count = 0, key_down = 0, character = 0;
        wxPoint position = wxDefaultPosition;
        bool default_position = true;
    };
    const auto state = std::make_shared<ContextCheck>();
    const auto trace = [state, target, name](const char *phase) {
        auto *widget = GTK_WIDGET(target->GetHandle());
        auto *top = gtk_widget_get_toplevel(widget);
        auto *focused = gtk_window_get_focus(GTK_WINDOW(top));
        std::printf("SELF-TEST context %s %s: count=%d position=%d,%d key=%d char=%d wx-focus=%d "
                    "native-focus=%s target=%s related=%d capture=%d\n",
                    name.c_str(), phase, state->count, state->position.x, state->position.y,
                    state->key_down, state->character, target->HasFocus(),
                    focused ? G_OBJECT_TYPE_NAME(focused) : "none", G_OBJECT_TYPE_NAME(widget),
                    focused && (focused == widget || gtk_widget_is_ancestor(focused, widget)),
                    wxWindow::GetCapture() == target);
    };
    const auto settled = [this] { return settledFor(200); };
    steps_.push_back(
        {name + " native Menu key",
         [this, target, state] {
             state->handler.Bind(
                 wxEVT_CONTEXT_MENU, [observed = state.get()](wxContextMenuEvent &event) {
                     ++observed->count;
                     observed->position = event.GetPosition();
                     observed->default_position =
                         observed->default_position && event.GetPosition() == wxDefaultPosition;
                 });
             state->handler.Bind(wxEVT_KEY_DOWN, [observed = state.get()](wxKeyEvent &event) {
                 observed->key_down = event.GetKeyCode();
                 event.Skip();
             });
             state->handler.Bind(wxEVT_CHAR, [observed = state.get()](wxKeyEvent &event) {
                 observed->character = event.GetKeyCode();
                 event.Skip();
             });
             target->PushEventHandler(&state->handler);
             target->SetFocus();
         },
         settled,
         [this, target, state, name] {
             focusContextTarget(target);
             check(name + " has focus before native menu key", target->HasFocus());
             dewarper::test::NativeKeyInput input;
             input.Char(WXK_MENU);
         }});
    steps_.push_back({name + " native Shift F10", [] {}, settled,
                      [this, target, state, name, trace] {
                          trace("Menu");
                          check(name + " Menu delivers keyboard context event",
                                state->count == 1 && state->default_position);
                          state->count = 0;
                          focusContextTarget(target);
                          dewarper::test::NativeKeyInput input;
                          input.Char(WXK_F10, wxMOD_SHIFT);
                      }});
    steps_.push_back({name + " keyboard context completion", [] {}, settled,
                      [this, target, state, name, trace] {
                          trace("Shift F10");
                          target->PopEventHandler(false);
                          check(name + " Shift F10 delivers keyboard context event",
                                state->count == 1 && state->default_position);
                      }});
}
#endif
void checkUpdateMenu(wxMenuBar *bar, const std::string &window) {
#if DEWARPER_UPDATER
#ifdef __WXOSX__
    auto *menu = bar->OSXGetAppleMenu();
#else
    auto *menu = bar->GetMenu(bar->FindMenu(_("&Help")));
#endif
    std::size_t about = 0, update = 0;
    menu->FindChildItem(wxID_ABOUT, &about);
    const auto *item = menu->FindChildItem(kCheckForUpdates, &update);
    check(window + " offers Check for Updates", item != nullptr);
#ifdef __WXOSX__
    check(window + "'s Dewarper menu has Check for Updates right after About",
          update == about + 1 && item->GetItemLabelText() == _(L"Check for Updates…"));
#else
    check(window + "'s Help menu has Check for Updates before About",
          update < about &&
              item->GetItemLabelText() == wxStripMenuCodes(_(L"Check for &Updates…")));
#endif
    wxUpdateUIEvent state(kCheckForUpdates);
    bar->GetFrame()->ProcessWindowEvent(state);
    check(window + "'s Check for Updates is grayed out without a feed",
          state.GetSetEnabled() && !state.GetEnabled());
#else
    bool absent = true;
    for (std::size_t index = 0; index < bar->GetMenuCount(); ++index)
        for (const auto *item : bar->GetMenu(index)->GetMenuItems())
            absent = absent &&
                     item->GetItemLabelText() != wxStripMenuCodes(_(L"Check for &Updates…")) &&
                     item->GetItemLabelText() != _(L"Check for Updates…");
    check(window + " has no Check for Updates", absent);
#endif
}
std::vector<std::vector<wxWindow *>> controlRows(wxWindow *page) {
    std::vector<wxWindow *> controls;
    for (auto *child : page->GetChildren())
        if (child->IsShown())
            controls.push_back(child);
    std::sort(controls.begin(), controls.end(),
              [](wxWindow *a, wxWindow *b) { return a->GetRect().y < b->GetRect().y; });
    std::vector<std::vector<wxWindow *>> rows;
    int bottom = 0;
    for (auto *control : controls) {
        const auto rect = control->GetRect();
        if (rows.empty() || rect.y >= bottom) {
            rows.push_back({});
            bottom = rect.y;
        }
        rows.back().push_back(control);
        bottom = std::max(bottom, rect.y + rect.height);
    }
    return rows;
}
wxRect rowRect(const std::vector<wxWindow *> &row) {
    wxRect rect = row.front()->GetRect();
    for (auto *control : row)
        rect.Union(control->GetRect());
    return rect;
}
#ifdef __WXOSX__
static constexpr int kFlagGap = 6, kGroupGap = 16;
#else
static constexpr int kFlagGap = 7, kGroupGap = 14;
#endif
void checkRows(wxWindow *page, const std::string &name, const std::vector<int> &expected) {
    const auto rows = controlRows(page);
    std::vector<int> gaps;
    std::string measured;
    for (std::size_t index = 1; index < rows.size(); ++index) {
        gaps.push_back(rowRect(rows[index]).y - rowRect(rows[index - 1]).GetBottom() - 1);
        measured += (measured.empty() ? "" : ", ") + std::to_string(gaps.back());
    }
    std::printf("SELF-TEST NOTE: the %s page's gaps between rows: %s\n", name.c_str(),
                measured.c_str());
    std::fflush(stdout);
    bool even = gaps.size() == expected.size();
    for (std::size_t index = 0; even && index < gaps.size(); ++index)
        even = std::abs(gaps[index] - dipPixels(page, expected[index])) <= 2;
    check("the " + name + " page's rows are evenly spaced, " + std::to_string(kFlagGap) +
              " apart within a group and " + std::to_string(kGroupGap) + " between groups",
          even);
    bool filled = true, centred = true, whole = true;
    const wxSize area = page->GetSizer()->CalcMin();
    for (const auto &row : rows) {
        const auto rect = rowRect(row);
        for (auto *control : row) {
            const auto own = control->GetRect();
            const auto best = control->GetBestSize();
            whole = whole && own.width >= best.x && own.height >= best.y &&
                    own.GetRight() < area.x && own.GetBottom() < area.y;
            if (dynamic_cast<wxStaticText *>(control))
                centred = centred && (row.size() == 1 || std::abs((own.y + own.height / 2) -
                                                                  (rect.y + rect.height / 2)) <= 1);
            else
                filled = filled && std::abs(own.height - rect.height) <= 1;
        }
    }
    check("no setting on the " + name + " page sits in a row taller than itself", filled);
    check("the " + name + " page's labels share their controls' centre line", centred);
    check("nothing on the " + name + " page is clipped", whole);
}
static std::vector<engine::ListedGpu> longGpus() {
    return {{"10de:2757:1", "NVIDIA GeForce RTX 4090 Laptop GPU (1)", 0},
            {"10de:2757:2", "NVIDIA GeForce RTX 4090 Laptop GPU (2)", 1}};
}
static void listGpusOn(wxWindow *page, const std::vector<engine::ListedGpu> &gpus) {
    wxThreadEvent listed;
    listed.SetPayload(gpus);
    page->GetEventHandler()->ProcessEvent(listed);
}
static wxChoice *gpuMenu(wxWindow *page) {
    for (auto *child : descendants(page))
        if (auto *menu = dynamic_cast<wxChoice *>(child))
            return menu;
    return nullptr;
}
void checkGpuLayout(wxWindow *page, const std::string &name) {
    checkRows(page, name, {kFlagGap, kFlagGap, kGroupGap});
}
void checkGpuPage() {
    auto *page = createGpuPreferences(application().parentFrame());
    page->Hide();
    auto *menu = gpuMenu(page);
    check("the GPU menu waits, grayed out, for the list",
          menu && !menu->IsEnabled() && menu->GetCount() == 0);
    if (!menu)
        return;
    std::vector<wxString> flags;
    for (auto *child : page->GetChildren())
        if (auto *flag = dynamic_cast<wxCheckBox *>(child))
            flags.push_back(flag->GetLabelText());
    const auto &last = page->GetChildren().GetLast()->GetData();
    check("the GPU Acceleration page has the three checkboxes, then the menu",
          flags ==
                  std::vector<wxString>{
                      wxControl::RemoveMnemonics(_("Use GPU acceleration for &previews")),
                      wxControl::RemoveMnemonics(_("Use GPU acceleration for co&rrections")),
                      wxControl::RemoveMnemonics(_("Use GPU acceleration for &exports"))} &&
              last == menu && controlNamed<wxStaticText>(page, "GPU:"));
    auto *config = wxConfigBase::Get();
    const auto saved = [config] { return config->Read(kGpuKey, wxString("nothing")); };
    const auto choose = [menu](int item) {
        menu->SetSelection(item);
        wxCommandEvent chosen(wxEVT_CHOICE, menu->GetId());
        chosen.SetEventObject(menu);
        chosen.SetInt(item);
        menu->GetEventHandler()->ProcessEvent(chosen);
    };
    const auto both = longGpus();
    const std::vector<engine::ListedGpu> one{both.front()};
    listGpusOn(page, both);
    check("the default GPU is selected, and nothing saved",
          menu->IsEnabled() && menu->GetCount() == 2 && menu->GetSelection() == 0 &&
              menu->GetString(1) == "NVIDIA GeForce RTX 4090 Laptop GPU (2)" &&
              saved() == "nothing");
    choose(1);
    check("a chosen GPU is saved", saved() == "10de:2757:2" && preferredGpu() == "10de:2757:2");
    listGpusOn(page, both);
    check("the saved GPU is selected", menu->GetSelection() == 1);
    listGpusOn(page, one);
    check("with the saved GPU gone, the default is selected and the choice kept",
          menu->GetSelection() == 0 && saved() == "10de:2757:2");
    choose(0);
    check("choosing the GPU shown keeps the one that is gone", saved() == "10de:2757:2");
#ifdef __WXOSX__
    const auto status = engine::gpuStatus();
    check("with the saved GPU gone, the default GPU serves: " + status.description.english(),
          status.available);
#endif
    listGpusOn(page, both);
    check("the saved GPU is selected when it is back", menu->GetSelection() == 1);
    choose(0);
    check("choosing the default GPU saves nothing", saved() == "nothing");
    listGpusOn(page, {});
    check("with no GPU the menu says None, grayed out with its label",
          !menu->IsEnabled() && !controlNamed<wxStaticText>(page, "GPU:")->IsEnabled() &&
              menu->GetStringSelection() == wxGETTEXT_IN_CONTEXT("GPU", "None"));
    page->Destroy();
}
#if DEWARPER_UPDATER
void checkUpdateLayout(wxWindow *page) {
#ifdef __WXOSX__
    std::vector<int> expected{kFlagGap, kFlagGap, kFlagGap, kGroupGap};
#else
    std::vector<int> expected{kFlagGap, kFlagGap, kGroupGap};
#endif
    const auto rows = controlRows(page);
    if (!rows.empty() && rows.front().size() == 1 && dynamic_cast<wxStaticText *>(rows[0][0]))
        expected.insert(expected.begin(), kGroupGap);
    checkRows(page, "Updates", expected);
    auto *checks = controlNamed<wxCheckBox>(
        page, wxControl::RemoveMnemonics(_("Check for updates &automatically")));
    auto *downloads = controlNamed<wxCheckBox>(
        page, wxControl::RemoveMnemonics(_("Automatically &download and install updates")));
    auto *frequency =
        controlNamed<wxStaticText>(page, wxControl::RemoveMnemonics(_("&Frequency:")));
#ifdef __WXOSX__
    check("the frequency and automatic installs are indented together under automatic checks",
          checks && downloads && frequency &&
              frequency->GetPosition().x == downloads->GetPosition().x &&
              downloads->GetPosition().x > checks->GetPosition().x);
#else
    check("the frequency is indented under automatic checks",
          checks && frequency && frequency->GetPosition().x > checks->GetPosition().x);
    check("the Updates page offers no automatic installs", !downloads);
#endif
}
#endif
void checkUpdatePage() {
#if DEWARPER_UPDATER
    auto *page = createUpdatePreferences(application().parentFrame());
    page->Hide();
    page->UpdateWindowUI(wxUPDATE_UI_RECURSE);
    page->SetSize(page->GetBestSize());
    page->Layout();
    for (const auto &label : {_("Check for updates &automatically"),
#ifdef __WXOSX__
                              _("Automatically &download and install updates"),
#endif
                              _("Include &pre-release versions")}) {
        auto *box = controlNamed<wxCheckBox>(page, wxControl::RemoveMnemonics(label));
        check("the Updates page has " + label.ToStdString() + ", grayed out without a feed",
              box && !box->IsEnabled() && !box->GetValue());
    }
    wxChoice *interval = nullptr;
    for (auto *child : descendants(page))
        if (auto *choice = dynamic_cast<wxChoice *>(child))
            interval = choice;
    check("the Updates page offers hourly, daily, weekly and monthly checks, grayed out",
          interval && interval->GetCount() == 4 && !interval->IsEnabled());
    auto *now = controlNamed<wxButton>(page, wxControl::RemoveMnemonics(_("Check &Now")));
    check("the Updates page's Check Now is grayed out without a feed", now && !now->IsEnabled());
    check("the Updates page says updates aren't set up",
          controlNamed<wxStaticText>(page, _(L"Updates aren’t set up in this build of Dewarper.")));
    checkUpdateLayout(page);
    page->Destroy();
#endif
}
void buildPlatformSteps() {
    steps_.push_back(
        {"platform menu placement", [] {}, [this] { return idle(); },
         [this] {
             checkPreferencesMenu(frame_->GetMenuBar(), "editor");
             checkPreferencesMenu(application().parentFrame()->GetMenuBar(), "welcome window");
             checkUpdateMenu(frame_->GetMenuBar(), "the editor");
             checkUpdateMenu(application().parentFrame()->GetMenuBar(), "the welcome window");
             checkUpdatePage();
             if (engine::gpuSupported())
                 checkGpuPage();
         }});
#ifdef __WXGTK__
    steps_.push_back(
        {"launching: the windows name the desktop entry", [] {}, [this] { return idle(); },
         [this] {
             const std::string entry = "org.dbmiller.dewarper";
             GdkWindow *window = gtk_widget_get_window(frame_->GetHandle());
             guchar *data = nullptr;
             gint length = 0;
             std::string wm_class;
             if (window &&
                 gdk_property_get(window, gdk_atom_intern_static_string("WM_CLASS"), GDK_NONE, 0,
                                  1024, FALSE, nullptr, nullptr, &length, &data)) {
                 wm_class.assign(reinterpret_cast<const char *>(data), length);
                 g_free(data);
             }
             const auto instance = wm_class.substr(0, wm_class.find('\0'));
             std::printf("SELF-TEST NOTE: program name %s; WM_CLASS \"%s\", \"%s\"\n",
                         g_get_prgname(), instance.c_str(),
                         wm_class.c_str() + std::min(instance.size() + 1, wm_class.size()));
             check("the program is named as its desktop entry, Wayland's app id",
                   g_get_prgname() == entry);
             check("X11's WM_CLASS names the desktop entry", instance == entry);
         }});
#endif
#ifndef __WXOSX__
    {
        struct SecondLaunch {
            std::unique_ptr<wxProcess> process;
            std::optional<int> status;
            std::chrono::steady_clock::time_point started;
        };
        auto launch = std::make_shared<SecondLaunch>();
        const auto photograph = folder_ / "second launch.png";
        const auto handed = [photograph]() -> EditorFrame * {
            for (auto *document : application().manager()->GetDocuments())
                if (auto *editor = static_cast<DewarperDocument *>(document)->editor();
                    editor && !editor->document_->state.images.empty() &&
                    editor->document_->state.images.front().document->source_path == photograph)
                    return editor;
            return nullptr;
        };
        steps_.push_back(
            {"launching: a second launch hands its photograph to the running copy",
             [launch, photograph] {
                 cv::imwrite(photograph.u8string(),
                             cv::Mat(300, 200, CV_8UC3, cv::Scalar::all(245)));
                 wxEnvVariableHashMap variables;
                 wxGetEnvMap(&variables);
                 wxExecuteEnv environment;
                 for (const auto &variable : variables)
                     if (!variable.first.StartsWith("DEWARPER_SELF_TEST"))
                         environment.env[variable.first] = variable.second;
                 launch->process = std::make_unique<wxProcess>();
                 launch->process->Bind(wxEVT_END_PROCESS, [launch](wxProcessEvent &event) {
                     launch->status = event.GetExitCode();
                 });
                 auto executable = wxStandardPaths::Get().GetExecutablePath().ToStdWstring();
                 auto file = displayPath(photograph).ToStdWstring();
                 wchar_t *command[] = {executable.data(), file.data(), nullptr};
                 launch->started = std::chrono::steady_clock::now();
                 wxExecute(command, wxEXEC_ASYNC, launch->process.get(), &environment);
             },
             [launch, handed] {
                 return (launch->status && handed()) ||
                        std::chrono::steady_clock::now() - launch->started >
                            std::chrono::seconds(40);
             },
             [this, launch, handed] {
                 if (!launch->status)
                     wxProcess::Kill(launch->process->GetPid(), wxSIGKILL);
#if wxCHECK_VERSION(3, 2, 7)
                 const bool ended = launch->status == 0;
#else
                 const bool ended = launch->status.has_value();
#endif
                 check("a second launch ends at once, without a window of its own", ended);
                 auto *editor = handed();
                 check("the running copy opens the photograph the second launch was given",
                       editor != nullptr);
                 editor->document_->discard_changes = true;
                 editor->Close();
             }});
    }
#endif
#ifdef __WXOSX__
    {
        auto before = std::make_shared<dewarper::gui::SelfTestWindowMenu>();
        const auto followed = [](std::shared_ptr<int> polls) {
            return
                [polls] { return dewarper::gui::selfTestWindowMenu().on_screen || ++*polls > 20; };
        };
        const auto settings = []() -> wxTopLevelWindow * {
            for (auto *window : wxTopLevelWindows) {
                auto *top = dynamic_cast<wxTopLevelWindow *>(window);
                auto *frame = dynamic_cast<wxFrame *>(window);
                if (top && top->IsShown() && !(frame && frame->GetMenuBar()))
                    return top;
            }
            return nullptr;
        };
        const auto compare = [](const dewarper::gui::SelfTestWindowMenu &before,
                                const dewarper::gui::SelfTestWindowMenu &after) {
            if (before.items != after.items) {
                for (const auto &item : before.items)
                    std::printf("SELF-TEST NOTE: before: %s\n", item.utf8_str().data());
                for (const auto &item : after.items)
                    std::printf("SELF-TEST NOTE: after: %s\n", item.utf8_str().data());
                std::fflush(stdout);
            }
            return before.items == after.items;
        };
        const auto sound = [this](const std::string &when,
                                  const dewarper::gui::SelfTestWindowMenu &menu) {
            check("the Window menu on screen is AppKit's " + when, menu.on_screen);
            check("the Window menu lists only open windows " + when, menu.windows_open);
            check("the Window menu offers to arrange only an open window " + when,
                  menu.arranging_for_open);
            check("the Window menu has no separators in a row " + when, menu.single_separators);
        };
        steps_.push_back(
            {"window menu of the editor", [this] { frame_->GetMenuBar()->MacInstallMenuBar(); },
             [this, ready = followed(std::make_shared<int>())] { return idle() && ready(); },
             [before, sound] {
                 *before = dewarper::gui::selfTestWindowMenu();
                 for (const auto &item : before->items)
                     std::printf("SELF-TEST NOTE: Window menu: %s\n", item.utf8_str().data());
                 sound("in the editor", *before);
             }});
        steps_.push_back({"window menu of the application's menu bar",
                          [] { wxMenuBar::MacGetCommonMenuBar()->MacInstallMenuBar(); },
                          followed(std::make_shared<int>()),
                          [sound] {
                              sound("in the application's menu bar",
                                    dewarper::gui::selfTestWindowMenu());
                          }});
        steps_.push_back({"window menu of the editor again",
                          [this] { frame_->GetMenuBar()->MacInstallMenuBar(); },
                          followed(std::make_shared<int>()),
                          [this, before, sound, compare] {
                              const auto after = dewarper::gui::selfTestWindowMenu();
                              sound("back in the editor", after);
                              check("the editor's Window menu is as it was, with nothing left over",
                                    compare(*before, after));
                          }});
        steps_.push_back(
            {"window menu with Settings open", [] { application().showPreferencesWindow(); },
             [settings] { return settings() != nullptr; },
             [sound] { sound("with Settings open", dewarper::gui::selfTestWindowMenu()); }});
        steps_.push_back({"window menu after Settings closed",
                          [settings] {
                              if (auto *window = settings())
                                  window->Close();
                              application().CallAfter([] {
                                  for (auto *window : wxTopLevelWindows)
                                      if (auto *frame = dynamic_cast<wxFrame *>(window);
                                          frame && frame->IsShown() && frame->GetMenuBar())
                                          frame->GetMenuBar()->MacInstallMenuBar();
                              });
                          },
                          [this, settings, ready = followed(std::make_shared<int>())] {
                              return !settings() && idle() && ready();
                          },
                          [this, before, sound, compare] {
                              const auto after = dewarper::gui::selfTestWindowMenu();
                              sound("after Settings closed", after);
                              check("the editor's Window menu after Settings is as it was",
                                    compare(*before, after));
                          }});
        const auto show_pane = [settings](int index) {
            auto *tools = dynamic_cast<wxFrame *>(settings())->GetToolBar();
            const int pane = tools->GetToolByPos(index)->GetId();
            wxCommandEvent choose(wxEVT_TOOL, pane);
            tools->ProcessWindowEvent(choose);
            tools->OSXSelectTool(pane);
        };
        const auto shown_page = [settings]() -> wxWindow * {
            for (auto *child : settings()->GetChildren())
                if (child->IsShown() && !dynamic_cast<wxToolBar *>(child))
                    return child;
            return nullptr;
        };
        const auto picture = [this, settings](const std::string &page) {
            for (const std::string appearance : {"light", "dark"})
                check("Settings' " + page + " page pictured in the " + appearance + " appearance",
                      dewarper::gui::selfTestSnapshot(
                          settings(), appearance == "dark",
                          (folder_ / ("settings-" + page + "-" + appearance + ".png")).string()));
        };
        const auto fitted = [this, settings, shown_page,
                             least_width = std::make_shared<int>(0)](const std::string &page) {
            const auto window = settings()->GetClientSize();
            const auto wanted = shown_page()->GetSizer()->CalcMin();
            const auto shown = shown_page()->GetSize();
            std::printf("SELF-TEST NOTE: Settings on %s: %dx%d, its page %dx%d, wanting %dx%d\n",
                        page.c_str(), window.x, window.y, shown.x, shown.y, wanted.x, wanted.y);
            if (window.x > wanted.x && !*least_width)
                *least_width = window.x;
            check("Settings fits " + page, window.x == std::max(wanted.x, *least_width) &&
                                               window.y == wanted.y && shown.x >= wanted.x &&
                                               shown.y >= wanted.y);
            check("Settings' toolbar shows every pane on " + page,
                  dewarper::gui::selfTestToolbarWhole(settings()));
        };
        steps_.push_back(
            {"Settings panes: General, Defaults, GPU Acceleration and Updates",
             [] { application().showPreferencesWindow(); },
             [settings] { return settings() != nullptr; },
             [this, settings] {
                 auto *window = dynamic_cast<wxFrame *>(settings());
                 auto *tools = window ? window->GetToolBar() : nullptr;
                 std::vector<wxString> labels;
                 for (int index = 0; tools && index < static_cast<int>(tools->GetToolsCount());
                      ++index)
                     labels.push_back(tools->GetToolByPos(index)->GetLabel());
                 check("Settings shows General, Defaults, GPU Acceleration and Updates",
                       labels == std::vector<wxString>{_("General"), _("Defaults"),
                                                       _("GPU Acceleration"), _("Updates")});
             }});
        steps_.push_back({"Settings panes: General pictured", [] {},
                          [this] { return settledFor(1500); },
                          [picture, fitted, show_pane] {
                              fitted("General");
                              picture("general");
                              show_pane(2);
                          }});
        steps_.push_back({"Settings panes: GPU Acceleration pictured and laid out", [] {},
                          [this] { return settledFor(1500); },
                          [this, settings, picture, fitted, shown_page] {
                              check("Settings shows the GPU Acceleration page",
                                    settings()->GetTitle() == _("GPU Acceleration"));
                              auto *menu = gpuMenu(shown_page());
                              const auto gpus = engine::listGpus();
                              check("the GPU menu lists this Mac's GPUs",
                                    menu && menu->IsEnabled() && menu->GetCount() == gpus.size() &&
                                        menu->GetStringSelection() ==
                                            wxString::FromUTF8(gpus.front().name));
                              fitted("GPU Acceleration");
                              checkGpuLayout(shown_page(), "GPU Acceleration");
                              picture("gpu");
                              listGpusOn(shown_page(), longGpus());
                          }});
        steps_.push_back({"Settings panes: GPU Acceleration with a long name", [] {},
                          [this] { return settledFor(1500); },
                          [picture, fitted, shown_page, this] {
                              fitted("GPU Acceleration with a long name");
                              checkGpuLayout(shown_page(), "GPU Acceleration (a long name)");
                              picture("gpu-long-name");
                              listGpusOn(shown_page(), {});
                          }});
        steps_.push_back({"Settings panes: GPU Acceleration without a GPU", [] {},
                          [this] { return settledFor(1500); },
                          [picture, fitted, shown_page, show_pane, this] {
                              fitted("GPU Acceleration without a GPU");
                              checkGpuLayout(shown_page(), "GPU Acceleration (None)");
                              picture("gpu-none");
                              show_pane(3);
                          }});
        steps_.push_back({"Settings panes: Updates pictured and laid out", [] {},
                          [this] { return settledFor(1500); },
                          [this, settings, picture, fitted, shown_page, show_pane] {
                              check("Settings shows the Updates page",
                                    settings()->GetTitle() == _("Updates"));
                              fitted("Updates");
                              picture("updates");
#if DEWARPER_UPDATER
                              checkUpdateLayout(shown_page());
#endif
                              show_pane(0);
                          }});
        steps_.push_back({"Settings panes: General again", [] {},
                          [this] { return settledFor(1500); },
                          [settings, fitted] {
                              fitted("General again");
                              settings()->Close();
                          }});
        const auto reset_button = [settings]() -> wxButton * {
            auto *window = settings();
            return window ? controlNamed<wxButton>(window, _("Reset Defaults")) : nullptr;
        };
        const auto press = [reset_button] {
            auto *reset = reset_button();
            auto *pressed = new wxCommandEvent(wxEVT_BUTTON, reset->GetId());
            pressed->SetEventObject(reset);
            reset->GetEventHandler()->QueueEvent(pressed);
        };
        const auto sheet = [settings] {
            auto *window = settings();
            return window ? wxString::FromUTF8(dewarper::gui::selfTestSheetText(window))
                          : wxString();
        };
        steps_.push_back(
            {"Reset Defaults: the Defaults page", [] { application().showPreferencesWindow(); },
             [settings] { return settings() != nullptr; }, [show_pane] { show_pane(1); }});
        steps_.push_back({"Reset Defaults asks first", [] {},
                          [this, reset_button] { return reset_button() && settledFor(1000); },
                          [press] {
                              wxConfigBase::Get()->Write("/Defaults/Scale", 1.5);
                              dewarper::gui::settingsChanged();
                              press();
                          }});
        steps_.push_back(
            {"Reset Defaults: the question", [] {}, [sheet] { return !sheet().empty(); },
             [this, settings, sheet] {
                 check("Reset Defaults asks, in a sheet on Settings, whether to reset them all",
                       sheet().Contains(_("Are you sure you want to reset all defaults?")) &&
                           sheet().Contains(_(L"You can’t undo this action.")));
                 check("the question pictured",
                       dewarper::gui::selfTestSnapshotSheet(
                           settings(), (folder_ / "reset-defaults-alert.png").string()));
                 dewarper::gui::selfTestEndSheet(settings(), 1);
             }});
        steps_.push_back({"Reset Defaults: canceled", [] {}, [sheet] { return sheet().empty(); },
                          [this, press] {
                              check("Cancel keeps the defaults",
                                    dewarper::gui::loadDefaultRendering().scale == 1.5);
                              press();
                          }});
        steps_.push_back({"Reset Defaults: asked again", [] {},
                          [sheet] { return !sheet().empty(); },
                          [settings] { dewarper::gui::selfTestEndSheet(settings(), 0); }});
        steps_.push_back({"Reset Defaults: reset", [] {}, [sheet] { return sheet().empty(); },
                          [this, settings] {
                              check("Reset resets the defaults",
                                    dewarper::gui::loadDefaultRendering().scale == 1.);
                              settings()->Close();
                          }});
    }
#endif
#ifndef __WXOSX__
    steps_.push_back(
        {"preferences opens with whole pages",
         [this] {
             preferences_work_area_ = preferencesWorkArea();
             preferences_ = createPreferencesDialog(frame_);
#ifdef __WXGTK__
             wxUIActionSimulator pointer;
             pointer.MouseMove(1, 1);
             preferences_->Show();
#endif
         },
         [this] { return settledFor(500); },
         [this] {
             auto &dialog = *preferences_;
             auto *tabs = preferenceTabs(dialog);
             std::vector<wxString> expected{_("General"), _("Defaults")}, names;
             if (engine::gpuSupported())
                 expected.push_back(_("GPU Acceleration"));
#if DEWARPER_UPDATER
             expected.push_back(_("Updates"));
#endif
             bool scrollable = tabs != nullptr;
             for (std::size_t i = 0; tabs && i < tabs->GetPageCount(); ++i) {
                 names.push_back(tabs->GetPageText(i));
                 scrollable = scrollable && dynamic_cast<PreferencesPage *>(tabs->GetPage(i));
             }
             check("preferences has its pages, GPU Acceleration after Defaults", names == expected);
             check("preferences' pages are scrollable", scrollable);
             check("preferences is resizable with dismissal separate from apply",
                   (dialog.GetWindowStyleFlag() & wxRESIZE_BORDER) &&
                       dialog.GetAffirmativeId() == wxID_NONE &&
                       dialog.GetEscapeId() == wxID_CLOSE);
             auto *reset =
                 controlNamed<wxButton>(&dialog, wxControl::RemoveMnemonics(_("Reset Defaul&ts")));
             check("Reset Defaults is hidden on General", reset && !reset->IsShown());
             for (std::size_t i = 0; i < tabs->GetPageCount(); ++i)
                 checkMnemonics(tabs->GetPage(i), tabs->GetPageText(i).ToStdString());
             capturePreferences(dialog, "preferences-general.png");
             recordPreferences(dialog, "opened on General");
             checkOpened(dialog, 0, "General", preferences_work_area_);
             tabs->SetSelection(1);
             dialog.Layout();
             check("Reset Defaults is beside Close on Defaults",
                   reset->IsShown() && reset->GetParent() == &dialog &&
                       reset->GetPosition().y == dialog.FindWindow(wxID_CLOSE)->GetPosition().y);
         }});
    steps_.push_back({"preferences Defaults as opened", [] {}, [this] { return settledFor(300); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "opened on Defaults");
                          checkOpened(dialog, 1, "Defaults", preferences_work_area_);
                          capturePreferences(dialog, "preferences-defaults.png");
                          defaults_height_ = pageArea(dialog, 1).content.y;
                      }});
    if (engine::gpuSupported())
        for (const std::string variant : {"listed", "long-name", "none"})
            steps_.push_back(
                {"preferences GPU Acceleration " + variant,
                 [this, variant] {
                     auto *tabs = preferenceTabs(*preferences_);
                     tabs->SetSelection(2);
                     if (variant != "listed")
                         listGpusOn(tabs->GetPage(2), variant == "none"
                                                          ? std::vector<engine::ListedGpu>{}
                                                          : longGpus());
                 },
                 [this] {
                     return settledFor(300) &&
                            gpuMenu(preferenceTabs(*preferences_)->GetPage(2))->GetCount() > 0;
                 },
                 [this, variant] {
                     auto &dialog = *preferences_;
                     auto *tabs = preferenceTabs(dialog);
                     const auto name = "GPU Acceleration, " + variant;
                     recordPreferences(dialog, name);
                     for (const auto &item : gpuMenu(tabs->GetPage(2))->GetStrings())
                         std::printf("SELF-TEST NOTE: %s: %s\n", name.c_str(),
                                     item.utf8_str().data());
                     checkOpened(dialog, 2, name, preferences_work_area_);
                     checkGpuLayout(tabs->GetPage(2), name);
                     capturePreferences(dialog, ("preferences-gpu-" + variant + ".png").c_str());
                     tabs->SetSelection(1);
                 }});
    steps_.push_back({"preferences Defaults with diagnostics", [this] { setDiagnostics(true); },
                      [this] { return settledFor(300); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "diagnostics on Defaults");
                          check("diagnostics show their rows on Defaults",
                                pageArea(dialog, 1).content.y > defaults_height_);
                          checkOpened(dialog, 1, "Defaults with diagnostics",
                                      preferences_work_area_);
                          capturePreferences(dialog, "preferences-defaults-diagnostics.png");
                          dialog.SetSize(dialog.GetMinSize());
                      }});
    steps_.push_back({"preferences Defaults with diagnostics at the minimum size", [] {},
                      [this] { return settledFor(300); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "diagnostics on Defaults at the minimum size");
                          checkNarrowest(dialog, 1, "Defaults with diagnostics");
                          setDiagnostics(false);
                          fitPreferencesDialog(dialog, wxRect(0, 0, 4000, 3000));
                      }});
    steps_.push_back({"preferences whole Defaults", [] {}, [this] { return settledFor(300); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "whole on Defaults");
                          checkWhole(dialog, 1, "Defaults");
                          preferenceTabs(dialog)->SetSelection(0);
                      }});
    steps_.push_back({"preferences whole General", [] {}, [this] { return settledFor(300); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "whole on General");
                          checkWhole(dialog, 0, "General");
                          dialog.SetSize(dialog.GetMinSize());
                      }});
    steps_.push_back({"preferences General at the minimum size", [] {},
                      [this] { return settledFor(300); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "minimum on General");
                          checkNarrowest(dialog, 0, "General");
                          preferenceTabs(dialog)->SetSelection(1);
                      }});
    steps_.push_back(
        {"preferences Defaults at the minimum size", [] {}, [this] { return settledFor(300); },
         [this] {
             auto &dialog = *preferences_;
             auto *tabs = preferenceTabs(dialog);
             auto *reset =
                 controlNamed<wxButton>(&dialog, wxControl::RemoveMnemonics(_("Reset Defaul&ts")));
             recordPreferences(dialog, "minimum on Defaults");
             checkNarrowest(dialog, 1, "Defaults");
             auto *defaults = static_cast<PreferencesPage *>(tabs->GetPage(1));
             const auto position = reset->GetPosition();
             defaults->Scroll(0, 10000);
             check("scrolling settings does not move the footer",
                   defaults->GetViewStart().y > 0 && reset->GetPosition() == position);
             auto *scale = controlNamed<NumberField>(
                 tabs->GetPage(1), wxControl::RemoveMnemonics(_("Output &scale")));
             check("Defaults scale has a clean accessible label", scale != nullptr);
             const auto &current = frame_->document_->state.current();
             const auto rendering = current.renderOptions(current.page).scale;
             wxConfigBase::Get()->Write("ShowIntroWindowOnStartup", false);
             scale->setCanonicalValue("1.23456789");
             wxCommandEvent enter(wxEVT_TEXT_ENTER, scale->GetId());
             enter.SetEventObject(scale);
             scale->GetEventHandler()->ProcessEvent(enter);
             check("numeric Enter applies without dismissing settings",
                   std::abs(dewarper::gui::loadDefaultRendering().scale - 1.23456789) < 1e-12);
             auto *despite = controlNamed<wxCheckBox>(
                 tabs->GetPage(1), wxControl::RemoveMnemonics(wxGetTranslation(
                                       dewarper::gui::kExportDespiteWarningsLabel)));
             check("Defaults has Export image despite warnings", despite != nullptr);
             if (despite) {
                 despite->SetValue(false);
                 wxCommandEvent toggled(wxEVT_CHECKBOX, despite->GetId());
                 toggled.SetEventObject(despite);
                 despite->GetEventHandler()->ProcessEvent(toggled);
             }
             wxCommandEvent reset_event(wxEVT_BUTTON, reset->GetId());
             reset_event.SetEventObject(reset);
             dewarper::gui::self_test_reset_answer = false;
             reset->GetEventHandler()->ProcessEvent(reset_event);
             check("Reset Defaults asks first, and Cancel keeps the defaults",
                   !dewarper::gui::self_test_reset_answer &&
                       std::abs(dewarper::gui::loadDefaultRendering().scale - 1.23456789) < 1e-12);
             dewarper::gui::self_test_reset_answer = true;
             reset->GetEventHandler()->ProcessEvent(reset_event);
             check("Reset Defaults leaves General and current page settings alone",
                   dewarper::gui::loadDefaultRendering().scale == 1. &&
                       !wxConfigBase::Get()->ReadBool("ShowIntroWindowOnStartup", true) &&
                       current.renderOptions(current.page).scale == rendering);
             check("Reset Defaults shows Export image despite warnings on, its default",
                   despite && despite->GetValue() &&
                       dewarper::gui::loadDefaultExportDespiteWarnings());
             fitPreferencesDialog(dialog, wxRect(20, 30, 640, 480));
             check("initial dialog fits the selected monitor work area",
                   wxRect(20, 30, 640, 480).Contains(dialog.GetScreenRect()));
             checkFooter(dialog, "ordinary size");
             std::vector<std::pair<wxWindow *, wxFont>> fonts;
             for (auto *child : descendants(&dialog))
                 fonts.emplace_back(child, child->GetFont());
             for (const auto &[child, original] : fonts) {
                 auto font = original;
                 font.SetPointSize(static_cast<int>(std::lround(font.GetPointSize() * 1.75)));
                 child->SetFont(font);
                 child->InvalidateBestSize();
             }
         }});
    steps_.push_back({"preferences large fonts", [] {}, [this] { return settledFor(500); },
                      [this] {
                          auto &dialog = *preferences_;
                          auto *tabs = preferenceTabs(dialog);
                          for (auto *child : descendants(&dialog))
                              child->InvalidateBestSize();
                          for (std::size_t i = 0; i < tabs->GetPageCount(); ++i)
                              static_cast<PreferencesPage *>(tabs->GetPage(i))->FitInside();
                          dialog.InvalidateBestSize();
                          fitPreferencesDialog(dialog, wxRect(20, 30, 720, 520));
                          dialog.SetSize(dialog.GetMinSize());
                          dialog.Layout();
                          checkFooter(dialog, "large font at minimum size");
                          fitPreferencesDialog(dialog, wxRect(0, 0, 4000, 3000));
                          dialog.SetSize(dialog.GetMinSize());
                          dialog.Layout();
                      }});
    steps_.push_back({"preferences large fonts at the minimum size", [] {},
                      [this] { return settledFor(500); },
                      [this] {
                          auto &dialog = *preferences_;
                          recordPreferences(dialog, "large fonts at the minimum size");
                          checkNarrowest(dialog, 1, "Defaults with large fonts");
                          fitPreferencesDialog(dialog, wxRect(20, 30, 720, 520));
                          dialog.Layout();
                      }});
    if (engine::gpuSupported())
        steps_.push_back({"preferences GPU Acceleration with large fonts",
                          [this] {
                              auto *tabs = preferenceTabs(*preferences_);
                              tabs->SetSelection(2);
                              listGpusOn(tabs->GetPage(2), longGpus());
                              fitPreferencesDialog(*preferences_, wxRect(0, 0, 4000, 3000));
                          },
                          [this] { return settledFor(500); },
                          [this] {
                              auto &dialog = *preferences_;
                              recordPreferences(dialog, "GPU Acceleration with large fonts");
                              checkWhole(dialog, 2, "GPU Acceleration with large fonts");
                              checkGpuLayout(preferenceTabs(dialog)->GetPage(2),
                                             "GPU Acceleration (large fonts)");
                              capturePreferences(dialog, "preferences-gpu-large-font.png");
                              preferenceTabs(dialog)->SetSelection(1);
                              fitPreferencesDialog(dialog, wxRect(20, 30, 720, 520));
                              dialog.Layout();
                          }});
    steps_.push_back(
        {"native preferences dismissal", [] {}, [this] { return settledFor(750); },
         [this] {
             capturePreferences(*preferences_, "preferences-defaults-large-font.png");
             preferences_->Hide();
             preferences_.reset();
#ifdef __WXGTK__
             auto dialog = createPreferencesDialog(frame_);
             auto *tabs = dynamic_cast<wxNotebook *>(dialog->GetChildren().GetFirst()->GetData());
             check("native preferences notebook exists", tabs != nullptr);
             auto *jobs = controlNamed<wxSpinCtrl>(tabs->GetPage(0),
                                                   _("Number of images to process simultaneously"));
             auto *scale = controlNamed<NumberField>(
                 tabs->GetPage(1), wxControl::RemoveMnemonics(_("Output &scale")));
             wxEvtHandler events;
             wxTimer timer(&events);
             int phase = 0;
             bool stayed_open = false, mnemonic_focus = false, jobs_focus = false;
             events.Bind(wxEVT_TIMER, [&](wxTimerEvent &) {
                 dewarper::test::NativeKeyInput input;
                 if (++phase == 1) {
                     auto *widget = gtk_widget_get_toplevel(GTK_WIDGET(dialog->GetHandle()));
                     gdk_window_focus(gtk_widget_get_window(widget), GDK_CURRENT_TIME);
                     gdk_display_sync(gtk_widget_get_display(widget));
                     input.Char('n', wxMOD_ALT);
                 } else if (phase == 2) {
                     for (auto *focused = wxWindow::FindFocus(); focused;
                          focused = focused->GetParent())
                         jobs_focus = jobs_focus || focused == jobs;
                     tabs->SetSelection(1);
                 } else if (phase == 3) {
                     input.Char('s', wxMOD_ALT);
                 } else if (phase == 4) {
                     mnemonic_focus = scale->HasFocus();
                     scale->SetFocus();
                     scale->setCanonicalValue("1.125");
                 } else if (phase == 5) {
                     input.Char(WXK_RETURN);
                 } else if (phase == 6) {
                     stayed_open =
                         dialog->IsModal() && dewarper::gui::loadDefaultRendering().scale == 1.125;
                     input.Char(WXK_ESCAPE);
                 } else if (phase >= 10 && dialog->IsModal()) {
                     dialog->EndModal(wxID_ABORT);
                 }
             });
             timer.Start(150);
             const int result = dialog->ShowModal();
             timer.Stop();
             std::printf(
                 "SELF-TEST native preferences input: jobs=%d scale=%d enter=%d result=%d\n",
                 jobs_focus, mnemonic_focus, stayed_open, result);
             check("native General mnemonic focuses the jobs control", jobs_focus);
             check("native Defaults mnemonic focuses its numeric field", mnemonic_focus);
             check("actual GTK Return commits without closing", stayed_open);
             check("actual GTK Escape dismisses immediate settings", result == wxID_CANCEL);
             dialog = createPreferencesDialog(frame_);
             wxTheApp->CallAfter([&dialog] {
                 wxCommandEvent close(wxEVT_BUTTON, wxID_CLOSE);
                 close.SetEventObject(dialog->FindWindow(wxID_CLOSE));
                 dialog->GetEventHandler()->ProcessEvent(close);
             });
             check("native Close dismisses settings", dialog->ShowModal() == wxID_CANCEL);
#endif
         }});
#ifdef __WXGTK__
    addContextKeySteps(frame_->image_list_, "sidebar");
    addContextKeySteps(frame_->canvas_, "canvas");
    steps_.push_back({"focused native canvas cue",
                      [this] {
                          frame_->canvas_->SetFocus();
                          frame_->canvas_->Refresh();
                      },
                      [] { return true; },
                      [this] {
                          check("canvas receives native keyboard focus",
                                frame_->canvas_->HasFocus());
                          capturePreferences(*frame_->canvas_, "canvas-focused.png");
                          frame_->image_list_->SetFocus();
                          frame_->canvas_->Refresh();
                      }});
    steps_.push_back({"unfocused native canvas cue", [] {}, [] { return true; },
                      [this] {
                          check("canvas focus cue follows native focus",
                                !frame_->canvas_->HasFocus());
                          capturePreferences(*frame_->canvas_, "canvas-unfocused.png");
                      }});
#endif
#endif
}
#ifndef __WXOSX__
std::unique_ptr<wxDialog> preferences_;
wxRect preferences_work_area_;
int defaults_height_ = 0;
nlohmann::json preferences_geometry_ = nlohmann::json::array();
#endif
