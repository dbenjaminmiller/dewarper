void captureEditorLayout(const std::string &name) {
    nlohmann::json controls = nlohmann::json::array();
    const auto pane = frame_->settings_container_->GetScreenRect();
    int clipped = 0, truncated_labels = 0, narrow_fields = 0;
    for (auto *window : descendants(frame_->settings_container_)) {
        const auto size = window->GetSize();
        if (!window->IsShownOnScreen() || size.x <= 0 || size.y <= 0)
            continue;
        const auto bounds = window->GetScreenRect();
        const auto best = window->GetBestSize();
        const bool narrow_field = dynamic_cast<NumberField *>(window) &&
                                  bounds.width < window->GetTextExtent("0000").x + 4;
        if (narrow_field)
            ++narrow_fields;
        const bool has_label =
            dynamic_cast<wxStaticText *>(window) || dynamic_cast<wxButton *>(window) ||
            dynamic_cast<wxCheckBox *>(window) || dynamic_cast<wxRadioButton *>(window);
        wxCoord text_width = 0, text_height = 0;
        if (has_label) {
            wxClientDC dc(window);
            dc.SetFont(window->GetFont());
            dc.GetMultiLineTextExtent(wxControl::GetLabelText(window->GetLabel()), &text_width,
                                      &text_height);
        }
        const bool truncated =
            has_label && (text_width > bounds.width || text_height > bounds.height);
        if (truncated)
            ++truncated_labels;
        const bool outside = bounds.x < pane.x || bounds.GetRight() > pane.GetRight();
        if (outside)
            ++clipped;
        controls.push_back(
            {{"class", wxString(window->GetClassInfo()->GetClassName()).ToStdString()},
             {"label", window->GetLabel().ToStdString()},
             {"bounds", {bounds.x - pane.x, bounds.y - pane.y, bounds.width, bounds.height}},
             {"best", {best.x, best.y}},
             {"text", {text_width, text_height}},
             {"font_points", window->GetFont().GetPointSize()},
             {"truncated_label", truncated},
             {"narrow_number_field", narrow_field},
             {"outside_pane", outside}});
    }
    const auto inspect_bar = [](wxWindow *bar, nlohmann::json &records) {
        int clipped = 0;
        for (auto *window : bar->GetChildren()) {
            if (!window->IsShown())
                continue;
            const auto bounds = window->GetRect();
            wxClientDC dc(window);
            dc.SetFont(window->GetFont());
            wxCoord text_width = 0, text_height = 0;
            dc.GetMultiLineTextExtent(wxControl::GetLabelText(window->GetLabel()), &text_width,
                                      &text_height);
            const bool outside = bounds.x < 0 || bounds.GetRight() >= bar->GetClientSize().x ||
                                 text_width > bounds.width || text_height > bounds.height;
            if (outside)
                ++clipped;
            records.push_back({{"label", window->GetLabel().ToStdString()},
                               {"bounds", {bounds.x, bounds.y, bounds.width, bounds.height}},
                               {"text", {text_width, text_height}},
                               {"clipped", outside}});
        }
        return clipped;
    };
    nlohmann::json toolbar = nlohmann::json::array(), footer = nlohmann::json::array();
    const int clipped_tools = inspect_bar(frame_->edit_controls_button_->GetParent(), toolbar);
    const int clipped_footer = inspect_bar(frame_->canvas_hints_, footer);
    const auto canvas = frame_->canvas_->GetClientSize();
    std::ofstream(folder_ / (name + ".json")) << nlohmann::json{
        {"frame", {frame_->GetSize().x, frame_->GetSize().y}},
        {"pane", {pane.width, pane.height}},
        {"canvas", {canvas.x, canvas.y}},
        {"clipped", clipped},
        {"truncated_labels", truncated_labels},
        {"narrow_number_fields", narrow_fields},
        {"toolbar", toolbar},
        {"clipped_toolbar", clipped_tools},
        {"footer", footer},
        {"clipped_footer", clipped_footer},
        {"controls", controls}}.dump(2);
    std::printf("SELF-TEST layout %s: pane=%dx%d canvas=%dx%d clipped=%d\n", name.c_str(),
                pane.width, pane.height, canvas.x, canvas.y, clipped);
#ifdef __WXGTK__
    frame_->Update();
    auto *root = gdk_get_default_root_window();
    gdk_display_sync(gdk_window_get_display(root));
    const auto rect = frame_->GetScreenRect();
    auto *pixels = gdk_pixbuf_get_from_window(root, rect.x, rect.y, rect.width, rect.height);
    if (pixels) {
        gdk_pixbuf_save(pixels, (folder_ / (name + ".png")).string().c_str(), "png", nullptr,
                        nullptr);
        g_object_unref(pixels);
    }
#endif
    if (!std::getenv("DEWARPER_SELF_TEST_LAYOUT_BASELINE")) {
        check(name + " inspector controls stay within their pane", clipped == 0);
        check(name + " labels fit their native controls", truncated_labels == 0);
        check(name + " number fields remain readable", narrow_fields == 0);
        check(name + " toolbar controls remain visible", clipped_tools == 0);
        check(name + " editing footer controls remain visible", clipped_footer == 0);
        check(name + " preserves a usable preview",
              canvas.x >= dipPixels(frame_, 180) && canvas.y >= dipPixels(frame_, 140));
    }
}

void buildLayoutSteps() {
    const auto fonts = std::make_shared<std::vector<std::pair<wxWindow *, wxFont>>>();
    steps_.push_back(
        {"capture editor fonts", [] {}, [this] { return idle(); },
         [this, fonts] {
             fonts->emplace_back(frame_, frame_->GetFont());
             for (auto *window : descendants(frame_))
                 fonts->emplace_back(window, window->GetFont());
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 3, 0)
             for (auto *button : {frame_->zoom_out_button_, frame_->zoom_in_button_}) {
                 const bool in = button == frame_->zoom_in_button_;
                 const auto expected = in ? wxS("+") : wxS("−");
                 const auto icon = zoomIcon(button, in ? ZoomIcon::In : ZoomIcon::Out, 16);
                 const auto native_has_icon = [button] {
                     auto *image = gtk_button_get_image(GTK_BUTTON(button->GetHandle()));
                     if (!GTK_IS_IMAGE(image) || !gtk_widget_get_visible(image))
                         return false;
                     const auto storage = gtk_image_get_storage_type(GTK_IMAGE(image));
#if wxCHECK_VERSION(3, 2, 0)
                     if (storage != GTK_IMAGE_SURFACE)
                         return false;
#else
                     if (storage != GTK_IMAGE_PIXBUF)
                         return false;
#endif
                     GtkRequisition minimum, natural;
                     gtk_widget_get_preferred_size(image, &minimum, &natural);
                     return natural.width == 16 && natural.height == 16;
                 };
                 check("older GTK zoom button displays its native theme icon",
                       icon.IsOk() && native_has_icon());
                 dewarper::gui::setLegacyGtkButtonIcon(button, {}, expected);
                 auto *native = GTK_BUTTON(button->GetHandle());
                 check("missing theme icon displays native text on the same button",
                       !gtk_button_get_image(native) &&
                           wxString::FromUTF8(gtk_button_get_label(native)) == expected);
                 wxSysColourChangedEvent theme_changed;
                 button->GetEventHandler()->ProcessEvent(theme_changed);
                 check("theme refresh restores the native image after text fallback",
                       native_has_icon());
             }
#endif
         }});
    const std::vector<double> scales = std::getenv("DEWARPER_SELF_TEST_LAYOUT_RUNTIME_FONT")
                                           ? std::vector<double>{1., 1.75}
                                           : std::vector<double>{1.};
    for (const double factor : scales)
        for (const int width : {1100, 800})
            for (int tab = 0; tab != 3; ++tab) {
                const auto name = std::string(factor == 1. ? "normal" : "large") + "-" +
                                  std::to_string(width) + "-tab" + std::to_string(tab);
                steps_.push_back(
                    {name,
                     [this, fonts, factor, width, tab] {
                         for (const auto &[window, original] : *fonts) {
                             auto font = original;
                             font.SetPointSize(
                                 std::max(1, wxRound(original.GetPointSize() * factor)));
                             window->SetFont(font);
                             window->InvalidateBestSize();
                         }
                         frame_->settings_tabs_->SetSelection(tab);
                         frame_->SetSize(dipSize(frame_, width, 700));
                         frame_->Layout();
                         for (auto *page : {frame_->import_page_.get(), frame_->crop_page_.get(),
                                            frame_->export_page_.get()})
                             page->refit();
                     },
                     [this] {
                         return std::chrono::steady_clock::now() - *started_ >
                                std::chrono::milliseconds(400);
                     },
                     [this, name] { captureEditorLayout(name); }});
            }
    steps_.push_back(
        {"resizing preserves typed inspector drafts and selection",
         [this] {
             frame_->settings_tabs_->SetSelection(0);
             frame_->analysis_size_->SetValue("3456");
             frame_->analysis_size_->SetFocus();
             frame_->analysis_size_->SetSelection(1, 3);
             frame_->SetSize(dipSize(frame_, 1100, 700));
             frame_->Layout();
             frame_->import_page_->refit();
             frame_->SetSize(dipSize(frame_, 800, 700));
             frame_->Layout();
             frame_->import_page_->refit();
         },
         [this] {
             return std::chrono::steady_clock::now() - *started_ > std::chrono::milliseconds(400);
         },
         [this] {
             long start = 0, end = 0;
             frame_->analysis_size_->GetSelection(&start, &end);
             check("inspector reflow keeps text and selection",
                   frame_->analysis_size_->GetValue() == "3456" && start == 1 && end == 3);
             check("inspector reflow keeps the current tab",
                   frame_->settings_tabs_->GetSelection() == 0);
             check("narrow editor remains at its requested width",
                   frame_->GetSize().x == dipPixels(frame_, 800));
         }});
    for (const bool crop : {true, false}) {
        const std::string name = crop ? "crop-selected-narrow" : "control-selected-narrow";
        steps_.push_back({name + " preparation",
                          [this, crop] {
                              if (frame_->editingCrop())
                                  frame_->finishCropEditing(false);
                              if (frame_->editing_control_points_)
                                  frame_->toggleControlEditing();
                              frame_->SetSize(dipSize(frame_, 1100, 700));
                              frame_->Layout();
                              if (crop)
                                  frame_->beginCropEditing();
                              else
                                  frame_->toggleControlEditing();
                          },
                          [this, crop] {
                              return idle() && (crop ? frame_->canvas_->showsCropEditor()
                                                     : frame_->canvas_->showsControlPointPreview());
                          },
                          [this, crop] {
                              const auto items = frame_->canvas_->selfTestAccessibility();
                              check("editing layout fixture exposes a selectable handle",
                                    items->get(0).has_value());
                              const auto item = *items->get(0);
                              items->activate(0, item.identity,
                                              dewarper::gui::AccessibleSelection::Replace);
                              frame_->canvas_->SetFocus();
                              frame_->SetSize(dipSize(frame_, 800, 700));
                              frame_->Layout();
                          }});
        steps_.push_back({name, [] {},
                          [this] {
                              return std::chrono::steady_clock::now() - *started_ >
                                     std::chrono::milliseconds(400);
                          },
                          [this, name] { captureEditorLayout(name); }});
    }
    steps_.push_back(
        {"corrections overflow uses the existing enabled actions", [] {}, [this] { return idle(); },
         [this] {
#ifndef __WXOSX__
             wxSysColourChangedEvent theme_changed;
             frame_->corrections_menu_button_->GetEventHandler()->ProcessEvent(theme_changed);
             check("corrections menu retains its native theme indicator",
                   frame_->corrections_menu_button_->GetBitmap().IsOk() ||
                       frame_->corrections_menu_button_->GetLabel().Contains(wxS("▾")));
#endif
             auto menu = frame_->canvasCorrectionsMenu();
             const std::array<wxButton *, 5> buttons{
                 frame_->reset_controls_button_, frame_->clear_controls_button_,
                 frame_->lock_controls_button_, frame_->reset_rectangle_button_,
                 frame_->clear_rectangle_button_};
             check("corrections menu includes all five existing actions",
                   menu->GetMenuItemCount() == 5);
             for (auto *button : buttons) {
                 const auto *item = menu->FindItem(button->GetId());
                 check("overflow item matches current action and enabled state",
                       item && item->GetItemLabel() == button->GetLabel() &&
                           item->IsEnabled() == button->IsEnabled());
                 const bool enabled = button->IsEnabled();
                 int invoked = 0;
                 wxEvtHandler interception;
                 interception.Bind(wxEVT_BUTTON, [&](wxCommandEvent &) { ++invoked; });
                 button->PushEventHandler(&interception);
                 button->Enable();
                 wxCommandEvent command(wxEVT_MENU, button->GetId());
                 menu->ProcessEvent(command);
                 check("overflow routes to the existing button handler", invoked == 1);
                 button->Disable();
                 menu->ProcessEvent(command);
                 check("overflow rechecks a newly disabled action", invoked == 1);
                 button->Enable(enabled);
                 button->PopEventHandler(false);
             }
             frame_->SetSize(dipSize(frame_, 1100, 700));
             frame_->Layout();
         }});
    steps_.push_back({"wide editor restores ordinary correction buttons", [] {},
                      [this] {
                          return std::chrono::steady_clock::now() - *started_ >
                                 std::chrono::milliseconds(400);
                      },
                      [this] {
                          check("ordinary correction buttons return when there is room",
                                !frame_->corrections_menu_button_->IsShown() &&
                                    frame_->reset_controls_button_->IsShown() &&
                                    frame_->clear_controls_button_->IsShown() &&
                                    frame_->lock_controls_button_->IsShown() &&
                                    frame_->reset_rectangle_button_->IsShown() &&
                                    frame_->clear_rectangle_button_->IsShown());
                          frame_->SetSize(dipSize(frame_, 800, 700));
                          frame_->Layout();
                      }});
    steps_.push_back({"repeated refresh preserves a wrapped selection caption",
                      [this] {
                          frame_->toggleControlEditing();
                          frame_->image_list_->Select(2);
                          frame_->updateExportSelection();
                          frame_->Layout();
                      },
                      [this] { return idle(); },
                      [this] {
                          const auto caption = frame_->export_button_->GetLabel();
                          for (int i = 0; i != 5; ++i)
                              frame_->refreshEditor();
                          wxString unwrapped = caption;
                          unwrapped.Replace("\n", " ");
                          check("unchanged selection does not unwrap its button",
                                frame_->export_button_->GetLabel() == caption &&
                                    unwrapped == buttonLabel(_("E&xport Selected Images")));
                          captureEditorLayout("multiple-selection-narrow");
                      }});
}
