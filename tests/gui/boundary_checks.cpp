std::optional<engine::PageBoundary> boundary_line_;

const engine::ProjectImage &boundaryImage() const { return frame_->document_->state.images.at(0); }
bool manualPages() const {
    const auto &image = boundaryImage();
    return image.document->pages.size() == 2 && image.document->options.boundary &&
           image.document->options.boundary == image.analysisOptions(0).boundary &&
           image.document->options.boundary == image.analysisOptions(1).boundary;
}
bool editedPage() const {
    const auto &controls = boundaryImage().document->pages.at(0).controls;
    return std::any_of(controls.begin(), controls.end(),
                       [](const auto &control) { return control.edited; });
}
bool boundaryShown() const {
    return frame_->canvas_->showsControlPointPreview() && idle() && !changing() &&
           frame_->pageFolds() && frame_->pageFolds()->boundary;
}
double boundaryColumn() const {
    const auto &image = frame_->document_->state.current();
    const auto &line = frame_->pageFolds()->lines.at(*frame_->pageFolds()->boundary);
    double column = 0, nearest = std::numeric_limits<double>::infinity();
    for (const auto &point : line) {
        const auto source = engine::pageToSource(*image.document, image.page, point);
        if (std::abs(source.y - 340) < nearest) {
            nearest = std::abs(source.y - 340);
            column = source.x;
        }
    }
    return column;
}
wxPoint photographPlace(double x, double y) const {
    const auto &image = frame_->document_->state.current();
    return frame_->canvas_->selfTestOnCanvas(
        engine::sourceToPage(*image.document, image.page, {x, y}));
}
void dragBoundary(double to) {
    dragAndDrop(frame_->canvas_, photographPlace(boundaryColumn(), 340), photographPlace(to, 340));
}
std::unique_ptr<wxMenu> menuAt(double x, double y) {
    return frame_->canvas_->selfTestContextMenu(
        frame_->canvas_->ClientToScreen(photographPlace(x, y)));
}
bool splitOffered() {
    wxUpdateUIEvent event(kSplitPages);
    frame_->ProcessEvent(event);
    return frame_->GetMenuBar()->FindItem(kSplitPages) && event.GetEnabled();
}

wxPoint nearestDropped(const std::vector<cv::Point2d> &line) const {
    const cv::Point2d dropped(dropped_at_.x, dropped_at_.y);
    cv::Point2d nearest(-1000., -1000.);
    for (std::size_t i = 1; i < line.size(); ++i) {
        const auto a = frame_->canvas_->selfTestInView(line[i - 1]),
                   b = frame_->canvas_->selfTestInView(line[i]);
        const cv::Point2d from(a.x, a.y), along(b.x - a.x, b.y - a.y);
        const double t =
            std::clamp((dropped - from).dot(along) / std::max(1., along.dot(along)), 0., 1.);
        if (cv::norm(from + along * t - dropped) < cv::norm(nearest - dropped))
            nearest = from + along * t;
    }
    return wxPoint(wxRound(nearest.x), wxRound(nearest.y));
}
wxPoint boundaryOfDocument() const {
    const auto &image = frame_->document_->state.current();
    if (!image.document->options.boundary)
        return wxPoint(-1, -1);
    return nearestDropped(
        engine::pageFoldLines(*image.document, image.page,
                              {engine::pageFolds(*image.document, image.page).back()})
            .front());
}
void buildDroppedBoundarySteps() {
    const auto step = [this](const std::string &name, std::function<bool()> ready,
                             std::function<void()> verify) {
        steps_.push_back({"dropped handles: " + name, [] {}, std::move(ready), std::move(verify)});
    };
    const auto shown = [this] { return boundaryShown(); };
    const auto dropped = [this, step](const std::string &name, std::function<bool()> ready,
                                      std::function<wxPoint()> drop) {
        step(name, std::move(ready), [this, name, drop] {
            self_test_hold_corrections = true;
            dropping([this] { return boundaryOfDocument(); });
            dropped_at_ = drop();
            check(name + " changes the image", changing());
            checkShown(name + ": shown while the edit is made",
                       nearestDropped(frame_->canvas_->selfTestChangingBoundary().line),
                       dropped_at_);
        });
        step(
            name + " while the pages are corrected again",
            [this] { return frame_->page_edits_.empty(); },
            [this, name] {
                check(name + " corrects the pages again",
                      frame_->document_->state.corrections.size() == 1);
                checkShown(name + ": shown while the pages are corrected again",
                           nearestDropped(frame_->canvas_->selfTestChangingBoundary().line),
                           dropped_at_);
                self_test_hold_corrections = false;
            });
        step(
            name + " stays where it was dropped", [this] { return redrawnAfterDrop(); },
            [this, name] { checkDropped(name + " stays where it was dropped"); });
    };
    const auto at = [this](double x, double y) {
        const auto &image = frame_->document_->state.current();
        return engine::sourceToPage(*image.document, image.page, {x, y});
    };
    const auto drag = [this](cv::Point2d from, wxSize by) {
        showInMiddle(from);
        const auto press = frame_->canvas_->selfTestOnCanvas(from);
        return dragAndDrop(frame_->canvas_, press, press + by);
    };

    step(
        "a pair of pages", [this] { return idle(); },
        [this] {
            apply_dewarping_preference = true;
            beginProject({musicFacingTitle("dropped-boundary.png")});
            choose(0);
            frame_->showControlPoints();
            frame_->canvas_->setStaffPointsLocked(true);
            watchFirstPlacements();
        });
    step("a page boundary zoomed in", shown, [this] { frame_->canvas_->setZoom(1.5); });
    dropped("a page boundary", shown, [this, at, drag] {
        const double column = boundaryColumn();
        const auto scale = frame_->canvas_->selfTestInView(at(column, 340)) -
                           frame_->canvas_->selfTestInView(at(column - 200, 340));
        return drag(at(column, 340), wxSize(-scale.x, 0));
    });
    dropped("a tilted page boundary", shown, [this, drag] {
        const auto line = frame_->canvas_->selfTestFoldShape(*frame_->pageFolds()->boundary).line;
        return drag(line.front(), wxSize(-45, 0));
    });
    step("a point added to the page boundary", shown, [this] {
        const auto line = frame_->canvas_->selfTestFoldShape(*frame_->pageFolds()->boundary).line;
        frame_->addPageFoldPoint(*frame_->pageFolds()->boundary, line[line.size() / 2]);
    });
    dropped(
        "a bent page boundary",
        [this] {
            return boundaryShown() &&
                   frame_->pageFolds()->controls[*frame_->pageFolds()->boundary].size() == 1;
        },
        [this, drag] {
            const auto shape = frame_->canvas_->selfTestFoldShape(*frame_->pageFolds()->boundary);
            return drag(shape.handles.front().second, wxSize(-40, 20));
        });
    step("a correction canceled", shown, [this, drag] {
        boundary_line_ = boundaryImage().document->options.boundary;
        self_test_hold_corrections = true;
        const auto line = frame_->canvas_->selfTestFoldShape(*frame_->pageFolds()->boundary).line;
        dropped_at_ = drag(line.front(), wxSize(60, 0));
    });
    step(
        "the page boundary goes back", [this] { return frame_->page_edits_.empty(); },
        [this] {
            check("a correction to cancel is pending",
                  frame_->document_->state.corrections.size() == 1 &&
                      !frame_->canvas_->selfTestChangingBoundary().line.empty());
            frame_->cancelPageCorrections();
            self_test_hold_corrections = false;
            check("a canceled correction leaves the boundary where it was",
                  !changing() && frame_->canvas_->selfTestChangingBoundary().line.empty() &&
                      boundaryImage().document->options.boundary == boundary_line_);
        });
    step("one page to split", shown, [this] { chooseItem(frame_->pages_setting_, 1); });
    dropped(
        "a page split",
        [this] {
            return boundaryImage().document->pages.size() == 1 && idle() && !changing() &&
                   frame_->canvas_->showsControlPointPreview() && frame_->pageFolds();
        },
        [this, at] {
            const auto place = at(500, 340);
            showAtTwoFifths(place);
            auto *canvas = frame_->canvas_;
            const auto point = canvas->selfTestOnCanvas(place);
            auto menu = canvas->selfTestContextMenu(canvas->ClientToScreen(point));
            wxCommandEvent command(wxEVT_MENU, kSplitPages);
            menu->ProcessEvent(command);
            return canvas->selfTestViewportPoint(point);
        });
    step("a split page's end", shown, [this] {
        stopWatchingPlacements();
        frame_->canvas_->fitToWindow();
        apply_dewarping_preference = false;
    });
}

void buildBoundarySteps() {
    const auto step = [this](const std::string &name, std::function<bool()> ready,
                             std::function<void()> verify) {
        steps_.push_back({"page boundary: " + name, [] {}, std::move(ready), std::move(verify)});
    };
    const auto settled = [this] { return idle() && !changing(); };
    const auto shown = [this] { return boundaryShown(); };
    const auto undone = [this, step, settled](const std::string &name, std::function<bool()> before,
                                              std::function<bool()> after) {
        step(name + ", undone", settled, [this] { frame_->stepHistory(false); });
        step(name + ", redone", settled, [this, name, before] {
            check("Undo takes back: " + name, before());
            frame_->stepHistory(true);
        });
        step(name + ", again", settled,
             [this, name, after] { check("Redo makes again: " + name, after()); });
    };

    step(
        "an automatic pair", [this] { return idle(); },
        [this] {
            beginProject({musicFacingTitle("boundary.png")});
            choose(0);
            frame_->showControlPoints();
        });
    step("its line and menus", shown, [this] {
        check("the pair was divided automatically",
              boundaryImage().document->pages.size() == 2 && !manualPages());
        check("Split into Two Pages is in the Corrections menu", splitOffered());
        auto beside = menuAt(540, 340);
        check("Split into Two Pages is in the context menu", beside->FindItem(kSplitPages));
        checkAccessKeys(*beside, "the context menu that splits pages");
        auto line = menuAt(boundaryColumn(), 340);
        const auto *item = line->FindItem(kAddFoldPoint);
        check("the pair's line is its page boundary",
              item && wxStripMenuCodes(item->GetItemLabel()) == _("Add Point to Page Boundary"));
        check("an automatic pair has no boundary to delete",
              !line->FindItem(kRemoveFold) ||
                  wxStripMenuCodes(line->FindItem(kRemoveFold)->GetItemLabel()) ==
                      _("Delete Page Fold"));
        checkAccessKeys(*line, "a page boundary's context menu");
        const auto control =
            controlWhere([](const auto &candidate) { return candidate.music_corner < 0; });
        frame_->movePoint(control->id, control->position + cv::Point2d(0., .05));
    });
    step("dragged over blank paper", shown, [this] {
        check("a staff point is edited", editedPage());
        dragBoundary(boundaryColumn() - 25);
    });
    step(
        "moved at once",
        [this] {
            check("a move over blank paper corrects nothing again",
                  frame_->document_->state.corrections.empty());
            return boundaryShown();
        },
        [this] {
            check("dragging an automatic pair's boundary sets manual",
                  manualPages() && frame_->pages_setting_->GetSelection() == engine::kManualPages);
            check("a move over blank paper keeps the edited point", editedPage());
            check("the step is Move Page Boundary",
                  frame_->history_.undoAction() == _("Move Page Boundary"));
            check("a manual pair is not split again",
                  !splitOffered() && !menuAt(580, 120)->FindItem(kSplitPages));
            auto line = menuAt(boundaryColumn(), 340);
            const auto *item = line->FindItem(kRemoveFold);
            check("a manual boundary is deleted by its context menu",
                  item && wxStripMenuCodes(item->GetItemLabel()) == _("Delete Page Boundary"));
            boundary_line_ = boundaryImage().document->options.boundary;
            choose(1);
        });
    step("on the other page", shown, [this] {
        const auto line = engine::shownPageFolds(*boundaryImage().document, 0).folds.back().fold;
        check("the boundary moved on both pages",
              std::abs(boundaryColumn() + line.offset({0., 340.})) < 3.);
#ifdef __WXOSX__
        check("the page boundary pictured",
              dewarper::gui::selfTestSnapshot(frame_, false,
                                              (folder_ / "page-boundary.png").string()));
#endif
        choose(0);
    });
    undone(
        "a move over blank paper", [this] { return !manualPages() && editedPage(); },
        [this] {
            return manualPages() && editedPage() &&
                   boundaryImage().document->options.boundary == boundary_line_;
        });
    step("dragged across staves", shown, [this] {
        self_test_hold_corrections = true;
        dragBoundary(300);
    });
    step(
        "corrected again", [this] { return frame_->page_edits_.empty(); },
        [this] {
            check("a move across staves corrects the image again",
                  frame_->document_->state.corrections.size() == 1);
            self_test_hold_corrections = false;
        });
    step("its pages corrected", shown, [this] {
        check("both pages were corrected again at the new line",
              manualPages() && !editedPage() && std::abs(boundaryColumn() - 300) < 12);
    });
    undone(
        "a move across staves",
        [this] {
            return boundaryImage().document->options.boundary == boundary_line_ && editedPage();
        },
        [this] { return manualPages() && !editedPage(); });
    step("tilted", shown, [this] {
        const auto &image = frame_->document_->state.current();
        const auto at = [&](double x, double y) {
            return engine::sourceToPage(*image.document, image.page, {x, y});
        };
        frame_->tiltPageFold(*frame_->pageFolds()->boundary, at(300, 600), at(300, 100),
                             at(340, 100));
    });
    step("deleted", shown, [this] {
        check("the step is Tilt Page Boundary",
              manualPages() && frame_->history_.undoAction() == _("Tilt Page Boundary"));
        frame_->removePageFold(*frame_->pageFolds()->boundary);
        boundary_line_ = boundaryImage().document->options.boundary;
    });
    step("found automatically again", settled, [this] {
        check("deleting the boundary sets Automatic",
              !manualPages() && !boundaryImage().document->options.page_count &&
                  frame_->pages_setting_->GetSelection() == 0 &&
                  frame_->history_.undoAction() == _("Delete Page Boundary"));
        check("the automatic pair kept its edited point", editedPage());
    });
    undone(
        "a boundary deleted",
        [this] { return boundaryImage().document->options.boundary == boundary_line_; },
        [this] { return !manualPages(); });
    step("manual chosen", settled,
         [this] { chooseItem(frame_->pages_setting_, engine::kManualPages); });
    step("one page chosen", settled, [this] {
        check("after a deletion, manual starts afresh at the pair's own line",
              manualPages() && boundaryImage().document->options.boundary != boundary_line_ &&
                  std::abs(boundaryImage().document->options.boundary->points[0].x - .55) < .05);
        boundary_line_ = boundaryImage().document->options.boundary;
        chooseItem(frame_->pages_setting_, 1);
    });
    step("manual chosen again", settled,
         [this] { chooseItem(frame_->pages_setting_, engine::kManualPages); });
    step("one page chosen again", settled, [this] {
        check("the manual mode keeps its line while another is chosen",
              boundaryImage().document->options.boundary == boundary_line_);
        chooseItem(frame_->pages_setting_, 1);
    });
    step("split in the middle", settled, [this] {
        check("the image is one page", boundaryImage().document->pages.size() == 1);
        frame_->toggleControlEditing();
        wxCommandEvent command(wxEVT_MENU, kSplitPages);
        frame_->ProcessEvent(command);
        check("the Corrections menu's command shows the control points",
              frame_->editing_control_points_);
    });
    step("the middle", settled, [this] {
        check("Split into Two Pages divides the photograph in the middle",
              manualPages() &&
                  std::abs(boundaryImage().document->options.boundary->points[0].x - .5) < .08 &&
                  frame_->history_.undoAction() == _("Split into Two Pages"));
    });
    undone(
        "a split", [this] { return boundaryImage().document->pages.size() == 1; },
        [this] { return manualPages(); });

    step(
        "a waiting image", [this] { return idle(); },
        [this] {
            const auto waiting = musicFacingTitle("boundary-1.png")->source_path;
            beginProject({}, {waiting});
            choose(0);
            check("the waiting image is on display", frame_->selectedPendingImage() != nullptr);
            chooseItem(frame_->pages_setting_, engine::kManualPages);
        });
    step(
        "a waiting image divided",
        [this] {
            const auto &state = frame_->document_->state;
            return idle() && state.pending_images.empty() && state.images.size() == 1;
        },
        [this] {
            check("a waiting image set to manual is divided near its middle",
                  manualPages() &&
                      std::abs(boundaryImage().document->options.boundary->points[0].x - .5) < .1);
            const auto manual = boundaryImage().document;
            beginProject({manual, musicFacingTitle("boundary-2.png")},
                         {musicFacingTitle("boundary-3.png")->source_path});
            frame_->tasks_.setPaused(true);
            auto &line = *(boundary_line_ = manual->options.boundary);
            line.points = {{.47, 0.}, {.49, 1.}};
            engine::divideImage(frame_->document_->state.images[0], line);
            choose(0);
            const auto copied = frame_->settingsCopySource();
            copy_setting::Fields fields{};
            fields[copy_setting::PageMode] = true;
            frame_->chooseSettingsCopyTargets(copied.copy, copied.waiting, true, fields);
            const auto &state = frame_->document_->state;
            check("a waiting image takes the copied line",
                  state.pending_images.size() == 1 && state.pending_images[0].applied_settings &&
                      state.pending_images[0].applied_settings->boundary == line);
            frame_->tasks_.setPaused(false);
        });
    step(
        "copied", [this] { return idle() && frame_->document_->state.pending_images.empty(); },
        [this] {
            const auto &images = frame_->document_->state.images;
            check("Copy Settings copies the line with the page configuration",
                  images.size() == 3 &&
                      std::all_of(images.begin(), images.end(), [this](const auto &image) {
                          return image.document->pages.size() == 2 &&
                                 image.document->options.boundary == boundary_line_;
                      }));
            beginProject({});
        });
}
