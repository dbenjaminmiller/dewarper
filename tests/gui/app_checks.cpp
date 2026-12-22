class StartupLog final : public wxLog {
  public:
    inline static std::vector<wxString> messages;

  protected:
    void DoLogTextAtLevel(wxLogLevel level, const wxString &message) override {
        if (level <= wxLOG_Message)
            messages.push_back(message);
    }
};

class CorrectnessSelfTest final : public wxEvtHandler {
  public:
    CorrectnessSelfTest(EditorFrame *frame, fs::path folder)
        : frame_(frame), folder_(std::move(folder)), timer_(this) {
        frame_->cache_cleanup_timer_.Stop();
        Bind(wxEVT_TIMER, [this](wxTimerEvent &) { tick(); });
        buildSteps();
        const bool layout_checks = std::getenv("DEWARPER_SELF_TEST_U05") != nullptr;
        if (layout_checks || std::getenv("DEWARPER_SELF_TEST_U04")) {
            steps_.erase(
                std::remove_if(steps_.begin(), steps_.end(),
                               [layout_checks](const Step &step) {
                                   if (layout_checks)
                                       return step.name != "create isolated three-page project";
                                   return step.name != "create isolated three-page project" &&
                                          step.name != "canvas exposes crop handles accessibly" &&
                                          step.name != "crop accessibility semantics" &&
                                          step.name != "control accessibility semantics";
                               }),
                steps_.end());
        }
        if (layout_checks)
            buildLayoutSteps();
        else
            buildPlatformSteps();
        if (!layout_checks && !std::getenv("DEWARPER_SELF_TEST_U04")) {
            buildBoundarySteps();
            buildRecoverySteps();
            buildMemorySteps();
        }
        if (underWine())
            steps_.erase(std::remove_if(steps_.begin(), steps_.end(),
                                        [](const Step &step) {
                                            return step.name.rfind("many images:", 0) == 0;
                                        }),
                         steps_.end());
        if (const char *only = std::getenv("DEWARPER_SELF_TEST_STEPS"))
            steps_.erase(std::remove_if(steps_.begin(), steps_.end(),
                                        [only](const Step &step) {
                                            return step.name !=
                                                       "create isolated three-page project" &&
                                                   step.name.find(only) == std::string::npos;
                                        }),
                         steps_.end());
        timer_.Start(100);
    }

  private:
    struct Step {
        std::string name;
        std::function<void()> start;
        std::function<bool()> ready;
        std::function<void()> verify;
    };
    void check(const std::string &name, bool passed) {
        checks_.push_back({{"name", name}, {"passed", passed}});
        std::printf("SELF-TEST %s: %s\n", passed ? "PASS" : "FAIL", name.c_str());
        std::fflush(stdout);
        if (!passed)
            throw std::runtime_error(name);
    }
    void finish(const std::string &failure = {}) {
        timer_.Stop();
        std::ofstream(folder_ / "report.json") << nlohmann::json{
            {"checks", checks_},
            {"passed", failure.empty()},
            {"failure", failure},
            {"native_focus_tested", false}}.dump(2);
        std::printf("SELF-TEST %s%s%s\n", failure.empty() ? "PASSED" : "FAILED",
                    failure.empty() ? "" : ": ", failure.c_str());
        std::fflush(nullptr);
        std::_Exit(failure.empty() ? 0 : 1);
    }
    void tick() {
        if (ticking_)
            return;
        ticking_ = true;
        try {
            if (index_ == steps_.size()) {
                finish();
                return;
            }
            auto &step = steps_[index_];
            if (!started_) {
                std::printf("SELF-TEST STEP: %s\n", step.name.c_str());
                std::fflush(stdout);
                started_ = std::chrono::steady_clock::now();
                step.start();
            } else if (std::chrono::steady_clock::now() - *started_ > std::chrono::seconds(60)) {
                throw std::runtime_error("timed out: " + step.name);
            } else if (!step.ready || step.ready()) {
                step.verify();
                ++index_;
                started_.reset();
            }
        } catch (const std::exception &e) {
            finish(e.what());
        }
        ticking_ = false;
    }
    static wxString pageCoordinates() {
        return wxString(_("%s (page coordinates)")).AfterFirst('%').Mid(1);
    }
    bool idle() const {
        return !frame_->busy_ && !frame_->exportActive() && frame_->page_edits_.empty() &&
               frame_->document_->state.corrections.empty() &&
               application().jobs().waitUntilIdle(std::chrono::milliseconds(0));
    }
    bool changing() const { return frame_->pageChanging(); }
    std::size_t checkAccessKeys(const wxMenu &menu, const std::string &name) {
        std::map<wxUniChar, wxString> keys;
        wxString shared;
        std::size_t found = 0;
        for (const auto *item : menu.GetMenuItems()) {
            if (item->IsSeparator())
                continue;
            const auto label = item->GetItemLabel().BeforeFirst('\t');
            if (auto *submenu = item->GetSubMenu())
                found +=
                    checkAccessKeys(*submenu, name + " > " + wxStripMenuCodes(label).ToStdString());
            wxString shown;
            const int at = wxControl::FindAccelIndex(label, &shown);
            if (at == wxNOT_FOUND)
                continue;
            ++found;
            const auto [taken, added] = keys.emplace(wxString(shown[at]).Lower()[0], label);
            if (!added)
                shared += " " + taken->second + " and " + label + ";";
        }
        check(name + ": no two items share an access key" + shared.ToStdString(), shared.empty());
        return found;
    }
    bool reachable(wxWindow *window, const wxString &name) {
#ifdef __WXOSX__
        const auto buttons = dewarper::gui::selfTestAccessibleButtons(window);
        return std::find(buttons.begin(), buttons.end(), name.utf8_string()) != buttons.end();
#elif defined(__WXGTK__)
        std::function<bool(AtkObject *)> walk = [&](AtkObject *object) {
            if (const char *label = atk_object_get_name(object);
                label && wxString::FromUTF8(label) == name)
                return true;
            for (int index = 0; index < atk_object_get_n_accessible_children(object); ++index) {
                auto *child = atk_object_ref_accessible_child(object, index);
                const bool found = child && walk(child);
                if (child)
                    g_object_unref(child);
                if (found)
                    return true;
            }
            return false;
        };
        return walk(gtk_widget_get_accessible(GTK_WIDGET(window->GetHandle())));
#elif wxUSE_ACCESSIBILITY
        std::function<bool(wxAccessible *)> walk = [&](wxAccessible *object) {
            wxString label;
            if (object->GetName(wxACC_SELF, &label) == wxACC_OK && label == name)
                return true;
            int count = 0;
            object->GetChildCount(&count);
            for (int child = 1; child <= count; ++child) {
                wxAccessible *nested = nullptr;
                if (object->GetChild(child, &nested) == wxACC_OK && nested && nested != object &&
                    walk(nested))
                    return true;
            }
            return false;
        };
        return walk(window->GetAccessible());
#else
        (void)window;
        (void)name;
        return true;
#endif
    }
    void checkAccessKeys(wxMenuBar *bar, const std::string &name) {
        bar->UpdateMenus();
        wxMenu titles;
        std::size_t found = 0;
        for (std::size_t index = 0; index < bar->GetMenuCount(); ++index) {
            titles.Append(wxID_ANY, bar->GetMenuLabel(index));
            found += checkAccessKeys(*bar->GetMenu(index),
                                     name + " " + bar->GetMenuLabelText(index).ToStdString());
        }
        checkAccessKeys(titles, name + "'s menu titles");
        check(name + "'s menus have access keys", found > 3);
        std::map<wxString, wxString> shortcuts;
        wxString shared;
        const std::function<void(const wxMenu &)> collect = [&](const wxMenu &menu) {
            for (const auto *item : menu.GetMenuItems()) {
                if (auto *submenu = item->GetSubMenu())
                    collect(*submenu);
                std::vector<wxString> keys;
                if (const std::unique_ptr<wxAcceleratorEntry> accel{item->GetAccel()})
                    keys.push_back(accel->ToString());
#if wxCHECK_VERSION(3, 1, 6)
                for (const auto &extra : item->GetExtraAccels())
                    keys.push_back(extra.ToString());
#endif
                for (const auto &key : keys) {
                    const auto [taken, added] = shortcuts.emplace(key, item->GetItemLabelText());
                    if (!added && taken->second != item->GetItemLabelText())
                        shared += " " + key + ": " + taken->second + " and " +
                                  item->GetItemLabelText() + ";";
                }
            }
        };
        for (std::size_t index = 0; index < bar->GetMenuCount(); ++index)
            collect(*bar->GetMenu(index));
        check(name + ": no two commands share a shortcut" + shared.ToStdString(), shared.empty());
    }
    cv::Point2d pagePlace() const {
        const auto &image = frame_->document_->state.current();
        const auto canvas = engine::pageCanvas(*image.document, image.page);
        return canvas.origin + cv::Point2d(canvas.size.width * .41 / canvas.ppu,
                                           canvas.size.height * .37 / canvas.yppu);
    }
    double handleDistance(wxPoint at) const {
        const auto shown = frame_->canvas_->selfTestViewportPoint(at);
        double nearest = std::numeric_limits<double>::infinity();
        for (const auto &handle : handlesInView())
            nearest = std::min(nearest,
                               std::hypot(double(handle.x - shown.x), double(handle.y - shown.y)));
        return nearest;
    }
    std::vector<wxPoint> handlesInView() const {
        std::vector<wxPoint> handles;
        for (const auto &control : frame_->controls())
            handles.push_back(frame_->canvas_->selfTestInView(control.position));
        if (const auto *folds = frame_->pageFolds())
            for (const auto &fold : folds->controls)
                for (const auto &point : fold)
                    handles.push_back(frame_->canvas_->selfTestInView(point.second));
        return handles;
    }
    wxPoint freePlace() const {
        const auto &image = frame_->document_->state.current();
        const auto page = engine::pageCanvas(*image.document, image.page);
        auto *canvas = frame_->canvas_;
        const auto view = canvas->selfTestViewportSize();
        const auto handles = handlesInView();
        wxPoint best(-1, -1);
        double farthest = -1.;
        constexpr int steps = 48;
        for (int across = 1; across < steps; ++across)
            for (int down = 1; down < steps; ++down) {
                const auto place =
                    page.origin + cv::Point2d(page.size.width * across / double(steps) / page.ppu,
                                              page.size.height * down / double(steps) / page.yppu);
                const auto shown = canvas->selfTestInView(place);
                if (shown.x < 24 || shown.y < 24 || shown.x > view.x - 24 || shown.y > view.y - 24)
                    continue;
                double nearest = std::numeric_limits<double>::infinity();
                for (const auto &handle : handles)
                    nearest = std::min(nearest, std::hypot(double(handle.x - shown.x),
                                                           double(handle.y - shown.y)));
                if (nearest > farthest) {
                    farthest = nearest;
                    best = canvas->selfTestOnCanvas(place);
                }
            }
        return best;
    }
    static int heldTasks() { return dewarper::gui::BackgroundJobs::self_test_held_tasks; }
    static int mostImages() { return 16; }
#if DEWARPER_UPDATER
    static constexpr bool kUpdatesBuilt = true;
#else
    static constexpr bool kUpdatesBuilt = false;
#endif
    static void activateApplication() {
        wxActivateEvent event(wxEVT_ACTIVATE_APP, true);
        event.SetEventObject(&application());
        application().ProcessEvent(event);
    }
    bool sourceCheckEnded() const { return idle() && !frame_->source_check_channel_; }
#ifdef __WXMSW__
    static HWND shownTaskDialog() {
        HWND shown = nullptr;
        EnumThreadWindows(
            GetCurrentThreadId(),
            [](HWND window, LPARAM found) -> BOOL {
                wchar_t name[8] = {};
                if (!IsWindowVisible(window) || !GetClassNameW(window, name, 8) ||
                    std::wcscmp(name, L"#32770") != 0)
                    return TRUE;
                *reinterpret_cast<HWND *>(found) = window;
                return FALSE;
            },
            reinterpret_cast<LPARAM>(&shown));
        return shown;
    }
    struct DialogItem {
        wxString kind, text;
        int id;
    };
    static std::vector<DialogItem> dialogItems(HWND dialog) {
        std::vector<DialogItem> items;
        EnumChildWindows(
            dialog,
            [](HWND child, LPARAM found) -> BOOL {
                wchar_t kind[32] = {}, text[512] = {};
                GetClassNameW(child, kind, 32);
                GetWindowTextW(child, text, 512);
                reinterpret_cast<std::vector<DialogItem> *>(found)->push_back(
                    {kind, text, GetDlgCtrlID(child)});
                return TRUE;
            },
            reinterpret_cast<LPARAM>(&items));
        return items;
    }
    static bool pictureWindow(HWND window, const fs::path &png) {
        RECT bounds;
        GetWindowRect(window, &bounds);
        const int width = bounds.right - bounds.left, height = bounds.bottom - bounds.top;
        wxBitmap picture(width, height, 24);
        {
            wxMemoryDC memory(picture);
            const auto shown = GetWindowDC(window);
            const bool copied = BitBlt(static_cast<HDC>(memory.GetHDC()), 0, 0, width, height,
                                       shown, 0, 0, SRCCOPY);
            ReleaseDC(window, shown);
            if (!copied)
                return false;
        }
        return picture.SaveFile(displayPath(png), wxBITMAP_TYPE_PNG);
    }
#endif
    bool foldsAnswered(int answers) const {
        return idle() && self_test_folds_answered == folds_answered_ + answers;
    }
    void askForFoldsAgain(int failures) {
        dewarper::gui::self_test_fold_failures = failures;
        folds_answered_ = self_test_folds_answered;
        frame_->page_folds_.reset();
        frame_->page_folds_asked_.reset();
        frame_->refreshEditor();
    }
    EditorFrame *openedFrom(const wxString &path) {
        auto *manager = application().manager();
        std::set<const wxObject *> before;
        for (const auto *document : manager->GetDocuments())
            before.insert(document);
        wxArrayString paths;
        paths.Add(path);
        application().openFiles(paths);
        for (auto *document : manager->GetDocuments())
            if (!before.count(document))
                return static_cast<DewarperDocument *>(document)->editor();
        return nullptr;
    }
    static std::size_t reservations(const fs::path &folder) {
        std::size_t count = 0;
        for (const auto &entry : fs::directory_iterator(folder))
            count += entry.path().filename().u8string().rfind(".dewarper-reservations", 0) == 0;
        return count;
    }
    void choose(int row) {
        frame_->image_list_->selectOnly(row);
        frame_->selectImage();
    }
    static void chooseItem(wxChoice *control, int item) {
        control->SetSelection(item);
        wxCommandEvent event(wxEVT_CHOICE, control->GetId());
        event.SetEventObject(control);
        event.SetInt(item);
        control->ProcessWindowEvent(event);
    }
    static wxPoint handleOnCanvas(ImageCanvas *canvas, std::uint64_t id) {
        const auto items = canvas->selfTestAccessibility();
        const auto suffix = wxString::Format("/control/%llu", static_cast<unsigned long long>(id));
        for (std::size_t i = 0; items && i < items->count(); ++i)
            if (const auto item = items->get(i); item && item->identity.EndsWith(suffix))
                return item->bounds.GetPosition() +
                       wxSize(item->bounds.width / 2, item->bounds.height / 2);
        return wxPoint(-1, -1);
    }
    static void canvasMouse(ImageCanvas *canvas, wxEventType type, wxPoint position) {
        wxMouseEvent event(type);
        event.SetPosition(position);
        event.SetLeftDown(type != wxEVT_LEFT_UP);
        event.SetEventObject(canvas);
        canvas->GetEventHandler()->ProcessEvent(event);
    }
    static void canvasKey(ImageCanvas *canvas, int key) {
        wxKeyEvent event(wxEVT_KEY_DOWN);
        event.m_keyCode = key;
        event.SetEventObject(canvas);
        canvas->GetEventHandler()->ProcessEvent(event);
    }
    static wxPoint dragAndDrop(ImageCanvas *canvas, wxPoint from, wxPoint to) {
        canvasMouse(canvas, wxEVT_LEFT_DOWN, from);
        canvasMouse(canvas, wxEVT_MOTION, wxPoint((from.x + to.x) / 2, (from.y + to.y) / 2));
        canvasMouse(canvas, wxEVT_MOTION, to);
        const auto dropped = canvas->selfTestViewportPoint(to);
        canvasMouse(canvas, wxEVT_LEFT_UP, to);
        return dropped;
    }
    std::shared_ptr<engine::Document> markedPage(const std::string &name) {
        const auto path = folder_ / name;
        cv::Mat pixels(640, 480, CV_8UC3, cv::Scalar(45, 42, 40));
        pixels(cv::Rect(30, 30, 420, 580)).setTo(cv::Scalar(232, 238, 240));
        for (int y = 70; y < 580; y += 16)
            pixels(cv::Rect(60, y, 360, 5)).setTo(cv::Scalar(30, 30, 30));
        cv::imwrite(path.string(), pixels);
        engine::AnalysisOptions options;
        options.page_count = 1;
        options.orientation = 0;
        auto document = std::make_shared<engine::Document>(engine::openDocument(path, options));
        engine::clearControlPoints(*document, 0);
        if (!engine::perspectiveRectangleShown(*document, 0))
            engine::addPerspectiveRectangle(*document, 0);
        std::array<cv::Point2d, 4> corners;
        for (const auto &control : document->pages[0].controls)
            if (control.music_corner >= 0 && control.music_corner < 4)
                corners[control.music_corner] = control.position;
        const auto centre = (corners[0] + corners[2]) * .5;
        const auto across = corners[1] - corners[0], down = corners[3] - corners[0];
        engine::addGuide(*document, 0, centre - across * .3 + down * .2,
                         centre + across * .3 + down * .2, 1);
        engine::addControlPoint(*document, 0, centre - down * .2);
        engine::RenderOptions rendering;
        rendering.crop.clear();
        const auto full = engine::planCanvas(*document, 0, rendering);
        const double right = full.origin.x + (full.size.width - 1) / full.ppu;
        const double bottom = full.origin.y + (full.size.height - 1) / full.yppu;
        const auto margin = cv::Point2d(cv::norm(across), cv::norm(down)) * .08;
        engine::setCustomCrop(
            *document, 0,
            std::array<double, 4>{
                std::max(full.origin.x, std::min(corners[0].x, corners[3].x) - margin.x),
                std::max(full.origin.y, std::min(corners[0].y, corners[1].y) - margin.y),
                std::min(right, std::max(corners[1].x, corners[2].x) + margin.x),
                std::min(bottom, std::max(corners[2].y, corners[3].y) + margin.y)});
        return document;
    }
    bool redrawnAfterDrop() {
        const auto &state = frame_->document_->state;
        if (dropped_unchanged_ && dropped_shown_ && !dropped_first_ && frame_->page_edits_.empty())
            dropped_first_ = dropped_shown_();
        const bool ended = dropped_unchanged_
                               ? dropped_first_ && frame_->page_edits_.empty()
                               : !state.images.empty() && state.current().document != dropped_on_;
        if (!idle() || !frame_->canvas_->showsControlPointPreview() || !ended || changing()) {
            redrawn_since_.reset();
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!redrawn_since_)
            redrawn_since_ = now;
        return now - *redrawn_since_ > std::chrono::milliseconds(500);
    }
    std::optional<engine::ControlPoint>
    controlWhere(const std::function<bool(const engine::ControlPoint &)> &which) const {
        for (const auto &control : frame_->controls())
            if (which(control))
                return control;
        return std::nullopt;
    }
    std::vector<engine::ControlPoint> bendsOf(int side) const {
        static constexpr int ends[4][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}};
        const auto corner = [this, side](int end) {
            return controlWhere([which = ends[side][end]](const auto &control) {
                       return control.music_corner == which;
                   })
                ->position;
        };
        const auto first = corner(0), second = corner(1);
        const double at_corner = .005 * cv::norm(second - first);
        std::vector<engine::ControlPoint> line;
        for (const auto &control : frame_->controls())
            if (control.rectangle_side == side && cv::norm(control.position - first) > at_corner &&
                cv::norm(control.position - second) > at_corner)
                line.push_back(control);
        std::sort(line.begin(), line.end(), [&](const auto &a, const auto &b) {
            return (a.position - b.position).dot(second - first) < 0.;
        });
        return line;
    }
    void checkNothingLeft(const std::string &what, wxPoint press) {
        auto *canvas = frame_->canvas_;
        const auto place = canvas->selfTestPageAt(press);
        canvasMouse(canvas, wxEVT_LEFT_DOWN, press);
        canvasMouse(canvas, wxEVT_MOTION, press + wxSize(50, 70));
        const auto look = canvas->selfTestHandleLook(place);
        canvasKey(canvas, WXK_ESCAPE);
        check(what + " dragged leaves nothing where it was", look.first == look.second);
    }
    void checkBends(const std::string &name) {
        std::size_t points = 0;
        for (int side = 0; side < 4; ++side)
            points += bendsOf(side).size();
        bool kept = points == side_drops_.size();
        for (const auto &drop : side_drops_) {
            const auto line = bendsOf(drop.side);
            kept = kept && std::any_of(line.begin(), line.end(), [&](const auto &control) {
                       const auto at = handleInView(control.id) - drop.at;
                       return std::abs(at.x) <= 3 && std::abs(at.y) <= 3;
                   });
        }
        std::printf("SELF-TEST NOTE: %s: %zu points for %zu drops\n", name.c_str(), points,
                    side_drops_.size());
        check(name, kept);
    }
    void bendSide(int side, bool second) {
        static constexpr int ends[4][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}};
        static const wxSize inwards[4] = {{0, 24}, {-24, 0}, {0, -24}, {24, 0}};
        auto *canvas = frame_->canvas_;
        const auto corner = [&](int end) {
            return controlWhere([which = ends[side][end]](const auto &control) {
                       return control.music_corner == which;
                   })
                ->position;
        };
        const auto start = second ? bendsOf(side).back().position : corner(0);
        const auto press =
            canvas->selfTestOnCanvas(start + (corner(1) - start) * (second ? .55 : .3));
        canvasMouse(canvas, wxEVT_LEFT_DOWN, press);
        check("rectangle sides: a press on side " + std::to_string(side) + " grabs it",
              canvas->selfTestDrag() == "side");
        canvasKey(canvas, WXK_ESCAPE);
        holdDrop(press, inwards[side]);
        side_drops_.push_back({side, held_drop_});
        check("rectangle sides: side " + std::to_string(side) + " takes the drop", changing());
    }
    void buildRectangleSideSteps() {
        steps_.push_back({"rectangle sides: the page", [] {}, [this] { return idle(); },
                          [this] {
                              side_drops_.clear();
                              beginProject({markedPage("rectangle-sides.png")});
                              choose(0);
                              frame_->showControlPoints();
                          }});
        steps_.push_back({"rectangle sides: fitted", [] {},
                          [this] {
                              return frame_->canvas_->showsControlPointPreview() && idle() &&
                                     !changing();
                          },
                          [this] {
                              frame_->canvas_->fitToWindow();
                              bendSide(0, false);
                          }});
        for (int drop = 1; drop < 8; ++drop)
            steps_.push_back({"rectangle sides: drop " + std::to_string(drop + 1), [] {},
                              [this] { return heldReady(); },
                              [this, drop] {
                                  checkBends("rectangle sides: " + std::to_string(drop) +
                                             " drops stay where they were made");
                                  bendSide(drop % 4, drop >= 4);
                              }});
        steps_.push_back({"rectangle sides: every side bent twice", [] {},
                          [this] { return heldReady(); },
                          [this] {
                              checkBends("rectangle sides: two drops on each side stay");
                              frame_->applyChanges();
                          }});
        steps_.push_back(
            {"rectangle sides: applied", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing() &&
                        frame_->canvas_->shownDocument() ==
                            frame_->document_->state.current().document;
             },
             [this] {
                 bool straight = true;
                 for (int side = 0; side < 4; ++side) {
                     const auto line = bendsOf(side);
                     const auto corner = controlWhere([side](const auto &control) {
                                             return control.music_corner == side;
                                         })->position;
                     straight = straight && line.size() == 2;
                     for (const auto &control : line) {
                         const auto off = frame_->canvas_->selfTestInView(control.position) -
                                          frame_->canvas_->selfTestInView(corner);
                         straight = straight && std::abs(side % 2 ? off.x : off.y) <= 1;
                     }
                 }
                 check("rectangle sides: applied, every side is straight with its two points",
                       straight);
             }});
    }
    std::optional<engine::ControlPoint> sidePointAdded() const {
        const auto left =
            controlWhere([](const auto &control) { return control.music_corner == 0; });
        const auto right =
            controlWhere([](const auto &control) { return control.music_corner == 1; });
        if (!left || !right)
            return std::nullopt;
        const double at_corner = 1e-6 * cv::norm(right->position - left->position);
        return controlWhere([&](const auto &control) {
            return control.rectangle_side == 0 &&
                   cv::norm(control.position - left->position) > at_corner &&
                   cv::norm(control.position - right->position) > at_corner;
        });
    }
    wxPoint handleInView(std::uint64_t id) const {
        const auto control = controlWhere([id](const auto &control) { return control.id == id; });
        return control ? frame_->canvas_->selfTestInView(control->position) : wxPoint(-1, -1);
    }
    void showAtTwoFifths(cv::Point2d page) {
        auto *canvas = frame_->canvas_;
        const auto view = canvas->selfTestViewportSize();
        canvas->selfTestScrollToAnchor(page, wxPoint(view.x * 2 / 5, view.y * 2 / 5));
    }
    void showInMiddle(cv::Point2d page) {
        auto *canvas = frame_->canvas_;
        const auto view = canvas->selfTestViewportSize();
        canvas->selfTestScrollToAnchor(page, wxPoint(view.x / 2, view.y / 2));
    }
    void dropping(std::function<wxPoint()> shown, bool unchanged = false) {
        dropped_on_ = frame_->document_->state.current().document;
        dropped_shown_ = std::move(shown);
        dropped_unchanged_ = unchanged;
        dropped_first_.reset();
        redrawn_since_.reset();
    }
    void watchFirstPlacements() {
        frame_->canvas_->onImageChanged([this] {
            frame_->updateZoomControls();
            const auto &state = frame_->document_->state;
            if (dropped_shown_ && !dropped_first_ && !state.images.empty() &&
                (dropped_unchanged_ ? frame_->page_edits_.empty()
                                    : state.current().document != dropped_on_))
                dropped_first_ = dropped_shown_();
        });
    }
    void stopWatchingPlacements() {
        dropped_shown_ = {};
        frame_->canvas_->onImageChanged([frame = frame_] { frame->updateZoomControls(); });
    }
    void drop(wxPoint from, wxPoint to, std::function<wxPoint()> shown) {
        dropping(std::move(shown));
        dropped_at_ = dragAndDrop(frame_->canvas_, from, to);
    }
    void checkShown(const std::string &name, wxPoint shown, wxPoint expected) {
        std::printf("SELF-TEST NOTE: %s: expected at %d,%d, shown at %d,%d\n", name.c_str(),
                    expected.x, expected.y, shown.x, shown.y);
        check(name, std::abs(shown.x - expected.x) <= 2 && std::abs(shown.y - expected.y) <= 2);
    }
    void stepThrough(bool redo, std::function<wxPoint()> shown, wxPoint expected,
                     std::uint64_t distant) {
        dropping(std::move(shown));
        dropped_at_ = expected;
        distant_ = std::make_pair(distant, handleInView(distant));
        frame_->stepHistory(redo);
    }
    bool steppedThrough() { return redrawnAfterDrop(); }
    std::set<std::uint64_t> msChosen() const {
        std::set<std::uint64_t> ids;
        for (const auto &control : frame_->canvas_->chosenPoints())
            ids.insert(control.id);
        return ids;
    }
    cv::Point2d msPosition(std::uint64_t id) const {
        const auto control = controlWhere([id](const auto &point) { return point.id == id; });
        return control ? control->position : cv::Point2d(-1e300, -1e300);
    }
    wxRect msAround(std::initializer_list<std::uint64_t> ids) const {
        wxRect area;
        for (const auto id : ids) {
            const wxRect point(frame_->canvas_->selfTestOnCanvas(msPosition(id)), wxSize(1, 1));
            area = area.IsEmpty() ? point : area.Union(point);
        }
        return area.Inflate(6);
    }
    void doubleClickAt(wxPoint at) {
        auto *canvas = frame_->canvas_;
        kept_ids_.clear();
        for (const auto &control : frame_->controls())
            kept_ids_.insert(control.id);
        dropping([this] {
            const auto added = addedPoint();
            return added ? handleInView(*added) : wxPoint(-1, -1);
        });
        dropped_at_ = canvas->selfTestViewportPoint(at);
        canvasMouse(canvas, wxEVT_LEFT_DCLICK, at);
        check("a double-click adds a point", changing());
    }
    std::optional<std::uint64_t> addedPoint() const {
        for (const auto &control : frame_->controls())
            if (!kept_ids_.count(control.id))
                return control.id;
        return std::nullopt;
    }
    void checkDropped(const std::string &name) {
        const auto shown = dropped_shown_();
        const auto first = dropped_first_.value_or(wxPoint(-1, -1));
        std::printf("SELF-TEST NOTE: %s: dropped at %d,%d, shown at %d,%d, first at %d,%d\n",
                    name.c_str(), dropped_at_.x, dropped_at_.y, shown.x, shown.y, first.x, first.y);
        if (distant_) {
            const auto now = handleInView(distant_->first);
            std::printf("SELF-TEST NOTE: %s: a handle it leaves moved %d,%d\n", name.c_str(),
                        now.x - distant_->second.x, now.y - distant_->second.y);
            distant_.reset();
        }
        const auto kept = [this](wxPoint at) {
            return std::abs(at.x - dropped_at_.x) <= 2 && std::abs(at.y - dropped_at_.y) <= 2;
        };
        check(name, kept(shown));
        check(name + ", on the corrected page shown first", dropped_first_ && kept(first));
    }
    static wxPoint between(wxPoint a, wxPoint b) {
        return wxPoint((a.x + b.x) / 2, (a.y + b.y) / 2);
    }
    bool applyEnabled() const {
        wxUpdateUIEvent update(kMenuApplyChanges);
        frame_->ProcessWindowEvent(update);
        return update.GetEnabled();
    }
    bool heldReady() const {
        return frame_->canvas_->showsControlPointPreview() && idle() && !changing() &&
               frame_->page_edits_.empty() &&
               frame_->document_->state.current().document != held_picture_;
    }
    void holdDrop(wxPoint from, wxSize by) {
        auto *canvas = frame_->canvas_;
        held_picture_ = canvas->shownDocument();
        held_pixels_ = canvas->selfTestImage();
        held_drop_ = canvas->selfTestViewportPoint(from + by);
        dragAndDrop(canvas, from, from + by);
    }
    static wxRect onCanvas(ImageCanvas *canvas, wxWindow *window) {
        wxRect rect = window->GetRect();
        for (auto *parent = window->GetParent(); parent && parent != canvas;
             parent = parent->GetParent())
            rect.Offset(parent->GetPosition());
        return rect;
    }
    static bool applyShown(ImageCanvas *canvas) {
        for (wxWindow *window = canvas->selfTestApplyButton(); window != canvas;
             window = window->GetParent())
            if (!window->IsShown())
                return false;
        return true;
    }
    void checkHeld(const std::string &edit) {
        auto *canvas = frame_->canvas_;
        check("held changes: " + edit + ", the picture stays as it was, Apply Changes shown",
              canvas->shownDocument() == held_picture_ &&
                  sameImage(held_pixels_, canvas->selfTestImage()) && applyShown(canvas) &&
                  applyEnabled());
    }
    void checkNear(const std::string &name, wxPoint shown, wxPoint expected) {
        std::printf("SELF-TEST NOTE: %s: expected at %d,%d, shown at %d,%d\n", name.c_str(),
                    expected.x, expected.y, shown.x, shown.y);
        check(name, std::abs(shown.x - expected.x) <= 3 && std::abs(shown.y - expected.y) <= 3);
    }
    static double distanceToSegment(wxPoint point, wxPoint a, wxPoint b) {
        const cv::Point2d p(point.x, point.y), start(a.x, a.y), along(b.x - a.x, b.y - a.y);
        const double length = along.dot(along);
        const double t = length > 0. ? std::clamp((p - start).dot(along) / length, 0., 1.) : 0.;
        return cv::norm(p - (start + along * t));
    }
    static std::vector<std::pair<wxString, bool>> preferenceFlagsOf(wxWindow *window) {
        std::vector<std::pair<wxString, bool>> flags;
        std::function<void(wxWindow *)> collect = [&](wxWindow *parent) {
            for (auto *child : parent->GetChildren()) {
                if (auto *flag = dynamic_cast<wxCheckBox *>(child))
                    flags.emplace_back(wxStripMenuCodes(flag->GetLabel()), flag->GetValue());
                collect(child);
            }
        };
        collect(window);
        const bool preferences = std::any_of(flags.begin(), flags.end(), [](const auto &flag) {
            return flag.first == wxStripMenuCodes(_("Ignore TIFF &thumbnails"));
        });
        return preferences ? flags : std::vector<std::pair<wxString, bool>>{};
    }
    std::vector<std::pair<wxString, bool>> preferenceFlags() const {
#ifdef __WXOSX__
        for (auto *window : wxTopLevelWindows)
            if (window != frame_ && window->IsShown())
                if (auto flags = preferenceFlagsOf(window); !flags.empty())
                    return flags;
        return {};
#else
        const auto dialog = createPreferencesDialog(frame_);
        return preferenceFlagsOf(dialog.get());
#endif
    }
    void unlockStaffPoints() {
        if (frame_->canvas_->staffPointsLocked())
            frame_->toggleStaffPointsLock();
    }
    static bool staffPoint(const engine::ControlPoint &control) {
        return control.music_corner < 0 && control.guide_id < 0;
    }
    static void sendTextEvent(wxWindow *field, wxEventType type) {
        wxCommandEvent event(type, field->GetId());
        event.SetEventObject(field);
        field->ProcessWindowEvent(event);
    }
    void postQualityResult() {
        auto event = std::make_unique<wxThreadEvent>(wxEVT_THREAD, kTaskPreview);
        event->SetPayload(quality_result_);
        quality_posted_ = std::chrono::steady_clock::now();
        quality_channel_->post(std::move(event));
    }
    bool qualityEventSettled() const {
        return std::chrono::steady_clock::now() - quality_posted_ > std::chrono::milliseconds(200);
    }
    static constexpr int kPerspectiveOnly = 1, kNoCorrection = 2;
    static bool uncorrectedPage(const engine::PageResult &page) {
        const auto &diagnostics = page.model.diagnostics;
        const auto reason = diagnostics.find("reason");
        return reason != diagnostics.end() && *reason == "no_auto_correction";
    }
    static bool sameImage(const wxImage &first, const wxImage &second) {
        return first.GetSize() == second.GetSize() &&
               std::memcmp(first.GetData(), second.GetData(),
                           static_cast<std::size_t>(first.GetWidth()) * first.GetHeight() * 3) == 0;
    }
    static constexpr double kHairlinePaper = 240, kHairlineInk = 30;
    static inline const cv::Size kHairlinePhotograph{4800, 6800};
    static constexpr const char *kCropCutsWarning =
        "A background-free page crop would cut into detected content. Review the crop.";
    std::shared_ptr<engine::Document> photograph(const std::string &name, int pages = 1) {
        const auto path = folder_ / name;
        if (pages == 2) {
            cv::Mat pixels(400, 640, CV_8UC3, cv::Scalar(45, 42, 40));
            for (const int left : {30, 325}) {
                pixels(cv::Rect(left, 30, 286, 341)).setTo(cv::Scalar(232, 238, 240));
                for (int y = 60; y < 350; y += 14)
                    pixels(cv::Rect(left + 20, y, 246, 5)).setTo(cv::Scalar(30, 30, 30));
            }
            cv::imwrite(path.string(), pixels);
        } else
            cv::imwrite(path.string(), cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
        engine::AnalysisOptions options;
        options.page_count = pages;
        options.orientation = 0;
        return std::make_shared<engine::Document>(engine::openDocument(path, options));
    }
    std::shared_ptr<engine::Document> hairlinePage() {
        const auto path = folder_ / "hairlines.png";
        cv::Mat pixels(kHairlinePhotograph, CV_8UC3, cv::Scalar::all(kHairlinePaper));
        for (int staff = 0; staff < 48; ++staff)
            for (int line = 0; line < 5; ++line) {
                const int y = 300 + staff * 130 + line * 13;
                cv::line(pixels, {300 * 16, y * 16}, {4500 * 16, (y + 40) * 16},
                         cv::Scalar::all(kHairlineInk), 1, cv::LINE_AA, 4);
            }
        cv::imwrite(path.string(), pixels);
        engine::AnalysisOptions options;
        options.correction = engine::Correction::None;
        options.orientation = 0;
        return std::make_shared<engine::Document>(engine::openDocument(path, options));
    }
    cv::Mat hairlinesShown() const {
        const auto shown = frame_->canvas_->selfTestImage();
        if (!shown.IsOk() || shown.GetHeight() < 2000)
            return {};
        cv::Mat bgr;
        cv::cvtColor(cv::Mat(shown.GetHeight(), shown.GetWidth(), CV_8UC3, shown.GetData()), bgr,
                     cv::COLOR_RGB2BGR);
        return bgr;
    }
    static double hairlineContrast(const cv::Mat &bgr) {
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        const double across = double(kHairlinePhotograph.width) / gray.cols,
                     down = double(kHairlinePhotograph.height) / gray.rows;
        double least = 1;
        for (int staff = 0; staff < 48; ++staff)
            for (int line = 0; line < 5; ++line)
                for (int x = int(320 / across); x < int(4480 / across); ++x) {
                    const double along = (x + .5) * across - .5;
                    const double y = 300 + staff * 130 + line * 13 + 40 * (along - 300) / 4200;
                    const double row = (y + .5) / down - .5;
                    double darkest = 0;
                    cv::minMaxLoc(gray(cv::Range(int(std::floor(row)) - 1, int(std::ceil(row)) + 2),
                                       cv::Range(x, x + 1)),
                                  &darkest);
                    least = std::min(least,
                                     (kHairlinePaper - darkest) / (kHairlinePaper - kHairlineInk));
                }
        std::printf("reduced preview: the hairlines keep %.2f of their contrast everywhere\n",
                    least);
        return least;
    }
    std::shared_ptr<engine::Document> musicFacingTitle(const std::string &name) {
        const auto path = folder_ / name;
        cv::Mat pixels(680, 1000, CV_8UC3, cv::Scalar::all(70));
        const std::vector<cv::Point> leaves = {{80, 130},  {470, 80},  {500, 105},
                                               {530, 92},  {930, 105}, {950, 610},
                                               {510, 600}, {480, 615}, {70, 610}};
        cv::fillPoly(pixels, std::vector<std::vector<cv::Point>>{leaves}, cv::Scalar::all(230));
        for (int staff = 0; staff < 9; ++staff)
            for (int line = 0; line < 5; ++line)
                cv::line(pixels, {120, 175 + staff * 42 + line * 6},
                         {445, 175 + staff * 42 + line * 6}, cv::Scalar::all(25), 1);
        cv::rectangle(pixels, {570, 140}, {910, 565}, cv::Scalar::all(25), 2);
        for (int row = 0; row < 7; ++row)
            cv::putText(pixels, "TITLE PAGE", {610, 205 + row * 45}, cv::FONT_HERSHEY_SIMPLEX, .6,
                        cv::Scalar::all(25), 1, cv::LINE_AA);
        cv::imwrite(path.string(), pixels);
        engine::AnalysisOptions options;
        options.music = true;
        options.crinkled = false;
        options.orientation = 0;
        return std::make_shared<engine::Document>(engine::openDocument(path, options));
    }
    std::shared_ptr<engine::Document> printedPage(int index) {
        const auto path = folder_ / ("printed-" + std::to_string(index + 1) + ".png");
        cv::Mat pixels(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
        cv::rectangle(pixels, {70 + 6 * index, 50 + 4 * index}, {630, 850 - 8 * index},
                      cv::Scalar(210, 225, 235), cv::FILLED);
        for (int row = 0; row < 14 - index; ++row)
            cv::putText(pixels,
                        "KEPT PLAN " + std::to_string(index + 1) + "." + std::to_string(row),
                        {110, 120 + row * 50}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(30), 2,
                        cv::LINE_AA);
        cv::imwrite(path.string(), pixels);
        engine::AnalysisOptions options;
        options.page_count = 1;
        options.music = false;
        options.crinkled = false;
        options.orientation = 0;
        return std::make_shared<engine::Document>(engine::openDocument(path, options));
    }
    static std::optional<engine::detail::PlannedCanvas> keptPlan(const engine::ProjectImage &image,
                                                                 std::size_t page) {
        const auto &document = *image.document;
        const auto prepared = engine::detail::preparedPage(*document.render_cache, document, page);
        const auto key = engine::detail::planKey(
            document, page, engine::detail::planInputs(image.renderOptions(page)));
        std::lock_guard<std::mutex> lock(prepared->mutex);
        for (const auto &plan : prepared->plans)
            if (plan.key == key)
                return plan;
        return std::nullopt;
    }
    static bool measured(const engine::ProjectImage &image, std::size_t page) {
        const auto &document = *image.document;
        const auto prepared = engine::detail::preparedPage(*document.render_cache, document, page);
        std::lock_guard<std::mutex> lock(prepared->mutex);
        return prepared->paper || prepared->layers || prepared->page_evidence;
    }
    static std::string fileBytes(const fs::path &path) {
        std::ifstream input(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    }
    static cv::Mat musicPage(int index) {
        constexpr int width = 1000, height = 1400, margin = 80, spacing = 14;
        cv::Mat pixels(height, width, CV_8UC3, cv::Scalar(242, 240, 236));
        cv::RNG random(1000 + index);
        const double bend = 6 + index % 5;
        const auto lift = [&](int x) {
            return static_cast<int>(bend * std::sin((x - margin) * CV_PI / (width - 2 * margin)));
        };
        for (int staff = 0; staff < 6; ++staff) {
            const int top = 150 + staff * 190;
            for (int line = 0; line < 5; ++line)
                for (int x = margin; x < width - margin; ++x)
                    pixels(cv::Rect(x, top + line * spacing + lift(x), 1, 2))
                        .setTo(cv::Scalar::all(25));
            for (int note = 0; note < 14; ++note) {
                const int x =
                    margin + 40 + note * ((width - 2 * margin - 80) / 14) + random.uniform(0, 20);
                const int y = top + random.uniform(0, 4) * spacing + lift(x);
                cv::ellipse(pixels, {x, y}, {7, 5}, -20, 0, 360, cv::Scalar::all(20), cv::FILLED);
                cv::line(pixels, {x + 6, y}, {x + 6, y - 38}, cv::Scalar::all(20), 2);
            }
            cv::line(pixels, {margin, top + lift(margin)}, {margin, top + 4 * spacing},
                     cv::Scalar::all(25), 2);
        }
        cv::putText(pixels, std::to_string(index + 1), {880, 90}, cv::FONT_HERSHEY_SIMPLEX, 1.2,
                    cv::Scalar::all(30), 2);
        return pixels;
    }
    wxArrayString manyPages(int first, int last) {
        const auto folder = folder_ / "many";
        fs::create_directories(folder);
        wxArrayString paths;
        for (int index = first; index < last; ++index) {
            char name[32];
            std::snprintf(name, sizeof name, "page-%03d.png", index + 1);
            if (!fs::exists(folder / name))
                cv::imwrite((folder / name).string(), musicPage(index));
            paths.Add(displayPath(folder / name));
        }
        return paths;
    }
    bool pagesOnce() const {
        const auto &state = frame_->document_->state;
        std::set<PreviewKey> keys;
        std::size_t pages = 0;
        for (const auto &image : state.images)
            for (std::size_t page = 0; page < image.document->pages.size(); ++page, ++pages)
                keys.insert({image.document->source_path, image.document->source_frame, page});
        for (const auto &image : state.pending_images) {
            ++pages;
            keys.insert({image.source, image.frame, 0});
        }
        std::size_t uninspected = 0, queued = 0;
        for (const auto &image : state.pending_images) {
            uninspected += !image.inspected;
            queued += frame_->tasks_.findWork(image.inspected ? dewarper::gui::TaskKind::Correction
                                                              : dewarper::gui::TaskKind::Inspect,
                                              image.source, image.frame) != nullptr;
        }
        std::cerr << "SELF-TEST NOTE: " << state.images.size() << " corrected, "
                  << state.pending_images.size() << " waiting (" << uninspected << " to inspect, "
                  << queued << " with work queued), " << pages << " pages, " << keys.size()
                  << " keys, " << frame_->sidebar_pages_.size() << " rows, "
                  << frame_->sidebar_order_.size() << " row keys\n";
        return keys.size() == pages && frame_->sidebar_pages_.size() == pages &&
               frame_->sidebar_order_.size() == pages;
    }
    wxDataViewCtrl *queueList() const {
        const std::function<wxDataViewCtrl *(wxWindow *)> find =
            [&find](wxWindow *window) -> wxDataViewCtrl * {
            if (auto *list = dynamic_cast<wxDataViewCtrl *>(window))
                return list;
            for (auto *child : window->GetChildren())
                if (auto *list = find(child))
                    return list;
            return nullptr;
        };
        return frame_->task_window_ ? find(frame_->task_window_.get()) : nullptr;
    }
    void progressNote() {
        const auto now = std::chrono::steady_clock::now();
        if (now - progress_noted_ < std::chrono::seconds(10))
            return;
        progress_noted_ = now;
        const auto &state = frame_->document_->state;
        std::size_t uninspected = 0, queued = 0, running = 0;
        for (const auto &image : state.pending_images)
            uninspected += !image.inspected;
        for (const auto &task : frame_->tasks_.tasks()) {
            queued += task.state == dewarper::gui::TaskState::Queued;
            running += task.state == dewarper::gui::TaskState::Running;
        }
        std::cerr << "SELF-TEST NOTE: progress: " << state.images.size() << " corrected, "
                  << state.pending_images.size() << " waiting (" << uninspected
                  << " to inspect), tasks " << queued << " queued, " << running << " running, busy "
                  << frame_->busy_ << '\n';
    }
    static bool underWine() {
        if (!(wxPlatformInfo::Get().GetOperatingSystemId() & wxOS_WINDOWS))
            return false;
        wxDynamicLibrary ntdll("ntdll.dll", wxDL_VERBATIM | wxDL_QUIET);
        return ntdll.IsLoaded() && ntdll.HasSymbol("wine_get_version");
    }
    static std::size_t manyCount() {
        return wxPlatformInfo::Get().GetOperatingSystemId() & wxOS_WINDOWS ? 20 : 60;
    }
    std::size_t manyProgress() const {
        const auto &state = frame_->document_->state;
        std::size_t inspected = 0;
        for (const auto &image : state.pending_images)
            inspected += image.inspected;
        return 2 * state.images.size() + inspected + frame_->source_preview_seen_.size();
    }
    void whileProgressing(const std::string &name, int rounds, std::function<bool()> done) {
        for (int round = 0; round < rounds; ++round)
            steps_.push_back({name, [this] { many_progress_ = manyProgress(); },
                              [this, done] {
                                  progressNote();
                                  return !frame_->sidebar_timer_.IsRunning() &&
                                         (done() || manyProgress() >= many_progress_ + 3);
                              },
                              [this] { check("the images each once", pagesOnce()); }});
    }
    int rowOf(const SourceKey &image) const {
        const auto found = frame_->sidebar_order_.find({image.first, image.second, 0});
        return found == frame_->sidebar_order_.end() ? -1 : static_cast<int>(found->second);
    }
    std::vector<fs::path> exportsOf(const fs::path &folder, const SourceKey &image) const {
        std::vector<fs::path> found;
        const auto stem = image.first.stem().u8string() + ".";
        for (const auto &entry : fs::directory_iterator(folder))
            if (entry.path().filename().u8string().rfind(stem, 0) == 0)
                found.push_back(entry.path());
        return found;
    }
    void beginProject(const std::vector<std::shared_ptr<engine::Document>> &documents,
                      const std::vector<fs::path> &waiting = {}) {
        if (frame_->editing_control_points_)
            frame_->toggleControlEditing();
        frame_->finishCropEditing(false);
        frame_->tasks_.clear();
        frame_->tasks_.setPaused(false);
        frame_->missing_sources_.clear();
        frame_->unchecked_sources_.clear();
        auto &state = frame_->document_->state;
        state.images.clear();
        state.pending_images.clear();
        state.corrections.clear();
        frame_->following_picture_.reset();
        engine::RenderOptions rendering;
        rendering.crop.clear();
        for (const auto &document : documents)
            state.images.emplace_back(document, rendering);
        for (const auto &file : waiting)
            state.pending_images.push_back({file, 0, 1, false});
        state.active_image = 0;
        frame_->displayed_page_.reset();
        frame_->refreshSidebar();
    }
    struct KeptPage {
        std::shared_ptr<engine::Document> document;
        std::size_t page = 0;
        nlohmann::json diagnostics;
        engine::AnalysisOptions analysis;
        engine::RenderOptions rendering;
        wxBitmap thumbnail;
        const void *picture = nullptr;
        int drawn = 0;
    };
    KeptPage keptPage(std::size_t page) const {
        const auto &image = frame_->document_->state.current();
        const PreviewKey key{image.document->source_path, image.document->source_frame, page};
        KeptPage kept{image.document,
                      page,
                      image.document->pages[page].model.diagnostics,
                      image.analysisOptions(page),
                      image.renderOptions(page),
                      {},
                      nullptr,
                      self_test_pictures_stored[key]};
        if (const auto thumbnail = frame_->cached_thumbnails_.find(key);
            thumbnail != frame_->cached_thumbnails_.end())
            kept.thumbnail = thumbnail->second;
        if (const auto picture = frame_->cached_previews_.find(key);
            picture != frame_->cached_previews_.end())
            kept.picture = picture->second.bgr.data;
        return kept;
    }
    void checkUnchanged(const KeptPage &kept, const std::string &change) {
        const auto &image = frame_->document_->state.current();
        const auto now = keptPage(kept.page);
        const auto &analysis = image.analysisOptions(kept.page);
        const PreviewKey key{image.document->source_path, image.document->source_frame, kept.page};
        const auto prepared = frame_->prepared_page_previews_.find(key);
        check(change + " leaves the other page's settings as they were",
              analysis.music == kept.analysis.music &&
                  analysis.correction == kept.analysis.correction &&
                  analysis.crinkled == kept.analysis.crinkled &&
                  analysis.analysis_size == kept.analysis.analysis_size &&
                  dewarper::gui::sameRendering(image.renderOptions(kept.page), kept.rendering));
        check(change + " leaves the other page as it was",
              image.document->pages[kept.page].model.diagnostics == kept.diagnostics &&
                  engine::sameRenderedPage(*kept.document, *image.document, kept.page));
        check(change + " draws nothing of the other page again",
              now.drawn == kept.drawn && kept.thumbnail.IsOk() &&
                  now.thumbnail.IsSameAs(kept.thumbnail) && now.picture == kept.picture &&
                  prepared != frame_->prepared_page_previews_.end() &&
                  prepared->second.document.lock() == image.document);
    }
    bool spreadSettled() const {
        if (!idle() || changing() || frame_->document_->state.images.empty())
            return false;
        const auto &image = frame_->document_->state.current();
        for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
            const PreviewKey key{image.document->source_path, image.document->source_frame, page};
            const auto thumbnail = frame_->cached_thumbnails_.find(key);
            if (!frame_->previewsPrepared(image, page) ||
                thumbnail == frame_->cached_thumbnails_.end() || !thumbnail->second.IsOk() ||
                !frame_->cached_previews_.count(key))
                return false;
        }
        return frame_->canvas_->hasImage();
    }
    void addOrientationSteps() {
        steps_.push_back(
            {"Orientation: the menu",
             [this] {
                 beginProject({photograph("orientation.png", 1)});
                 choose(0);
                 frame_->queuePreviews();
             },
             [this] { return spreadSettled(); },
             [this] {
                 check("Orientation offers Automatic and the four angles",
                       frame_->orientation_setting_->GetStrings() ==
                           dewarper::gui::textChoices({"Automatic", wxS("0\u00b0"), wxS("90\u00b0"),
                                                       wxS("180\u00b0"), wxS("270\u00b0")}));
                 chooseItem(frame_->orientation_setting_, 2);
             }});
        steps_.push_back(
            {"Orientation: 90 degrees", [] {},
             [this] {
                 return spreadSettled() &&
                        frame_->document_->state.current().document->options.orientation;
             },
             [this] {
                 check("90\u00b0 turns the photograph clockwise",
                       frame_->document_->state.current().document->image.automatic_quarter_turns ==
                           -1);
                 beginProject({photograph("orientation-spread.png", 2)});
                 choose(0);
                 frame_->queuePreviews();
             }});
        steps_.push_back({"Orientation: a spread", [] {},
                          [this] {
                              return spreadSettled() &&
                                     frame_->document_->state.current().document->pages.size() == 2;
                          },
                          [this] {
                              check("Orientation can be changed for a page of two",
                                    frame_->orientation_setting_->IsThisEnabled());
                              chooseItem(frame_->orientation_setting_, 3);
                              check("both pages of the spread wait for the new orientation",
                                    frame_->document_->state.corrections.size() == 1 &&
                                        frame_->document_->state.corrections[0].page ==
                                            kWholeImage);
                          }});
        steps_.push_back(
            {"Orientation: the spread turned", [] {},
             [this] {
                 return spreadSettled() &&
                        frame_->document_->state.current().document->options.orientation;
             },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 check("180\u00b0 turns both pages of the spread",
                       image.document->pages.size() == 2 &&
                           image.document->image.automatic_quarter_turns == 2 &&
                           image.analysisOptions(0).orientation == 2 &&
                           image.analysisOptions(1).orientation == 2);
             }});
    }
    void addIndependentPageSteps() {
        auto kept = std::make_shared<KeptPage>();
        steps_.push_back(
            {"Independent pages: Non-Music for page A",
             [this] {
                 beginProject({photograph("independent-spread.png", 2)});
                 choose(0);
                 frame_->queuePreviews();
             },
             [this] { return spreadSettled(); },
             [this, kept] {
                 const auto &image = frame_->document_->state.current();
                 check("page A of the spread is on display",
                       image.document->pages.size() == 2 && image.page == 0);
                 *kept = keptPage(1);
                 std::printf("SELF-TEST NOTE: before: shown content %d, selected %d, busy %d, can "
                             "change %d, loading %d, updating %d\n",
                             frame_->shownImportSettings().music,
                             frame_->music_setting_->GetSelection(), int(frame_->busy_),
                             int(frame_->canChangeImportSettings()), int(frame_->loading_project_),
                             int(frame_->updating_settings_));
                 chooseItem(frame_->music_setting_, 2);
                 std::printf(
                     "SELF-TEST NOTE: after: shown content %d, selected %d, corrections %zu, page "
                     "analysis %d\n",
                     frame_->shownImportSettings().music, frame_->music_setting_->GetSelection(),
                     frame_->document_->state.corrections.size(),
                     engine::contentChoice(frame_->document_->state.current().analysisOptions(0)));
                 std::fflush(stdout);
                 check("Non-Music for page A applies at once, its correction pending",
                       !frame_->document_->state.corrections.empty());
             }});
        steps_.push_back(
            {"Independent pages: page B as it was", [] {}, [this] { return spreadSettled(); },
             [this, kept] {
                 const auto &image = frame_->document_->state.current();
                 check("page A has Non-Music",
                       image.document != kept->document && image.analysisOptions(0).music == false);
                 checkUnchanged(*kept, "Non-Music for page A");
                 choose(1);
             }});
        steps_.push_back({"Independent pages: Non-Music for page B", [] {},
                          [this] { return spreadSettled(); },
                          [this, kept] {
                              check("page B of the spread is on display",
                                    frame_->document_->state.current().page == 1);
                              *kept = keptPage(0);
                              chooseItem(frame_->music_setting_, 2);
                              check("Non-Music for page B applies at once, its correction pending",
                                    !frame_->document_->state.corrections.empty());
                          }});
        steps_.push_back(
            {"Independent pages: page A as it was", [] {}, [this] { return spreadSettled(); },
             [this, kept] {
                 const auto &image = frame_->document_->state.current();
                 check("page B has Non-Music",
                       image.document != kept->document && image.analysisOptions(1).music == false);
                 checkUnchanged(*kept, "Non-Music for page B");
                 *kept = keptPage(0);
                 frame_->stepHistory(false);
             }});
        steps_.push_back({"Independent pages: page A as it was after an undo", [] {},
                          [this] { return spreadSettled(); },
                          [this, kept] {
                              const auto &image = frame_->document_->state.current();
                              check("the undo takes page B's Non-Music back",
                                    image.page == 1 && image.analysisOptions(1).music != false &&
                                        image.analysisOptions(0).music == false);
                              checkUnchanged(*kept, "An undo of page B's change");
                          }});
    }
    bool counts(const ShownWarning &warning) const {
        if (!warning.image)
            return true;
        const auto &state = frame_->document_->state;
        for (const auto &image : state.images)
            if (sourceKey(*image.document) == warning.image->source) {
                const auto pages = image.document->pages.size();
                if (warning.image->page && *warning.image->page < pages)
                    return image.pageEnabled(*warning.image->page);
                bool enabled = false;
                for (std::size_t page = 0; page < pages; ++page)
                    enabled = enabled || image.pageEnabled(page);
                return enabled;
            }
        for (const auto &image : state.pending_images)
            if (image.key() == warning.image->source)
                return image.enabled;
        return false;
    }
#ifdef __WXMSW__
    std::vector<wxTreeItemId> warningRows(const wxTreeItemId &parent) const {
        std::vector<wxTreeItemId> rows;
        wxTreeItemIdValue cookie;
        const auto *tree = frame_->warnings_tree_;
        for (auto row = tree->GetFirstChild(parent, cookie); row.IsOk();
             row = tree->GetNextChild(parent, cookie))
            rows.push_back(row);
        return rows;
    }
    std::vector<wxTreeItemId> warningRows() const {
        return warningRows(frame_->warnings_tree_->GetRootItem());
    }
#else
    std::vector<wxDataViewItem> warningRows(const wxDataViewItem &parent = {}) const {
        std::vector<wxDataViewItem> rows;
        for (int row = 0; row < frame_->warnings_tree_->GetChildCount(parent); ++row)
            rows.push_back(frame_->warnings_tree_->GetNthChild(parent, row));
        return rows;
    }
#endif
    std::vector<wxString> listedWarnings() const {
        std::vector<wxString> lines;
        const auto *tree = frame_->warnings_tree_;
        if (!tree)
            return lines;
        for (const auto &row : warningRows()) {
            const auto children = warningRows(row);
            if (children.empty())
                lines.push_back(tree->GetItemText(row));
            for (const auto &child : children)
                lines.push_back(
                    ShownWarning{tree->GetItemText(row), tree->GetItemText(child), {}, {}}.line());
        }
        return lines;
    }
    std::size_t countedChecksWarnings() const {
        return static_cast<std::size_t>(
            std::count_if(frame_->shown_warnings_.begin(), frame_->shown_warnings_.end(),
                          [this](std::size_t index) {
                              return frame_->warnings_[index].english.rfind("a warning of", 0) == 0;
                          }));
    }
    void checkCountedWarnings(const std::string &when) {
        std::vector<wxString> expected;
        for (const auto &warning : frame_->warnings_)
            if (counts(warning))
                expected.push_back(warning.line());
        const auto count = expected.size();
        const auto label = buttonLabel(
            wxString::Format(wxPLURAL("&Warnings (%zu)", "&Warnings (%zu)", count), count));
        check("the Warnings button counts the warnings that count, " + when,
              frame_->shown_warnings_.size() == count &&
                  frame_->warnings_button_->IsShown() == (count != 0) &&
                  (count == 0 || frame_->warnings_button_->GetLabel() == label));
        auto listed = listedWarnings();
        std::sort(expected.begin(), expected.end());
        std::sort(listed.begin(), listed.end());
        check("the Warnings window lists the warnings that count, " + when, listed == expected);
    }
    fs::path exportTo(const std::string &name) {
        auto &state = frame_->document_->state;
        state.output_directory = folder_ / name;
        fs::create_directories(state.output_directory);
        state.gui_state["export_destination"] = static_cast<int>(ExportDestination::SelectedFolder);
        frame_->updateSettings();
        return state.output_directory;
    }
    // PLATFORM_CHECKS
    // LAYOUT_CHECKS
    // BOUNDARY_CHECKS
    // MEMORY_CHECKS
    void buildRecoverySteps() {
        steps_.push_back(
            {"recovery: an edit written to the recovery file, then Don't Save", [] {},
             [this] { return idle(); },
             [this] {
                 beginProject({photograph("recovery-written.png")});
                 choose(0);
                 auto *document = frame_->document_;
                 document->Modify(false);
                 frame_->setPagesEnabled({previewKey(document->state.current())}, false);
                 frame_->recovery_timer_.Stop();
                 frame_->writeRecovery();
                 dewarper::gui::ProjectWriter::waitForAll();
                 const auto file = frame_->recoveryFile();
                 auto described = file;
                 described.replace_extension(".json");
                 bool edit_kept = false;
                 if (!file.empty() && fs::exists(file)) {
                     const auto saved = engine::loadProject(file);
                     edit_kept = saved.images.size() == 1 && !saved.images[0].pageEnabled(0);
                 }
                 check("the recovery file holds the edit, and its description is beside it",
                       edit_kept && fs::exists(described));
                 document->Modify(false);
                 dewarper::gui::ProjectWriter::waitForAll();
                 check("Don't Save removes the recovery file and its description",
                       !fs::exists(file) && !fs::exists(described));
             }});
        steps_.push_back(
            {"recovery: windows closed while their projects are restored", [] {},
             [this] { return idle(); },
             [this] {
                 beginProject({photograph("restored.png")});
                 choose(0);
                 const auto state = frame_->snapshot();
                 restored_original_ = folder_ / "restored.dewarper";
                 engine::saveProject(restored_original_, state);
                 restoring_.clear();
                 restored_files_.clear();
                 for (const bool discarded : {false, true}) {
                     auto *restoring = openMemoryProject();
                     check("a window opens for a project restored", restoring != nullptr);
                     const auto file = restoring->recoveryFile();
                     check("the window has a recovery file", !file.empty());
                     engine::saveProject(file, state);
                     auto described = file;
                     described.replace_extension(".json");
                     engine::writeFileWhole(
                         described,
                         dewarper::gui::recoveryAbout(restored_original_, "restored").dump());
                     restored_files_.push_back(file);
                     restoring->openRecovered(file, restored_original_, "restored");
                     check("the project is being restored, unedited until it is",
                           restoring->recovering_.has_value() && restoring->loading_project_ &&
                               !restoring->document_->IsModified());
                     restoring->document_->discard_changes = discarded;
                     restoring_.push_back(restoring);
                     restoring->Close();
                 }
             }});
        steps_.push_back(
            {"recovery: the recovery files stay, and are offered at the next launch", [] {},
             [this] {
                 return idle() && std::none_of(restoring_.begin(), restoring_.end(),
                                               [](const wxWeakRef<EditorFrame> &window) {
                                                   return window.get() != nullptr;
                                               });
             },
             [this] {
                 dewarper::gui::ProjectWriter::waitForAll();
                 const auto sessions = folder_ / "recovery-next-launch";
                 fs::remove_all(sessions);
                 fs::create_directories(sessions / "session-ended");
                 bool kept = true;
                 for (const auto &file : restored_files_) {
                     auto described = file;
                     described.replace_extension(".json");
                     for (const auto &copied : {file, described}) {
                         kept = kept && fs::exists(copied);
                         if (fs::exists(copied))
                             fs::copy_file(copied, sessions / "session-ended" / copied.filename());
                         fs::remove(copied);
                     }
                 }
                 dewarper::gui::RecoverySession next;
                 const auto offered = next.abandoned(sessions);
                 next.discardAbandoned();
                 check("windows closed while their projects are restored keep their recovery "
                       "files (closed, and by Quit with Discard Changes)",
                       kept);
                 check("the recovery files are offered at the next launch, as the project they "
                       "recover",
                       offered.size() == 2 &&
                           std::all_of(offered.begin(), offered.end(),
                                       [this](const dewarper::gui::Recovery &recovery) {
                                           return recovery.original == restored_original_ &&
                                                  recovery.name == "restored";
                                       }));
             }});
    }
    void buildSteps() {
        steps_.push_back({"the start shows no message box", [] {}, [] { return true; },
                          [this] {
                              std::string logged;
                              for (const auto &message : StartupLog::messages)
                                  logged += " | " + std::string(message.utf8_str());
                              check("the start shows no message box" + logged,
                                    StartupLog::messages.empty());
                          }});
#if DEWARPER_SELF_TEST_MODELS
        steps_.push_back(
            {"the models run on the GPU and on the CPU", []{}, [] { return true; },
             [this] {
                 namespace models = dewarper::detail::models;
                 for (const char *name : {"docaligner-lcnet100", "ppocrv5-mobile-det",
                                          "efficienttam-ti-encoder", "efficienttam-ti-decoder"}) {
                     const auto &loaded = models::network(name);
                     check(std::string("the model ") + name + " loads" +
                               (loaded.error.empty() ? "" : ": " + loaded.error),
                           loaded.network != nullptr);
                 }
                 const int shape[] = {1, 3, 256, 256};
                 cv::Mat page(4, shape, CV_32F);
                 cv::randu(page, 0, 1);
                 auto &network = *models::network("docaligner-lcnet100").network;
                 const bool gpu = engine::gpuAnalysis();
                 engine::setGpuAnalysis(false);
                 const auto cpu = network.run({{ "img", page }});
                 engine::setGpuAnalysis(true);
                 const auto status = engine::gpuStatus();
                 const auto other = network.run({{ "img", page }});
                 engine::setGpuAnalysis(gpu);
                 double largest = 0;
                 for (std::size_t i = 0; i < cpu.size() && i < other.size(); ++i)
                     largest = std::max(largest, cv::norm(cpu[i], other[i], cv::NORM_INF));
                 std::printf("SELF-TEST models: GPU %s; largest difference %g\n",
                             status.available
                                 ? status.description.english().c_str()
                                 : ("none (" + status.description.english() + ")").c_str(),
                             largest);
                 check("the page model's outputs, GPU against CPU",
                       cpu.size() == 1 && other.size() == 1 && largest <= 1e-3);
#ifdef __WXOSX__
                 if (status.available)
                     check("the page model ran on Metal", largest != 0);
#endif
             }});
#endif
#ifdef __WXOSX__
        steps_.push_back({"the About window's title bar is seamless",
                          [] { application().showAboutWindow(); },
                          [] { return application().selfTestAboutWindow() != nullptr; },
                          [this] {
                              auto *about = application().selfTestAboutWindow();
                              check("the About window's title bar is seamless",
                                    about && dewarper::gui::selfTestSeamlessTitleBar(about));
                              if (about)
                                  about->Hide();
                          }});
#endif
        steps_.push_back(
            {"create isolated three-page project",
             [this] {
                 auto &state = frame_->document_->state;
                 state.images.clear();
                 state.pending_images.clear();
                 state.output_directory = folder_ / "exports";
                 fs::create_directories(state.output_directory);
                 state.gui_state["export_destination"] =
                     static_cast<int>(ExportDestination::SelectedFolder);
                 state.gui_state["export_despite_warnings"] = true;
                 state.previews->setProject({}, false);
                 for (int i = 0; i != 3; ++i) {
                     const auto path = folder_ / (std::to_string(i + 1) + "-page.png");
                     cv::Mat pixels(320, 240, CV_8UC3, cv::Scalar(242 - 20 * i, 243 - 10 * i, 244));
                     cv::imwrite(path.string(), pixels);
                     engine::AnalysisOptions options;
                     options.page_count = 1;
                     options.orientation = 0;
                     auto document =
                         std::make_shared<engine::Document>(engine::openDocument(path, options));
                     if (i != 1) {
                         document->assessment["reason"] = "sparse";
                         document->pages[0].model.diagnostics["reason"] = "sparse";
                         document->pages[0].model.diagnostics["content_assessment"] =
                             document->assessment;
                     }
                     engine::RenderOptions rendering;
                     rendering.crop.clear();
                     if (i != 1) {
                         const auto full = engine::planCanvas(*document, 0, rendering);
                         const double width = (full.size.width - 1) / full.ppu;
                         const double height = (full.size.height - 1) / full.yppu;
                         const double inset = i == 0 ? .25 : .15;
                         engine::setCustomCrop(
                             *document, 0,
                             std::array<double, 4>{full.origin.x + inset * width,
                                                   full.origin.y + inset * height,
                                                   full.origin.x + (1 - inset) * width,
                                                   full.origin.y + (1 - inset) * height});
                     }
                     state.images.emplace_back(document, rendering);
                     PreparedPreview preview(
                         engine::renderPreview(*document, 0, rendering, {240, 320}),
                         dewarper::gui::PreviewSource{document, 0, rendering});
                     preview.rgb = dewarper::gui::displayRgb(preview);
                     frame_->storePreview(previewKey(state.images.back()), preview);
                 }
                 state.active_image = 0;
                 frame_->displayed_page_.reset();
                 frame_->refreshSidebar();
                 choose(0);
                 frame_->Layout();
             },
             [this] { return idle(); },
             [this] {
                 check("three synthetic pages with a blank middle page",
                       frame_->sidebar_pages_.size() == 3 && frame_->canvas_->hasImage());
                 check("ordinary page is editable", frame_->editablePage());
                 auto *sidebar = frame_->image_list_;
                 const auto rows = sidebar->selfTestAccessibility();
                 const auto previous_current = sidebar->GetCurrent();
                 std::vector<int> previous_selection;
                 for (std::size_t i = 0; i < sidebar->GetItemCount(); ++i)
                     if (sidebar->IsSelected(i))
                         previous_selection.push_back(static_cast<int>(i));
                 sidebar->selectOnly(0);
                 sidebar->Select(1);
                 sidebar->SetCurrent(0);
                 wxEvtHandler interception;
                 int menu_row = wxNOT_FOUND;
                 interception.Bind(wxEVT_CONTEXT_MENU, [&](wxContextMenuEvent &event) {
                     menu_row = sidebar->GetCurrent();
                     check("accessible sidebar context uses normal keyboard menu path",
                           event.GetPosition() == wxDefaultPosition);
                 });
                 sidebar->PushEventHandler(&interception);
                 const bool requested = rows->showMenu(1, rows->get(1)->identity);
                 sidebar->PopEventHandler(false);
                 const auto anchor = sidebar->contextMenuPosition(wxDefaultPosition);
                 check("sidebar keyboard menu is anchored to current row and keeps multi-selection",
                       requested && menu_row == 1 && sidebar->GetSelectedCount() == 2 &&
                           sidebar->VirtualHitTest(anchor.y) == 1);
                 const auto mouse = sidebar->ClientToScreen(wxPoint(12, 17));
                 check("sidebar mouse context location is unchanged",
                       sidebar->contextMenuPosition(mouse) == wxPoint(12, 17));
                 sidebar->DeselectAll();
                 for (const auto row : previous_selection)
                     sidebar->Select(row);
                 sidebar->SetCurrent(previous_current);
             }});
        steps_.push_back(
            {"files are named as the system names them", [] {}, [this] { return idle(); },
             [this] {
                 auto &app = application();
                 const auto project = folder_ / "Pisne 2.0.dewarper";
                 std::ofstream(project) << "{}";
                 const auto history = displayPath(project);
                 const auto systemName = [](const fs::path &file, const wxString &whole) {
                     const auto name = dewarper::gui::systemFileName(file);
                     return name.empty() ? whole : name;
                 };
                 const auto welcomeName = [&] {
                     auto *list = dynamic_cast<wxDataViewListCtrl *>(
                         wxWindow::FindWindowByName(_("Recent Projects"), app.parentFrame()));
                     return list && list->GetItemCount() > 0
                                ? list->GetTextValue(0, 0).BeforeFirst('\n')
                                : wxString();
                 };
                 const auto menuName = [&] {
                     auto *item = frame_->GetMenuBar()->FindItem(kRecentFirst);
                     return item ? item->GetItemLabelText() : wxString();
                 };
                 const auto listedAs = [&](const wxString &name) {
                     return welcomeName() == name && menuName().EndsWith(name) &&
                            (name == "Pisne 2.0.dewarper" || name == "Pisne 2.0");
                 };
                 app.manager()->AddFileToHistory(history);
                 check("a recent project is listed as the system names its file",
                       listedAs(systemName(project, "Pisne 2.0.dewarper")));
                 const auto page = folder_ / "1-page.png";
                 const auto pageListed = [&](const wxString &name) {
                     const auto row = frame_->image_list_->selfTestAccessibility()->get(0);
                     const wxString format = _("%s, %d of %d");
                     const auto at = format.find("%s"), next = format.find('%', at + 2);
                     const auto listed = format.Left(at) + name + format.Mid(at + 2, next - at - 2);
                     return row && row->name.StartsWith(listed);
                 };
                 check("a page is listed as the system names its file",
                       pageListed(systemName(page, "1-page.png")));
#ifdef __WXOSX__
                 check("a file's extension is shown until it is hidden",
                       listedAs("Pisne 2.0.dewarper") && pageListed(systemName(page, wxString())) &&
                           systemName(page, wxString()) == "1-page.png");
                 const bool hidden = dewarper::gui::setFileExtensionHidden(project, true) &&
                                     dewarper::gui::setFileExtensionHidden(page, true);
                 app.refreshDisplayNames();
                 frame_->refreshSidebar();
                 const auto finder = systemName(project, wxString());
                 const auto finder_page = systemName(page, wxString());
                 check("a recent project and a page are listed as Finder names them, with their "
                       "extensions hidden: " +
                           std::string(finder.utf8_str()) + ", " +
                           std::string(finder_page.utf8_str()),
                       hidden && listedAs(finder) && pageListed(finder_page));
                 dewarper::gui::setFileExtensionHidden(page, false);
                 app.refreshDisplayNames();
                 frame_->refreshSidebar();
#endif
                 for (std::size_t index = 0; index < app.manager()->GetHistoryFilesCount(); ++index)
                     if (app.manager()->GetHistoryFile(index) == history) {
                         app.manager()->RemoveFileFromHistory(index);
                         break;
                     }
                 app.recentProjectsChanged();
             }});
        steps_.push_back(
            {"rendering settings and untouched decimal", [] {}, [this] { return idle(); },
             [this] {
                 frame_->tasks_.clear();
                 auto &state = frame_->document_->state;
                 auto &options = state.current().renderOptions(0);
                 options.crop_background = "paper";
                 options.layer_crops = true;
                 options.content_handwriting = true;
                 options.scale = 1.23456789012345;
                 state.drafts.clear();
                 frame_->updateSettingsControls();
                 const auto result = frame_->renderOptions();
                 check("retry preserves background and both layer flags",
                       result.crop_background == "paper" && result.layer_crops &&
                           result.content_handwriting);
                 frame_->applyExportSizing(false);
                 check("untouched field retains exact scale",
                       state.current().renderOptions(0).scale == 1.23456789012345);
                 frame_->scale_setting_->ChangeValue("1e");
                 frame_->rememberNumberEdit(frame_->scale_setting_);
                 frame_->updateSettingsControls();
                 check("incomplete numeric spelling survives a background refresh",
                       frame_->scale_setting_->GetValue() == "1e");
                 frame_->scale_setting_->setCanonicalValue("2.5");
                 check("typing starts deferred commit", frame_->export_sizing_timer_.IsRunning());
                 frame_->updateSettingsControls();
                 check("refresh retains uncommitted scale",
                       frame_->scale_setting_->canonicalValue() == "2.5");
                 frame_->applyExportSizing(false);
                 check("preserved scale applies", state.current().renderOptions(0).scale == 2.5);
                 frame_->scale_setting_->setCanonicalValue("1.375");
                 choose(2);
                 check("navigation commits the old page's input",
                       state.images[0].renderOptions(0).scale == 1.375 &&
                           state.current().renderOptions(0).scale == 1.);
                 choose(0);
             }});
        steps_.push_back({"signed crop coordinates and safe extreme conversion", [] {},
                          [this] { return idle(); },
                          [this] {
                              const auto bounds = frame_->customCropBounds({-20, -10, 100, 120});
                              check("negative origin is a valid crop", bool(bounds));
                              frame_->applyCustomCrop(*bounds);
                              frame_->updateCustomCropFields();
                              frame_->custom_crop_fields_[2]->changeCanonicalValue("101");
                              frame_->applyCustomCropFields();
                              const auto stored =
                                  frame_->document_->state.current().document->pages[0].custom_crop;
                              check("width changes with a negative crop origin",
                                    frame_->customCropPixels(*stored) ==
                                        std::optional<std::array<int, 4>>(
                                            std::array<int, 4>{-20, -10, 101, 120}));
                              check("extreme crop is not narrowed to int",
                                    !frame_->customCropPixels({-1e300, -1e300, 1e300, 1e300}));
                          }});
        steps_.push_back(
            {"negative crop margins", [] {}, [this] { return idle(); },
             [this] {
                 auto &state = frame_->document_->state;
                 const auto applied = [&] {
                     const auto &image = state.current();
                     return image.renderOptions(image.page);
                 };
                 const auto planned = [&] {
                     const auto &image = state.current();
                     return engine::planCanvas(*image.document, image.page, applied());
                 };
                 const int original = applied().extra_crop_margin;
                 auto *field = frame_->extra_crop_margin_setting_;
                 field->setCanonicalValue("0");
                 frame_->applyCropMargin();
                 const auto whole = planned().size;
                 field->setCanonicalValue("-10");
                 frame_->applyCropMargin();
                 check("a negative crop margin applies",
                       applied().extra_crop_margin == -10 &&
                           frame_->restoreInvalidField(field).empty());
                 check("a negative crop margin takes its pixels off each side",
                       planned().size == whole - cv::Size(20, 20));
                 field->setCanonicalValue("-2147483648");
                 frame_->applyCropMargin();
                 const auto emptied = planned();
                 const auto &image = state.current();
                 const auto preview =
                     engine::renderPreview(*image.document, image.page, applied(), {200, 200});
                 check("a crop with no pixel left is a blank page's white pixel, quietly",
                       applied().extra_crop_margin == std::numeric_limits<int>::min() &&
                           frame_->restoreInvalidField(field).empty() &&
                           emptied.size == cv::Size(1, 1) && emptied.crop.value("blank", false) &&
                           emptied.warnings.empty() && emptied.crop_failure_code.empty() &&
                           preview.bgr.size() == cv::Size(1, 1) &&
                           preview.bgr.at<cv::Vec3b>(0, 0) == cv::Vec3b::all(255));
                 field->setCanonicalValue(wxString::Format("%d", original));
                 frame_->applyCropMargin();
                 check("the crop margin is restored", applied().extra_crop_margin == original);
             }});
        steps_.push_back(
            {"export commands and the crop warning bar", [] {}, [this] { return idle(); },
             [this] {
                 auto *bar = frame_->GetMenuBar();
                 wxMenu *export_menu = nullptr, *all_menu = nullptr, *file_menu = nullptr;
                 auto *export_item = bar->FindItem(kExport, &export_menu);
                 auto *all_item = bar->FindItem(kExportAll, &all_menu);
                 bar->FindItem(kAddImages, &file_menu);
                 check("the export commands are in the File menu", export_item && all_item &&
                                                                       export_menu == file_menu &&
                                                                       all_menu == file_menu);
                 std::map<std::pair<int, int>, std::vector<int>> shortcuts;
                 std::function<void(wxMenu *)> collect = [&](wxMenu *menu) {
                     for (auto *item : menu->GetMenuItems()) {
                         if (item->GetSubMenu())
                             collect(item->GetSubMenu());
                         if (const std::unique_ptr<wxAcceleratorEntry> shortcut{item->GetAccel()})
                             shortcuts[{shortcut->GetFlags(), shortcut->GetKeyCode()}].push_back(
                                 item->GetId());
                     }
                 };
                 for (std::size_t menu = 0; menu < bar->GetMenuCount(); ++menu)
                     collect(bar->GetMenu(menu));
                 check("Export Image alone has Command-E",
                       shortcuts[{wxACCEL_CTRL, 'E'}] == std::vector<int>{kExport});
                 check("Export All Images alone has Shift-Command-E",
                       shortcuts[{wxACCEL_CTRL | wxACCEL_SHIFT, 'E'}] ==
                           std::vector<int>{kExportAll});
                 auto &state = frame_->document_->state;
                 const auto &image = state.current();
                 const auto key = cropModeKey(image, image.page);
                 const std::string cuts =
                     "A background-free page crop would cut into detected content. Review the "
                     "crop.";
                 check("the bar's warning is the renderer's", engine::isCropReviewWarning(cuts));
                 export_despite_warnings_ = state.gui_state.value("export_despite_warnings", false);
                 state.gui_state["export_despite_warnings"] = false;
                 for (std::size_t page = 0; page < image.document->pages.size(); ++page)
                     state.gui_state["processing_warnings"][cropModeKey(image, page)] =
                         nlohmann::json::array();
                 state.gui_state["processing_warnings"][key] = nlohmann::json::array({cuts});
                 state.gui_state["reviewed_crops"].erase(key);
                 frame_->recordWarning(engine::Message::fromEnglish(cuts).about(
                     image.document->source_path.filename().u8string()));
                 frame_->updateCropReviewBar();
                 const auto listed = [this] {
                     return std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                        [](const ShownWarning &warning) {
                                            return engine::isCropReviewWarning(warning.english);
                                        });
                 };
                 const std::set<SourceKey> only{sourceKey(*image.document)};
                 check("the crop warning bar shows", frame_->crop_review_bar_->IsShown());
                 check("the crop warning is listed", listed());
                 check("an export would leave the page out",
                       frame_->exportLeavesOutWarnedImages(false, only));
                 frame_->dismissCropWarning();
                 check("Dismiss hides the crop warning bar", !frame_->crop_review_bar_->IsShown());
                 check("Dismiss marks the crop reviewed", engine::cropReviewed(state, key));
                 check("Dismiss takes the warning out of the list", !listed());
                 check("an export leaves no page out for a reviewed crop",
                       !frame_->exportLeavesOutWarnedImages(false, only));
                 state.gui_state["reviewed_crops"].erase(key);
                 state.gui_state["export_despite_warnings"] = true;
                 check("an export despite warnings leaves no page out",
                       !frame_->exportLeavesOutWarnedImages(true, {}));
                 reviewed_crop_key_ = key;
                 frame_->stepHistory(false);
             }});
        steps_.push_back(
            {"undo brings the crop warning back", [] {}, [this] { return idle(); },
             [this] {
                 auto &state = frame_->document_->state;
                 check("Undo takes the review back",
                       !engine::cropReviewed(state, reviewed_crop_key_));
                 check("the crop warning bar shows again", frame_->crop_review_bar_->IsShown());
                 frame_->clearWarnings();
                 check("Clear Warnings dismisses the crop warning",
                       engine::cropReviewed(state, reviewed_crop_key_) &&
                           !frame_->crop_review_bar_->IsShown() && frame_->warnings_.empty());
                 state.gui_state["reviewed_crops"].erase(reviewed_crop_key_);
                 frame_->updateCropReviewBar();
                 check("an unreviewed crop warning shows the bar",
                       frame_->crop_review_bar_->IsShown());
                 state.gui_state["processing_warnings"].erase(reviewed_crop_key_);
                 state.gui_state["export_despite_warnings"] = export_despite_warnings_;
                 frame_->updateCropReviewBar();
                 check("the crop warning bar goes with the warning",
                       !frame_->crop_review_bar_->IsShown());
             }});
        steps_.push_back(
            {"a source that changed while it was read", [] {}, [this] { return idle(); },
             [this] {
                 const std::uint64_t id = 987654321;
                 bool retried = true;
                 for (int retry = 0; retry < 3; ++retry)
                     retried = frame_->retryChangedSource(id) && retried;
                 check("a source that changed is read again three times",
                       retried && !frame_->retryChangedSource(id));
                 frame_->source_retry_timer_.Stop();
                 frame_->source_changes_due_.clear();
                 const SourceKey first{fs::u8path("/nowhere/changing.tif"), 0},
                     second{fs::u8path("/nowhere/changing.tif"), 1};
                 const auto shown = [this] {
                     return std::count_if(frame_->warnings_.begin(), frame_->warnings_.end(),
                                          [](const ShownWarning &warning) {
                                              return warning.subject == "changing.tif";
                                          });
                 };
                 frame_->showSourceChange(
                     first,
                     engine::Message("source image changed while its frames were inspected"));
                 frame_->showSourceChange(
                     second, engine::Message("source image changed while it was decoded"));
                 check("a file whose source changed has one warning", shown() == 1);
                 frame_->sourceReadUnchanged(first);
                 check("the warning stays while another image of the file failed so", shown() == 1);
                 frame_->sourceReadUnchanged(second);
                 check("the warning goes once the file reads unchanged", shown() == 0);
             }});
        steps_.push_back({"deliver a late raw thumbnail", [] {}, [this] { return idle(); },
                          [this] {
                              frame_->tasks_.clear();
                              const auto key = previewKey(frame_->document_->state.current());
                              expected_pixels_ = frame_->cached_previews_.at(key).bgr.clone();
                              auto channel = std::make_shared<dewarper::gui::WorkerChannel>(frame_);
                              dewarper::gui::Task raw;
                              raw.kind = dewarper::gui::TaskKind::SourcePreview;
                              raw.source = std::get<0>(key);
                              raw.frame = std::get<1>(key);
                              const auto id = frame_->tasks_.add(raw);
                              frame_->tasks_.started(id, channel);
                              auto update = std::make_shared<ImportUpdate>();
                              update->kind = ImportUpdate::Kind::Thumbnail;
                              update->task = id;
                              update->source = sourceKey(key);
                              update->previews.push_back(
                                  sourcePreview(cv::Mat(320, 240, CV_8UC3, cv::Scalar(7, 8, 9))));
                              postImportUpdate(channel, update);
                          }});
        steps_.push_back({"late raw result leaves corrected pixels intact",
                          [] {},
                          {},
                          [this] {
                              const auto &pixels =
                                  frame_->cached_previews_
                                      .at(previewKey(frame_->document_->state.current()))
                                      .bgr;
                              check("late source preview cannot replace corrected cache",
                                    pixels.size() == expected_pixels_.size() &&
                                        cv::norm(pixels, expected_pixels_, cv::NORM_INF) == 0.);
                              frame_->tasks_.clear();
                          }});
        steps_.push_back({"thread startup fails before an ordinary job", [] {},
                          [this] { return idle(); },
                          [this] {
                              dewarper::gui::BackgroundJobs::self_test_fail_next = true;
                              frame_->run([](const engine::PipelineCallbacks &) -> WorkerResult {
                                  throw std::runtime_error("should not execute");
                              });
                          }});
        steps_.push_back(
            {"ordinary startup failure is terminal", [] {}, [this] { return !frame_->busy_; },
             [this] {
                 check("startup failure clears busy state", !frame_->busy_);
                 check("startup failure is reported",
                       std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                   [](const auto &s) {
                                       return s.english.find("Could not start processing") !=
                                              std::string::npos;
                                   }));
             }});
        steps_.push_back({"export startup failure is counted", [] {}, [this] { return idle(); },
                          [this] {
                              failed_export_ = std::make_shared<ExportBatch>();
                              failed_export_->all_images = true;
                              failed_export_->remaining = 1;
                              failed_export_->plan.jobs.resize(1);
                              dewarper::gui::Task task;
                              task.kind = dewarper::gui::TaskKind::Export;
                              task.source =
                                  frame_->document_->state.current().document->source_path;
                              task.batch = failed_export_;
                              failed_task_ = frame_->tasks_.add(task);
                              dewarper::gui::BackgroundJobs::self_test_fail_next = true;
                              frame_->startTask(failed_task_);
                          }});
        steps_.push_back(
            {"failed export completion preserves accounting", [] {},
             [this] {
                 const auto *task = frame_->tasks_.find(failed_task_);
                 return task && task->state == dewarper::gui::TaskState::Failed;
             },
             [this] {
                 check("failed export ends its slot exactly once",
                       failed_export_->remaining == 0 && failed_export_->skipped == 1 &&
                           failed_export_->count == 0);
                 check("failed export does not arm cache removal",
                       !frame_->exported_all_successfully_);
                 check("failed export appears in warnings",
                       std::any_of(
                           frame_->warnings_.begin(), frame_->warnings_.end(), [](const auto &s) {
                               return s.english.find("export failed: Could not start the task") !=
                                      std::string::npos;
                           }));
                 frame_->tasks_.setPaused(true);
                 frame_->resumeTask(failed_task_);
                 check("retry reverses failed export terminal accounting",
                       failed_export_->remaining == 1 && failed_export_->skipped == 0);
                 frame_->tasks_.clear();
                 frame_->tasks_.setPaused(false);
             }});
        steps_.push_back({"export planner startup failure", [] {}, [this] { return idle(); },
                          [this] {
                              auto batch = std::make_shared<ExportBatch>();
                              batch->all_images = true;
                              dewarper::gui::BackgroundJobs::self_test_fail_next = true;
                              frame_->planExportBatch(batch);
                          }});
        steps_.push_back({"planner failure leaves no active plan", [] {},
                          [this] { return !frame_->plan_channel_; },
                          [this] {
                              check("planner failure is reported and releases planning state",
                                    std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                                [](const auto &warning) {
                                                    return warning.english.find(
                                                               "Could not start export planning") !=
                                                           std::string::npos;
                                                }));
                          }});
        steps_.push_back(
            {"detail worker startup failure releases its request", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 auto rendering = image.renderOptions(image.page);
                 rendering.width = 1024;
                 PreparedPreview preview(
                     engine::renderPreview(*image.document, image.page, rendering, {80, 100}),
                     dewarper::gui::PreviewSource{image.document, image.page, rendering});
                 preview.rgb = dewarper::gui::displayRgb(preview);
                 frame_->canvas_->setPreview(preview);
                 frame_->canvas_->setZoom(2.);
                 dewarper::gui::BackgroundJobs::self_test_fail_next = true;
                 frame_->canvas_->selfTestRequestDetail();
                 check("failed detail launch keeps pixels and clears running request",
                       !dewarper::gui::BackgroundJobs::self_test_fail_next &&
                           !frame_->canvas_->selfTestDetailRequested() &&
                           frame_->canvas_->hasImage());
                 frame_->refreshCropPreview();
             }});
        steps_.push_back(
            {"incremental sidebar update preserves selection", [] {}, [this] { return idle(); },
             [this] {
                 frame_->image_list_->Select(0);
                 frame_->image_list_->Select(2);
                 const auto updates = dewarper::gui::ImageSidebar::self_test_full_updates;
                 const auto rows = frame_->sidebar_pages_.size();
                 frame_->updateSettingsControls();
                 const auto key = previewKey(frame_->document_->state.current());
                 frame_->storePreview(key, frame_->cached_previews_.at(key));
                 check("settings and one thumbnail do not rebuild all sidebar rows",
                       dewarper::gui::ImageSidebar::self_test_full_updates == updates);
                 check("incremental rows retain multi-selection and row identities",
                       frame_->image_list_->IsSelected(0) && frame_->image_list_->IsSelected(2) &&
                           frame_->sidebar_pages_.size() == rows);
                 frame_->image_list_->selectOnly(0);
             }});
        steps_.push_back({"the queue's images and pictures at their most all start",
                          [this] {
                              auto &jobs = application().jobs();
                              dewarper::gui::BackgroundJobs::self_test_hold_tasks = true;
                              jobs.setImagesAtOnce(mostImages());
                              for (int i = 0; i < 2 * mostImages(); ++i)
                                  jobs.launch(
                                      std::make_shared<dewarper::gui::WorkerChannel>(nullptr),
                                      [] {},
                                      i < mostImages() ? dewarper::gui::JobPlace::Images
                                                       : dewarper::gui::JobPlace::Pictures);
                          },
                          [this] { return heldTasks() == 2 * mostImages(); },
                          [this] {
                              check("the queue's images and pictures at their most all started",
                                    heldTasks() == 2 * mostImages());
                              const auto key = previewKey(frame_->document_->state.current());
                              frame_->cached_previews_.erase(key);
                              frame_->renderDisplayedPage();
                          }});
        steps_.push_back(
            {"the page on display renders while the queue's tasks hold their workers", [] {},
             [this] { return !frame_->display_channel_ && frame_->canvas_->hasImage(); },
             [this] {
                 check("the page on display rendered while the queue's tasks held their workers",
                       heldTasks() == 2 * mostImages() && frame_->cached_previews_.count(previewKey(
                                                              frame_->document_->state.current())));
                 dewarper::gui::BackgroundJobs::self_test_hold_tasks = false;
             }});
        steps_.push_back({"the queue's held tasks end", [] {}, [this] { return idle(); },
                          [this] {
                              check("the queue's held tasks ended", heldTasks() == 0);
                              application().jobs().setImagesAtOnce(
                                  dewarper::gui::loadSimultaneousImages());
                          }});
        steps_.push_back(
            {"publish an ordinary background thumbnail", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 auto result = std::make_shared<TaskPreview>();
                 result->key = previewKey(image);
                 result->document = image.document;
                 result->options = previewRendering(image.renderOptions(image.page));
                 result->preview = frame_->cached_previews_.at(result->key);
                 dewarper::gui::Task task;
                 task.kind = dewarper::gui::TaskKind::Preview;
                 task.source = image.document->source_path;
                 task.frame = image.document->source_frame;
                 task.page = image.page;
                 result->task = frame_->tasks_.add(task);
                 auto channel = std::make_shared<dewarper::gui::WorkerChannel>(frame_);
                 frame_->tasks_.started(result->task, channel);
                 auto event = std::make_unique<wxThreadEvent>(wxEVT_THREAD, kTaskPreview);
                 event->SetPayload(result);
                 thumbnail_updates_before_ = dewarper::gui::ImageSidebar::self_test_full_updates;
                 thumbnail_posted_ = std::chrono::steady_clock::now();
                 channel->post(std::move(event));
             }});
        steps_.push_back({"background thumbnail avoids structural refresh", [] {},
                          [this] {
                              return std::chrono::steady_clock::now() - thumbnail_posted_ >
                                     std::chrono::milliseconds(250);
                          },
                          [this] {
                              check("background thumbnail publication updates only its row",
                                    dewarper::gui::ImageSidebar::self_test_full_updates ==
                                        thumbnail_updates_before_);
                              frame_->tasks_.clear();
                          }});
        steps_.push_back(
            {"quality refresh waits for a canvas gesture", [] {}, [this] { return idle(); },
             [this] {
                 choose(0);
                 auto result = std::make_shared<TaskPreview>();
                 const auto &image = frame_->document_->state.current();
                 result->key = previewKey(image);
                 result->document = image.document;
                 result->options = previewRendering(image.renderOptions(image.page));
                 result->format = cached_image_format_preference;
                 result->display = frame_->cached_previews_.at(result->key);
                 result->display.bgr = result->display.bgr.clone();
                 result->display.bgr.setTo(cv::Scalar(15, 25, 35));
                 result->display.rgb = dewarper::gui::displayRgb(result->display);
                 quality_before_ = frame_->canvas_->selfTestImage();
                 frame_->canvas_->selfTestPan(true);
                 frame_->pending_quality_preview_ = result;
                 frame_->publishQualityPreview();
                 check("quality upgrade leaves active pan and visible pixels untouched",
                       frame_->pending_quality_preview_ &&
                           frame_->canvas_->hasActiveInteraction() &&
                           sameImage(quality_before_, frame_->canvas_->selfTestImage()));
                 frame_->canvas_->selfTestPan(false);
             }});
        steps_.push_back({"quality refresh is published after interaction", [] {},
                          [this] { return !frame_->pending_quality_preview_; },
                          [this] {
                              check("idle quality publication upgrades the displayed image",
                                    !sameImage(quality_before_, frame_->canvas_->selfTestImage()));
                              frame_->refreshCropPreview();
                          }});
        steps_.push_back(
            {"rendering workers respect their context format", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 const auto context = std::make_shared<dewarper::gui::PreviewContext>();
                 const auto format = cached_image_format_preference == CacheImageFormat::Png
                                         ? CacheImageFormat::Jpeg90
                                         : CacheImageFormat::Png;
                 context->setImageFormat(format);
                 const auto rendering = previewRendering(image.renderOptions(image.page));
                 (void)cachedPreviewWithRendering(image.document, image.page, rendering,
                                                  kDisplayedPreviewSize, {}, context);
                 check("display worker cannot roll back its context cache format",
                       context->disk->imageFormat() == format);
                 dewarper::gui::CropEditor::Setup setup;
                 dewarper::gui::CropBounds automatic;
                 engine::Canvas uncropped;
                 (void)cropEditingPreview(image, image.page, rendering, {}, setup, automatic,
                                          uncropped, context);
                 check("editing worker cannot roll back its context cache format",
                       context->disk->imageFormat() == format);
             }});
        steps_.push_back(
            {"change cache format while an older preview completes", [] {},
             [this] { return idle(); },
             [this] {
                 frame_->tasks_.clear();
                 frame_->tasks_.setPaused(true);
                 quality_original_format_ = cached_image_format_preference;
                 cached_image_format_preference = quality_original_format_ == CacheImageFormat::Png
                                                      ? CacheImageFormat::Jpeg90
                                                      : CacheImageFormat::Png;
                 frame_->refreshPreviewCacheFormat(true);
                 const auto &image = frame_->document_->state.current();
                 quality_result_ = std::make_shared<TaskPreview>();
                 quality_result_->key = previewKey(image);
                 quality_result_->document = image.document;
                 quality_result_->options = previewRendering(image.renderOptions(image.page));
                 quality_result_->preview = frame_->cached_previews_.at(quality_result_->key);
                 quality_result_->display = quality_result_->preview;
                 quality_result_->display.bgr = quality_result_->display.bgr.clone();
                 quality_result_->display.bgr.setTo(cv::Scalar(30, 50, 70));
                 quality_result_->display.rgb = dewarper::gui::displayRgb(quality_result_->display);
                 quality_result_->prepared = true;
                 quality_result_->source_refreshed = true;
                 quality_result_->format = quality_original_format_;
                 check("format change records retained pages awaiting quality publication",
                       frame_->pending_quality_pages_.count(quality_result_->key));
                 frame_->tasks_.clear();
                 dewarper::gui::Task task;
                 task.kind = dewarper::gui::TaskKind::Preview;
                 task.source = image.document->source_path;
                 task.frame = image.document->source_frame;
                 task.page = image.page;
                 quality_result_->task = frame_->tasks_.add(task);
                 quality_channel_ = std::make_shared<dewarper::gui::WorkerChannel>(frame_);
                 frame_->tasks_.started(quality_result_->task, quality_channel_);
                 quality_before_ = frame_->canvas_->selfTestImage();
                 postQualityResult();
             }});
        steps_.push_back(
            {"old-format completion cannot clear pending publication", [] {},
             [this] { return qualityEventSettled(); },
             [this] {
                 check("old-format completion leaves visible quality pending",
                       frame_->pending_quality_pages_.count(quality_result_->key) &&
                           !frame_->prepared_page_previews_.count(quality_result_->key) &&
                           sameImage(quality_before_, frame_->canvas_->selfTestImage()));
                 quality_result_ = std::make_shared<TaskPreview>(*quality_result_);
                 quality_result_->format = cached_image_format_preference;
                 quality_result_->source_refreshed = false;
                 postQualityResult();
             }});
        steps_.push_back(
            {"current-quality cache hit updates retained display", [] {},
             [this] { return qualityEventSettled() && !frame_->pending_quality_preview_; },
             [this] {
                 check("current cache hit publishes without another source refresh",
                       !quality_result_->source_refreshed &&
                           !frame_->pending_quality_pages_.count(quality_result_->key) &&
                           frame_->prepared_page_previews_.count(quality_result_->key) &&
                           !sameImage(quality_before_, frame_->canvas_->selfTestImage()));
                 check("current cache-hit pixels replace the retained active preview",
                       frame_->cached_previews_.at(quality_result_->key).bgr.data ==
                           quality_result_->display.bgr.data);
                 frame_->tasks_.clear();
                 quality_result_.reset();
                 quality_channel_.reset();
                 cached_image_format_preference = quality_original_format_;
                 frame_->tasks_.setPaused(false);
                 frame_->refreshPreviewCacheFormat(true);
                 frame_->refreshCropPreview();
             }});
        steps_.push_back({"open selected page before unrelated availability checks", [] {},
                          [this] { return idle(); },
                          [this] {
                              auto state = frame_->document_->state;
                              state.storeDrafts();
                              const auto path = folder_ / "selected-first.dewarper";
                              engine::saveProject(path, state);
                              self_test_hold_source_checks = true;
                              frame_->open(path);
                          }});
        steps_.push_back(
            {"selected page is editable while remaining checks wait", [] {},
             [this] { return !frame_->busy_ && self_test_source_check_waiting; },
             [this] {
                 check("unrelated source checks do not delay selected image or editability",
                       frame_->canvas_->hasImage() && frame_->canEditCorrections() &&
                           frame_->canChangeCropSettings() &&
                           frame_->unchecked_sources_.size() == 2);
                 self_test_hold_source_checks = false;
             }});
        steps_.push_back({"deferred source checks release queued previews", [] {},
                          [this] { return !frame_->source_check_channel_ && idle(); },
                          [this] {
                              check("source availability completes without losing pages",
                                    frame_->unchecked_sources_.empty() &&
                                        frame_->missing_sources_.empty() &&
                                        frame_->document_->state.images.size() == 3);
                          }});
        steps_.push_back({"every menu's items have access keys of their own", [] {},
                          [this] { return idle(); },
                          [this] {
                              checkAccessKeys(frame_->GetMenuBar(), "the project window");
                              if (auto *bar = application().parentFrame()->GetMenuBar())
                                  checkAccessKeys(bar, "the welcome window");
                          }});
        steps_.push_back({"canvas exposes crop handles accessibly", [] {},
                          [this] { return idle(); }, [this] { frame_->beginCropEditing(); }});
        steps_.push_back(
            {"crop accessibility semantics", [] {},
             [this] { return frame_->canvas_->showsCropEditor() && idle(); },
             [this] {
                 const auto items = frame_->canvas_->selfTestAccessibility();
                 check("all eight crop handles have stable names and coordinate values",
                       items->count() == 8 &&
                           items->get(0)->name == wxGetTranslation("Top left crop handle") &&
                           items->get(4)->name == wxGetTranslation("Bottom right crop handle") &&
                           items->get(0)->value.Contains(pageCoordinates()));
                 auto crop_menu = frame_->canvas_->selfTestAccessibleContextMenu(0);
                 check("accessible crop handle shares crop menu without point-edit commands",
                       crop_menu && crop_menu->FindItem(kCustomCrop) &&
                           crop_menu->FindItem(kResetCrop) && !crop_menu->FindItem(wxID_ADD));
                 checkAccessKeys(*crop_menu, "a crop handle's context menu");
                 const auto old = *items->get(0);
                 frame_->finishCropEditing(false);
                 check("removed crop handle cannot perform a stale action",
                       !items->activate(0, old.identity,
                                        dewarper::gui::AccessibleSelection::Replace));
                 frame_->toggleControlEditing();
             }});
        steps_.push_back(
            {"control accessibility semantics", [] {},
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 check("staff points are locked when the window opens, the button offering to "
                       "unlock them",
                       frame_->canvas_->staffPointsLocked() &&
                           frame_->lock_controls_button_->GetLabel() == _("Unlock Staff Points"));
                 unlockStaffPoints();
                 const bool immediately = apply_dewarping_preference.exchange(true);
                 const auto items = frame_->canvas_->selfTestAccessibility();
                 const auto &controls = frame_->controls();
                 check("canvas describes each editable control point",
                       !controls.empty() && items->count() >= controls.size() && items->get(0) &&
                           !items->get(0)->name.empty() &&
                           items->get(0)->value.Contains(pageCoordinates()));
                 auto &image = frame_->document_->state.current();
                 const auto original_document = image.document;
                 const auto original_folds = frame_->page_folds_;
                 image.document = std::make_shared<engine::Document>(*original_document);
                 auto &points = image.document->pages.at(image.page).controls;
                 frame_->canvas_->refreshAccessibility();
                 check("context-menu fixture has two controls", points.size() >= 2);
                 const int corner = points[0].music_corner;
                 points[0].music_corner = -1;
                 frame_->canvas_->refreshAccessibility();
                 const auto plain_name = items->get(0)->name;
                 points[0].music_corner = 7;
                 frame_->canvas_->refreshAccessibility();
                 check("a handle of no known corner is read as a plain point",
                       items->get(0)->name == plain_name);
                 points[0].music_corner = corner;
                 frame_->canvas_->refreshAccessibility();
                 const auto second_position = points[1].position;
                 points[1].position = points[0].position;
                 frame_->canvas_->selectPoint(points[1].id);
                 const auto keyboard_target =
                     frame_->canvas_->selfTestContextControl(wxDefaultPosition);
                 const auto row_bounds = items->get(0)->bounds;
                 const auto clicked_point = frame_->canvas_->ClientToScreen(
                     row_bounds.GetPosition() +
                     wxSize(row_bounds.width / 2, row_bounds.height / 2));
                 check(
                     "keyboard context menu targets selected control despite overlapping mouse hit",
                     keyboard_target == points[1].id &&
                         frame_->canvas_->selfTestContextControl(clicked_point) != keyboard_target);
                 auto selected_menu = frame_->canvas_->selfTestContextMenu(wxDefaultPosition);
                 check("keyboard control context menu reuses existing correction commands",
                       selected_menu->FindItem(points[1].music_corner >= 0 ? kResetCorner
                                                                           : wxID_DELETE));
                 checkAccessKeys(*selected_menu, "a chosen point's context menu");
                 frame_->canvas_->releasePoint();
                 check("keyboard context without selected control does not retarget a mouse hit",
                       !frame_->canvas_->selfTestContextControl(wxDefaultPosition));
                 points[1].position = second_position;
                 const auto retained_control = *items->get(0);
                 points[0].position.x += 1.;
                 frame_->canvas_->refreshAccessibility();
                 frame_->canvas_->setEditingEnabled(false);
                 frame_->canvas_->setEditingEnabled(true);
                 check("ordinary control position updates retain accessibility identity",
                       items->get(0)->identity == retained_control.identity);
                 const auto removed = points.front();
                 points.erase(points.begin());
                 frame_->canvas_->refreshAccessibility();
                 points.insert(points.begin(), removed);
                 frame_->canvas_->refreshAccessibility();
                 check("restoring a deleted control ID does not revive a stale native handle",
                       !items->activate(0, retained_control.identity,
                                        dewarper::gui::AccessibleSelection::Replace));
                 auto folds = std::make_shared<dewarper::gui::PageFoldsView>();
                 folds->document = image.document;
                 folds->page = image.page;
                 folds->controls = {{{0, {10., 10.}}, {1, {11., 20.}}, {2, {12., 30.}}}};
                 frame_->page_folds_ = folds;
                 frame_->canvas_->refreshAccessibility();
                 const auto offset = points.size();
                 const auto fold_position = folds->controls[0][1].second;
                 folds->controls[0][1].second = points[0].position;
                 auto fold_menu = frame_->canvas_->selfTestAccessibleContextMenu(offset + 1);
                 check("accessible fold context retains fold commands under overlapping controls",
                       fold_menu && fold_menu->FindItem(kRemoveFoldPoint) &&
                           fold_menu->FindItem(kStraightenFold) &&
                           !fold_menu->FindItem(kResetCorner));
                 checkAccessKeys(*fold_menu, "a fold point's context menu");
                 folds->controls[0][1].second = fold_position;
                 const auto page = engine::pageCanvas(*image.document, image.page);
                 const auto across = [&](double x, double y) {
                     return page.origin + cv::Point2d(page.size.width * x / page.ppu,
                                                      page.size.height * y / page.yppu);
                 };
                 const auto fold_lines = folds->lines;
                 folds->lines = {{across(.62, .1), across(.62, .9)}};
                 folds->automatic = true;
                 auto line_menu =
                     frame_->canvas_->selfTestContextMenu(frame_->canvas_->ClientToScreen(
                         frame_->canvas_->selfTestOnCanvas(across(.62, .5))));
                 check("a fold line's context menu adds a point to it",
                       line_menu->FindItem(kAddFoldPoint) && line_menu->FindItem(kResetFold));
                 checkAccessKeys(*line_menu, "a fold line's context menu");
                 folds->lines = fold_lines;
                 folds->automatic = false;
                 const auto retained_fold = *items->get(offset + 1);
                 folds->controls[0][1].second.x += 1.;
                 frame_->canvas_->refreshAccessibility();
                 frame_->page_folds_.reset();
                 frame_->canvas_->refreshAccessibility();
                 frame_->page_folds_ = folds;
                 frame_->canvas_->refreshAccessibility();
                 check("fold movement and pending overlay preparation preserve native identity",
                       items->get(offset + 1)->identity == retained_fold.identity);
                 folds->controls[0].erase(folds->controls[0].begin());
                 for (auto &point : folds->controls[0])
                     --point.first;
                 frame_->canvas_->refreshAccessibility();
                 check("deleting an earlier fold point invalidates shifted native handles",
                       !items->activate(offset + 1, retained_fold.identity,
                                        dewarper::gui::AccessibleSelection::Replace));
                 const auto shifted = *items->get(offset);
                 for (auto &point : folds->controls[0])
                     ++point.first;
                 folds->controls[0].insert(folds->controls[0].begin(), {0, {9., 5.}});
                 frame_->canvas_->refreshAccessibility();
                 check("inserting an earlier fold point invalidates reused native indexes",
                       !items->activate(offset, shifted.identity,
                                        dewarper::gui::AccessibleSelection::Replace));
                 image.document = original_document;
                 frame_->page_folds_ = original_folds;
                 frame_->canvas_->refreshAccessibility();
                 const auto first = *items->get(0);
                 choose(2);
                 check("a control from another page cannot be activated",
                       !items->activate(0, first.identity,
                                        dewarper::gui::AccessibleSelection::Replace));
                 auto *host = new wxPanel(frame_);
                 host->Hide();
                 auto *canvas = new ImageCanvas(frame_, host, application().jobs(), gpu_previews);
                 const auto retired = canvas->selfTestAccessibility();
                 delete host;
                 check("destroyed canvas invalidates retained accessibility handles",
                       !retired->get(0) &&
                           !retired->activate(0, first.identity,
                                              dewarper::gui::AccessibleSelection::Replace));
                 apply_dewarping_preference = immediately;
             }});
        steps_.push_back(
            {"escape abandons a fold drag", [this] { frame_->showControlPoints(); },
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 const bool immediately = apply_dewarping_preference.exchange(true);
                 auto &image = frame_->document_->state.current();
                 const auto original_document = image.document;
                 const auto original_folds = frame_->page_folds_;
                 image.document = std::make_shared<engine::Document>(*original_document);
                 image.document->pages.at(image.page).controls.clear();
                 auto folds = std::make_shared<dewarper::gui::PageFoldsView>();
                 folds->document = image.document;
                 folds->page = image.page;
                 folds->controls = {{{0, {20., 30.}}, {1, {24., 90.}}}};
                 frame_->page_folds_ = folds;
                 auto *canvas = frame_->canvas_;
                 canvas->setEditingEnabled(true);
                 canvas->refreshAccessibility();
                 const auto handle = canvas->selfTestAccessibility()->get(0);
                 check("the fold's first point is the canvas's first handle", bool(handle));
                 const wxPoint press = handle->bounds.GetPosition() +
                                       wxSize(handle->bounds.width / 2, handle->bounds.height / 2);
                 const wxPoint release = press + wxSize(40, 0);
                 const auto mouse = [canvas](wxEventType type, wxPoint position) {
                     wxMouseEvent event(type);
                     event.SetPosition(position);
                     event.SetLeftDown(type != wxEVT_LEFT_UP);
                     event.SetEventObject(canvas);
                     canvas->GetEventHandler()->ProcessEvent(event);
                 };
                 mouse(wxEVT_LEFT_DOWN, press);
                 const bool dragging = canvas->hasActiveInteraction();
                 mouse(wxEVT_MOTION, release);
                 wxKeyEvent escape(wxEVT_KEY_DOWN);
                 escape.m_keyCode = WXK_ESCAPE;
                 escape.SetEventObject(canvas);
                 canvas->GetEventHandler()->ProcessEvent(escape);
                 const bool abandoned = !canvas->hasActiveInteraction();
                 bool moved = false;
                 if (abandoned) {
                     mouse(wxEVT_LEFT_UP, release);
                     moved = !frame_->page_edits_.empty();
                 } else if (canvas->HasCapture()) {
                     canvas->ReleaseMouse();
                 }
                 image.document = original_document;
                 frame_->page_folds_ = original_folds;
                 canvas->refreshAccessibility();
                 canvas->Refresh();
                 apply_dewarping_preference = immediately;
                 check("a press on a fold's point drags the fold", dragging);
                 check("Escape abandons a fold drag, whose release moves nothing",
                       abandoned && !moved);
             }});
        steps_.push_back(
            {"what a press on each handle drags", [this] { frame_->showControlPoints(); },
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 const bool immediately = apply_dewarping_preference.exchange(true);
                 auto &image = frame_->document_->state.current();
                 const auto original_document = image.document;
                 image.document = std::make_shared<engine::Document>(*original_document);
                 auto &page = image.document->pages.at(image.page);
                 page.controls.clear();
                 engine::addPerspectiveRectangle(*image.document, image.page);
                 std::array<cv::Point2d, 4> corners;
                 for (const auto &control : page.controls)
                     if (control.music_corner >= 0 && control.music_corner < 4)
                         corners[control.music_corner] = control.position;
                 const auto centre = (corners[0] + corners[2]) * .5;
                 const auto across = corners[1] - corners[0], down = corners[3] - corners[0];
                 const auto point =
                     engine::addControlPoint(*image.document, image.page, centre + down * .2);
                 const auto guide =
                     engine::addGuide(*image.document, image.page, centre - across * .3 - down * .2,
                                      centre + across * .3 - down * .2, 1);
                 unlockStaffPoints();
                 auto *canvas = frame_->canvas_;
                 canvas->setEditingEnabled(true);
                 canvas->refreshAccessibility();
                 const auto handle = [canvas](std::uint64_t id) {
                     return handleOnCanvas(canvas, id);
                 };
                 const auto between = [](wxPoint a, wxPoint b) {
                     return wxPoint((a.x + b.x) / 2, (a.y + b.y) / 2);
                 };
                 const auto mouse = [canvas](wxEventType type, wxPoint position) {
                     canvasMouse(canvas, type, position);
                 };
                 const auto previews = [&](wxPoint press) {
                     mouse(wxEVT_LEFT_DOWN, press);
                     const auto drag = canvas->selfTestDrag();
                     mouse(wxEVT_MOTION, press + wxSize(24, 18));
                     const bool requested = canvas->selfTestLivePreviewRequested();
                     canvasKey(canvas, WXK_ESCAPE);
                     mouse(wxEVT_LEFT_UP, press + wxSize(24, 18));
                     if (canvas->HasCapture())
                         canvas->ReleaseMouse();
                     std::printf("SELF-TEST NOTE: press at %d,%d began %s\n", press.x, press.y,
                                 drag.c_str());
                     return std::make_pair(drag, requested);
                 };
                 std::uint64_t first_corner = 0, second_corner = 0;
                 std::vector<std::uint64_t> guide_points;
                 for (const auto &control : page.controls) {
                     if (control.music_corner == 0)
                         first_corner = control.id;
                     if (control.music_corner == 1)
                         second_corner = control.id;
                     if (control.guide_id == guide)
                         guide_points.push_back(control.id);
                 }
                 const auto corner = previews(handle(first_corner));
                 const auto side = previews(between(handle(first_corner), handle(second_corner)));
                 const auto whole_guide =
                     previews(guide_points.size() >= 2 ? between(handle(guide_points.front()),
                                                                 handle(guide_points.back()))
                                                       : wxPoint(-1, -1));
                 const auto ordinary = previews(handle(point));
                 const bool edited = !frame_->page_edits_.empty();
                 apply_dewarping_preference = immediately;
                 image.document = original_document;
                 canvas->refreshAccessibility();
                 canvas->Refresh();
                 const auto dragging = [](std::uint64_t id) {
                     return "point " + std::to_string(id);
                 };
                 check("a press on a perspective corner drags it, the page still",
                       corner.first == dragging(first_corner) && !corner.second);
                 check("a press on a rectangle side drags the side, the page still",
                       side.first == "side" && !side.second);
                 check("a press on a straight guide's line drags the guide, the page still",
                       whole_guide.first == "guide" && !whole_guide.second);
                 check("a press on an ordinary point drags it, the page still",
                       ordinary.first == dragging(point) && !ordinary.second);
                 check("abandoned drags apply nothing", !edited);
             }});
        steps_.push_back(
            {"every guide's context menu deletes it", [this] { frame_->showControlPoints(); },
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 const bool immediately = apply_dewarping_preference.exchange(true);
                 auto &image = frame_->document_->state.current();
                 const auto original_document = image.document;
                 image.document = std::make_shared<engine::Document>(*original_document);
                 auto &page = image.document->pages.at(image.page);
                 page.controls.clear();
                 engine::addPerspectiveRectangle(*image.document, image.page);
                 std::array<cv::Point2d, 4> corners;
                 for (const auto &control : page.controls)
                     if (control.music_corner >= 0 && control.music_corner < 4)
                         corners[control.music_corner] = control.position;
                 const auto centre = (corners[0] + corners[2]) * .5;
                 const auto across = corners[1] - corners[0], down = corners[3] - corners[0];
                 const auto straight =
                     engine::addGuide(*image.document, image.page, centre - across * .3 - down * .2,
                                      centre + across * .3 - down * .2, 1);
                 std::uint64_t id = 0;
                 int observed = 0;
                 for (const auto &control : page.controls) {
                     id = std::max(id, control.id + 1);
                     observed = std::max(observed, control.guide_id + 1);
                 }
                 std::vector<std::uint64_t> observations;
                 for (const double x : {-.3, 0., .3}) {
                     engine::ControlPoint control;
                     control.id = id++;
                     control.anchor = control.position = centre + across * x + down * .2;
                     control.guide_id = observed;
                     control.guide_axis = 1;
                     page.controls.push_back(control);
                     observations.push_back(control.id);
                 }
                 std::vector<std::uint64_t> straight_points;
                 for (const auto &control : page.controls)
                     if (control.guide_id == straight)
                         straight_points.push_back(control.id);
                 auto *canvas = frame_->canvas_;
                 canvas->setEditingEnabled(true);
                 canvas->refreshAccessibility();
                 canvas->Refresh();
                 const auto between = [](wxPoint a, wxPoint b) {
                     return wxPoint((a.x + b.x) / 2, (a.y + b.y) / 2);
                 };
                 const auto deletes = [this, canvas](wxPoint at) {
                     const auto menu = canvas->selfTestContextMenu(canvas->ClientToScreen(at));
                     checkAccessKeys(*menu, "a guide's context menu");
                     const auto *item = menu->FindItem(wxID_REMOVE);
                     return item &&
                            item->GetItemLabelText() == wxStripMenuCodes(_("Delete G&uide"));
                 };
                 check("the page has a straight guide of two points", straight_points.size() == 2);
                 const auto straight_line = between(handleOnCanvas(canvas, straight_points[0]),
                                                    handleOnCanvas(canvas, straight_points[1]));
                 const auto observed_line = between(handleOnCanvas(canvas, observations[0]),
                                                    handleOnCanvas(canvas, observations[1]));
                 const bool straight_point = deletes(handleOnCanvas(canvas, straight_points[0]));
                 const bool straight_by_line = deletes(straight_line);
                 const bool observed_point = deletes(handleOnCanvas(canvas, observations[2]));
                 const bool observed_by_line = deletes(observed_line);
                 image.document = original_document;
                 canvas->refreshAccessibility();
                 canvas->Refresh();
                 apply_dewarping_preference = immediately;
                 check("a straight guide's point offers Delete Guide", straight_point);
                 check("a straight guide's line offers Delete Guide", straight_by_line);
                 check("a point of a line of observations offers Delete Guide", observed_point);
                 check("a line of observations offers Delete Guide", observed_by_line);
             }});
        steps_.push_back(
            {"delete during a drag lets the mouse go", [this] { frame_->showControlPoints(); },
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 const bool immediately = apply_dewarping_preference.exchange(true);
                 auto &image = frame_->document_->state.current();
                 const auto original_document = image.document;
                 image.document = std::make_shared<engine::Document>(*original_document);
                 auto &page = image.document->pages.at(image.page);
                 page.controls.clear();
                 engine::addPerspectiveRectangle(*image.document, image.page);
                 std::uint64_t corner = 0;
                 for (const auto &control : page.controls)
                     if (control.music_corner == 0)
                         corner = control.id;
                 auto *canvas = frame_->canvas_;
                 canvas->setEditingEnabled(true);
                 canvas->refreshAccessibility();
                 const auto press = handleOnCanvas(canvas, corner);
                 canvasMouse(canvas, wxEVT_LEFT_DOWN, press);
                 const auto drag = canvas->selfTestDrag();
                 canvasMouse(canvas, wxEVT_MOTION, press + wxSize(24, 18));
                 canvasKey(canvas, WXK_DELETE);
                 canvasMouse(canvas, wxEVT_LEFT_UP, press + wxSize(24, 18));
                 const bool held = canvas->HasCapture();
                 if (held)
                     canvas->ReleaseMouse();
                 image.document = original_document;
                 canvas->refreshAccessibility();
                 canvas->Refresh();
                 apply_dewarping_preference = immediately;
                 check("the corner's drag began", drag == "point " + std::to_string(corner));
                 check("Delete during a drag lets the mouse go",
                       !held && !canvas->hasActiveInteraction());
             }});
        steps_.push_back({"a change of appearance draws the picture again",
                          [this] { frame_->showControlPoints(); },
                          [this] { return frame_->canvas_->hasImage() && idle(); },
                          [this] {
                              auto *canvas = frame_->canvas_;
                              canvas->selfTestDrawOffscreen();
                              const bool kept = canvas->selfTestZoomedKept();
                              const auto *picture = canvas->selfTestZoomedId();
                              wxSysColourChangedEvent event;
                              event.SetEventObject(frame_);
                              frame_->GetEventHandler()->ProcessEvent(event);
                              wxSysColourChangedEvent to_canvas;
                              to_canvas.SetEventObject(canvas);
                              canvas->GetEventHandler()->ProcessEvent(to_canvas);
                              check("the zoomed picture is kept for drawing", kept);
                              check("a change of appearance lets the zoomed picture go",
                                    canvas->selfTestZoomedId() != picture);
                          }});
        steps_.push_back(
            {"preview hints before the status bar has a height",
             [this] { frame_->showControlPoints(); },
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 const std::array<wxButton *, 5> buttons{
                     frame_->reset_controls_button_, frame_->clear_controls_button_,
                     frame_->lock_controls_button_, frame_->reset_rectangle_button_,
                     frame_->clear_rectangle_button_};
                 const auto lock_size = frame_->lock_controls_button_->GetMinSize();
                 const int width = frame_->canvas_hints_->GetClientSize().x;
                 for (auto *button : buttons)
                     button->SetMinSize(wxSize(width / 2, -1));
                 const int status_height = std::exchange(frame_->canvas_hints_height_, 0);
                 const int row = frame_->canvas_hints_row_height_;
                 frame_->layoutCanvasHints();
                 const int rows_height = frame_->canvas_hints_->GetMinSize().y;
                 frame_->layoutCanvasHints();
                 check("hints take five rows of their own height until the status bar has one",
                       row > 0 && rows_height == 5 * row &&
                           frame_->canvas_hints_->GetMinSize().y == rows_height &&
                           frame_->canvas_->view()->GetSize().y > 0);
                 frame_->canvas_hints_height_ = status_height;
                 for (auto *button : buttons)
                     button->SetMinSize(wxDefaultSize);
                 frame_->lock_controls_button_->SetMinSize(lock_size);
                 frame_->layoutCanvasHints();
                 const int restored = frame_->canvas_hints_->GetMinSize().y;
                 frame_->layoutCanvasHints();
                 check("hints take rows of the status bar's height again",
                       restored % (status_height > 0 ? status_height : row) == 0 &&
                           frame_->canvas_hints_->GetMinSize().y == restored);
             }});
        for (const int width : {1280, 1440}) {
            const auto name = "the buttons under the preview at " + std::to_string(width) + " wide";
            steps_.push_back(
                {name,
                 [this, width] {
                     if (bar_window_.x <= 0)
                         bar_window_ = frame_->GetSize();
                     frame_->showControlPoints();
                     const auto window = dipSize(frame_, width, width == 1280 ? 880 : 900);
                     frame_->SetMaxSize(window);
                     frame_->SetSize(window);
                     frame_->Layout();
                 },
                 [this] {
                     return std::chrono::steady_clock::now() - *started_ >
                                std::chrono::milliseconds(400) &&
                            frame_->canvas_->showsControlPointPreview() && idle();
                 },
                 [this, name, width] {
                     frame_->layoutCanvasHints();
                     auto *bar = frame_->canvas_hints_;
                     const int room = bar->GetClientSize().x;
                     const int padding = dipPixels(frame_, 8);
                     const int row = frame_->canvas_hints_height_ > 0
                                         ? frame_->canvas_hints_height_
                                         : frame_->canvas_hints_row_height_;
                     const auto slot = [padding](wxButton *button) {
                         return button->GetBestSize().x + padding;
                     };
                     const std::array<wxButton *, 5> buttons{
                         frame_->reset_controls_button_, frame_->clear_controls_button_,
                         frame_->lock_controls_button_, frame_->reset_rectangle_button_,
                         frame_->clear_rectangle_button_};
                     int all = 0;
                     for (auto *button : buttons)
                         all += slot(button);
                     const int rows = bar->GetMinSize().y / std::max(1, row);
                     const int window = frame_->GetSize().x;
                     std::printf("SELF-TEST NOTE: %d wide: the window %d wide, the bar %d wide, "
                                 "the buttons %d, %d, %d, %d, %d with padding (%d in all); "
                                 "%d row(s), %d high\n",
                                 width, window, room, slot(buttons[0]), slot(buttons[1]),
                                 slot(buttons[2]), slot(buttons[3]), slot(buttons[4]), all, rows,
                                 bar->GetMinSize().y);
                     check(name + ": the window as wide as asked",
                           window == dipPixels(frame_, width));
                     check(name + ": one row when they fit, more only when they don't",
                           (all <= room) == (rows == 1) &&
                               std::all_of(buttons.begin(), buttons.end(),
                                           [](wxButton *button) { return button->IsShown(); }));
                     if (width == 1440) {
                         frame_->SetMaxSize(wxDefaultSize);
                         frame_->SetSize(bar_window_);
                         frame_->Layout();
                     }
                 }});
        }
        steps_.push_back({"staff-point lock: the page", [] {}, [this] { return idle(); },
                          [this] {
                              auto page = markedPage("staff-lock.png");
                              std::array<cv::Point2d, 4> corners;
                              for (const auto &control : page->pages[0].controls)
                                  if (control.music_corner >= 0 && control.music_corner < 4)
                                      corners[control.music_corner] = control.position;
                              sl_on_side_ = engine::addControlPoint(
                                  *page, 0, corners[0] + (corners[1] - corners[0]) * .4);
                              for (auto &control : page->pages[0].controls)
                                  if (control.id == sl_on_side_)
                                      control.edited = false;
                              sl_free_ = 0;
                              for (const auto &control : page->pages[0].controls)
                                  if (staffPoint(control) && control.id != sl_on_side_)
                                      sl_free_ = control.id;
                              beginProject({page});
                              choose(0);
                              frame_->showControlPoints();
                          }});
        steps_.push_back(
            {"staff-point lock: the button and the menu item toggle it", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 auto *button = frame_->lock_controls_button_;
                 canvas->fitToWindow();
                 check("staff-point lock: the page has a staff point on the rectangle's side and "
                       "another inside",
                       sl_free_ && controlWhere([this](const auto &control) {
                           return control.id == sl_on_side_ && staffPoint(control);
                       }));
                 const auto checked = [this] {
                     wxUpdateUIEvent update(kMenuLockStaffPoints);
                     frame_->ProcessWindowEvent(update);
                     return update.GetChecked();
                 };
                 const auto press = [](wxButton *target) {
                     wxCommandEvent click(wxEVT_BUTTON, target->GetId());
                     click.SetEventObject(target);
                     target->GetEventHandler()->ProcessEvent(click);
                 };
                 if (!canvas->staffPointsLocked())
                     press(button);
                 const auto free_point = controlWhere([this](const auto &control) {
                                             return control.id == sl_free_;
                                         })->position;
                 const auto [paper, locked_look] = canvas->selfTestHandleLook(free_point);
                 const auto *item = frame_->GetMenuBar()->FindItem(kMenuLockStaffPoints);
                 check("staff-point lock: locked, the button reads Unlock Staff Points and the "
                       "menu item Lock Staff Points is checked",
                       canvas->staffPointsLocked() &&
                           button->GetLabel() == _("Unlock Staff Points") &&
                           !button->GetToolTipText().empty() && item && item->IsCheckable() &&
                           item->GetItemLabelText() == wxStripMenuCodes(_("Loc&k Staff Points")) &&
                           checked());
                 const auto overflow = frame_->canvasCorrectionsMenu();
                 const auto *after_delete_all =
                     overflow->GetMenuItemCount() == 5 ? overflow->FindItemByPosition(2) : nullptr;
                 check("staff-point lock: the overflow menu has the toggle after Delete All Staff "
                       "Points",
                       after_delete_all && after_delete_all->GetId() == button->GetId() &&
                           after_delete_all->GetItemLabel() == button->GetLabel() &&
                           overflow->FindItemByPosition(1)->GetId() ==
                               frame_->clear_controls_button_->GetId());
                 const auto tip = button->GetToolTipText();
                 press(button);
                 check("staff-point lock: the button unlocks them, then reads Lock Staff Points",
                       !canvas->staffPointsLocked() &&
                           button->GetLabel() == _("Lock Staff Points") &&
                           button->GetToolTipText() != tip && !checked());
                 const auto unlocked_look = canvas->selfTestHandleLook(free_point).second;
                 const auto grey = [](const wxColour &colour) {
                     return std::max({colour.Red(), colour.Green(), colour.Blue()}) -
                                std::min({colour.Red(), colour.Green(), colour.Blue()}) <
                            24;
                 };
                 std::printf(
                     "SELF-TEST NOTE: a staff point drawn over %s: %s locked, %s unlocked\n",
                     paper.GetAsString(wxC2S_HTML_SYNTAX).utf8_str().data(),
                     locked_look.GetAsString(wxC2S_HTML_SYNTAX).utf8_str().data(),
                     unlocked_look.GetAsString(wxC2S_HTML_SYNTAX).utf8_str().data());
                 check("staff-point lock: a locked staff point is filled as an unlocked one, only "
                       "dimmed to the secondary colour",
                       unlocked_look == wxColour(0, 124, 166) && locked_look != paper &&
                           locked_look != unlocked_look && grey(locked_look));
                 wxCommandEvent from_menu(wxEVT_MENU, kMenuLockStaffPoints);
                 from_menu.SetEventObject(frame_);
                 frame_->ProcessWindowEvent(from_menu);
                 check("staff-point lock: the menu item locks them again",
                       canvas->staffPointsLocked() &&
                           button->GetLabel() == _("Unlock Staff Points") && checked());
                 wxCommandEvent from_overflow(wxEVT_MENU, button->GetId());
                 frame_->canvasCorrectionsMenu()->ProcessEvent(from_overflow);
                 check("staff-point lock: the overflow menu's item unlocks them",
                       !canvas->staffPointsLocked());
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 canvas->selfTestSelectIn(msAround({sl_free_}), false);
                 canvas->selfTestSelectIn(msAround({corner->id}), true);
                 check("staff-point lock: unlocked, a rectangle chooses a staff point and a corner",
                       msChosen() == std::set<std::uint64_t>{sl_free_, corner->id});
                 press(button);
                 check("staff-point lock: locking lets the chosen staff points go, not the corner",
                       canvas->staffPointsLocked() &&
                           msChosen() == std::set<std::uint64_t>{corner->id} &&
                           canvas->chosenPoint() && canvas->chosenPoint()->id == corner->id);
                 canvasKey(canvas, WXK_ESCAPE);
                 check("staff-point lock: Escape lets the corner go", msChosen().empty());
             }});
        steps_.push_back(
            {"staff-point lock: locked staff points take no choice, move or addition", [] {},
             [this] { return idle() && !changing(); },
             [this] {
                 auto *canvas = frame_->canvas_;
                 const auto count = frame_->controls().size();
                 const auto untouched = [this, count] {
                     return frame_->page_edits_.empty() && !changing() &&
                            frame_->controls().size() == count;
                 };
                 const auto free = handleOnCanvas(canvas, sl_free_);
                 const auto click = [canvas](wxPoint at, bool command) {
                     for (const auto type : {wxEVT_LEFT_DOWN, wxEVT_LEFT_UP}) {
                         wxMouseEvent event(type);
                         event.SetPosition(at);
                         event.SetLeftDown(type == wxEVT_LEFT_DOWN);
                         event.SetControlDown(command);
                         event.SetEventObject(canvas);
                         canvas->GetEventHandler()->ProcessEvent(event);
                     }
                 };
                 canvasMouse(canvas, wxEVT_LEFT_DOWN, free);
                 const auto drag = canvas->selfTestDrag();
                 canvasMouse(canvas, wxEVT_MOTION, free + wxSize(30, 20));
                 canvasMouse(canvas, wxEVT_LEFT_UP, free + wxSize(30, 20));
                 check("staff-point lock: a drag from a locked staff point pans",
                       drag == "pan" && msChosen().empty() && untouched());
                 const auto at = handleOnCanvas(canvas, sl_free_);
                 click(at, false);
                 click(at, true);
                 check("staff-point lock: a click or Command-click takes no locked staff point",
                       msChosen().empty());
                 canvas->selfTestSelectIn(msAround({sl_free_, sl_on_side_}), false);
                 check("staff-point lock: a rectangle takes no locked staff point",
                       msChosen().empty());
                 std::set<std::uint64_t> tabbed;
                 for (std::size_t i = 0; i <= count; ++i) {
                     canvasKey(canvas, WXK_TAB);
                     if (const auto chosen = canvas->chosenPoint())
                         tabbed.insert(chosen->id);
                 }
                 std::set<std::uint64_t> others;
                 for (const auto &control : frame_->controls())
                     if (!staffPoint(control))
                         others.insert(control.id);
                 check("staff-point lock: Tab goes through the corners and guide points alone",
                       !others.empty() && tabbed == others);
                 canvas->selectAllPoints();
                 check("staff-point lock: Select All chooses the corners and guide points alone",
                       msChosen() == others);
                 canvasKey(canvas, WXK_ESCAPE);
                 for (const int key : {WXK_LEFT, WXK_UP, WXK_DELETE})
                     canvasKey(canvas, key);
                 const auto items = canvas->selfTestAccessibility();
                 std::optional<dewarper::gui::AccessibleItem> staff, corner;
                 const auto suffix = [](std::uint64_t id) {
                     return wxString::Format("/control/%llu", static_cast<unsigned long long>(id));
                 };
                 const auto corner_id = controlWhere([](const auto &control) {
                                            return control.music_corner == 0;
                                        })->id;
                 std::size_t staff_index = 0, corner_index = 0;
                 for (std::size_t i = 0; i < items->count(); ++i)
                     if (const auto item = items->get(i)) {
                         if (item->identity.EndsWith(suffix(sl_free_))) {
                             staff = item;
                             staff_index = i;
                         } else if (item->identity.EndsWith(suffix(corner_id))) {
                             corner = item;
                             corner_index = i;
                         }
                     }
                 check("staff-point lock: screen readers see a locked staff point, unavailable, "
                       "and a corner available",
                       staff && !staff->enabled && corner && corner->enabled);
                 check("staff-point lock: a screen reader can choose a corner but no locked "
                       "staff point",
                       !items->activate(staff_index, staff->identity,
                                        dewarper::gui::AccessibleSelection::Replace) &&
                           msChosen().empty() &&
                           items->activate(corner_index, corner->identity,
                                           dewarper::gui::AccessibleSelection::Replace) &&
                           msChosen() == std::set<std::uint64_t>{corner_id});
                 canvasKey(canvas, WXK_ESCAPE);
                 check("staff-point lock: no key moved or deleted anything", untouched());
                 const auto screen = canvas->ClientToScreen(at);
                 const auto menu = canvas->selfTestContextMenu(screen);
                 checkAccessKeys(*menu, "the page's context menu");
                 const auto *add = menu->FindItem(wxID_ADD);
                 check("staff-point lock: a locked staff point's context menu is the page's, with "
                       "Add Staff Point grayed out",
                       !canvas->selfTestContextControl(screen) && !menu->FindItem(wxID_DELETE) &&
                           add && !add->IsEnabled());
                 canvasMouse(canvas, wxEVT_LEFT_DCLICK, at + wxSize(30, 0));
                 check("staff-point lock: a double-click adds no staff point", untouched());
                 wxUpdateUIEvent update(kMenuAddControlPoint);
                 frame_->ProcessWindowEvent(update);
                 wxCommandEvent add_point(wxEVT_MENU, kMenuAddControlPoint);
                 add_point.SetEventObject(frame_);
                 frame_->ProcessWindowEvent(add_point);
                 frame_->addPoint(frame_->canvas_->commandPosition().value_or(cv::Point2d()));
                 check("staff-point lock: Add Staff Point is grayed out and adds nothing",
                       !update.GetEnabled() && untouched());
                 const auto on_side = handleOnCanvas(canvas, sl_on_side_);
                 unlockStaffPoints();
                 canvasMouse(canvas, wxEVT_LEFT_DOWN, on_side);
                 const auto unlocked = canvas->selfTestDrag();
                 canvasMouse(canvas, wxEVT_LEFT_UP, on_side);
                 frame_->toggleStaffPointsLock();
                 check("staff-point lock: unlocked, a press on the staff point on the "
                       "rectangle's side takes the point",
                       unlocked == "point " + std::to_string(sl_on_side_) &&
                           canvas->staffPointsLocked() && msChosen().empty());
                 canvasMouse(canvas, wxEVT_LEFT_DOWN, on_side);
                 const auto locked = canvas->selfTestDrag();
                 canvasMouse(canvas, wxEVT_MOTION, on_side + wxSize(4, 14));
                 canvasMouse(canvas, wxEVT_MOTION, on_side + wxSize(8, 28));
                 canvasMouse(canvas, wxEVT_LEFT_UP, on_side + wxSize(8, 28));
                 check("staff-point lock: locked, a drag from the staff point on the rectangle's "
                       "side bends the side",
                       locked == "side" && changing());
             }});
        steps_.push_back(
            {"staff-point lock: the side bent over the locked point", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 const auto staff = controlWhere(
                     [this](const auto &control) { return control.id == sl_on_side_; });
                 check("staff-point lock: the drag added a rectangle correction point, the staff "
                       "point under it left as it was",
                       sidePointAdded() && staff && staffPoint(*staff) && !staff->edited &&
                           frame_->history_.undoAction() == _("Bend Side"));
             }});
        buildRectangleSideSteps();
        steps_.push_back({"held changes: the pages", [] {}, [this] { return idle(); },
                          [this] {
                              check("held changes: Apply control point changes immediately is off "
                                    "by default",
                                    !apply_dewarping_preference &&
                                        !wxConfigBase::Get()->ReadBool(kApplyDewarpingKey, false));
                              beginProject({markedPage("held-a.png"), markedPage("held-b.png")});
                              choose(0);
                              frame_->showControlPoints();
                          }});
        steps_.push_back(
            {"held changes: a corner moved", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 canvas->fitToWindow();
                 check("held changes: no Apply Changes while the picture shows the page",
                       !applyShown(canvas) && !applyEnabled());
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 held_id_ = corner->id;
                 holdDrop(handleOnCanvas(canvas, corner->id), wxSize(40, 30));
                 check("held changes: a corner's drop is applied to the page", changing());
             }});
        steps_.push_back(
            {"held changes: the corner moved, the picture still", [] {},
             [this] { return heldReady(); },
             [this] {
                 checkHeld("a corner moved");
                 checkNear("held changes: the moved corner stays where it was dropped",
                           handleInView(held_id_), held_drop_);
                 const auto &image = frame_->document_->state.current();
                 const auto path = folder_ / "held.dewarper";
                 frame_->save(path);
                 dewarper::gui::ProjectWriter::waitForAll();
                 const auto saved = engine::loadProject(path);
                 check("held changes: the page has the corner's correction, saved too",
                       engine::musicCornerCorrected(*image.document, image.page, 0) &&
                           !engine::musicCornerCorrected(*held_picture_, image.page, 0) &&
                           engine::musicCornerCorrected(*saved.images.at(0).document, 0, 0));
                 auto *canvas = frame_->canvas_;
                 auto *button = canvas->selfTestApplyButton();
                 const auto view = canvas->selfTestViewportSize();
                 const auto end =
                     canvas->selfTestViewportPoint(onCanvas(canvas, button).GetBottomRight());
                 const int reach = dipPixels(canvas, 40);
                 check("held changes: Apply Changes floats at the preview's bottom right",
                       end.x <= view.x && end.y <= view.y && view.x - end.x < reach &&
                           view.y - end.y < reach);
                 frame_->image_list_->SetFocus();
                 canvas->SetFocus();
                 check("held changes: the preview takes the keyboard itself, not Apply Changes",
                       wxWindow::FindFocus() != button);
                 check("held changes: a screen reader reaches Apply Changes from the preview",
                       reachable(canvas, _("Apply Changes")));
                 const std::unique_ptr<wxAcceleratorEntry> apply{
                     frame_->GetMenuBar()->FindItem(kMenuApplyChanges)->GetAccel()};
                 check("held changes: Apply Changes has its shortcut, Cmd-Shift-Return on the Mac, "
                       "Ctrl+Shift+Enter elsewhere, enabled with the button",
                       apply && apply->GetFlags() == (wxACCEL_CTRL | wxACCEL_SHIFT) &&
                           apply->GetKeyCode() == WXK_RETURN && applyEnabled());
                 const auto first =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 const auto second =
                     controlWhere([](const auto &control) { return control.music_corner == 1; });
                 holdDrop(
                     between(handleOnCanvas(canvas, first->id), handleOnCanvas(canvas, second->id)),
                     wxSize(10, 30));
                 check("held changes: a rectangle side's drop is applied to the page", changing());
             }});
        steps_.push_back(
            {"held changes: a refinement point added, the picture still", [] {},
             [this] { return heldReady(); },
             [this] {
                 checkHeld("a refinement point added");
                 const auto added = sidePointAdded();
                 check("held changes: the side has a point added", bool(added));
                 checkNear("held changes: the side's point stays where it was dropped",
                           handleInView(added->id), held_drop_);
                 auto *canvas = frame_->canvas_;
                 const auto first =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 const auto second =
                     controlWhere([](const auto &control) { return control.music_corner == 1; });
                 check("held changes: the side's point is purple",
                       canvas->selfTestHandleLook(added->position).second ==
                           wxColour(175, 82, 222));
                 const auto straight =
                     canvas->selfTestHandleLook((first->position + second->position) * .5);
                 check("held changes: the rectangle has no straight line beside its bent side",
                       straight.first == straight.second);
                 const auto bent = canvas->selfTestOnCanvas(
                     first->position + (added->position - first->position) * .5);
                 checkNothingLeft("held changes: a bent side", bent);
                 checkNothingLeft("held changes: a bent side's corner",
                                  handleOnCanvas(canvas, first->id));
                 canvasMouse(canvas, wxEVT_LEFT_DOWN, bent);
                 const auto grabbed = canvas->selfTestDrag();
                 canvasKey(canvas, WXK_ESCAPE);
                 std::printf("SELF-TEST NOTE: the bent side's line grabs %s\n", grabbed.c_str());
                 check("held changes: the bent side's line is the rectangle's, not a guide's",
                       grabbed.rfind("side", 0) == 0);
                 unlockStaffPoints();
                 const auto point = controlWhere([](const auto &control) {
                     return control.edited && control.guide_id < 0 && control.music_corner < 0;
                 });
                 held_id_ = point->id;
                 holdDrop(handleOnCanvas(frame_->canvas_, point->id), wxSize(30, 20));
                 check("held changes: a staff point's drop is applied to the page", changing());
             }});
        steps_.push_back(
            {"held changes: a staff point moved, the picture still", [] {},
             [this] { return heldReady(); },
             [this] {
                 checkHeld("a staff point moved");
                 checkNear("held changes: the staff point stays where it was dropped",
                           handleInView(held_id_), held_drop_);
                 auto *canvas = frame_->canvas_;
                 const auto corner = [this](int which) {
                     return controlWhere([which](const auto &control) {
                                return control.music_corner == which;
                            })
                         ->position;
                 };
                 const auto origin = corner(0);
                 const auto at = canvas->selfTestOnCanvas(origin + (corner(1) - origin) * .25 +
                                                          (corner(3) - origin) * .45);
                 held_guide_ = canvas->guideThrough(canvas->selfTestPageAt(at), true);
                 kept_ids_.clear();
                 for (const auto &control : frame_->controls())
                     kept_ids_.insert(control.id);
                 const auto menu = canvas->selfTestContextMenu(canvas->ClientToScreen(at));
                 check("held changes: the page's context menu adds a horizontal guide",
                       menu->FindItem(kAddHorizontalGuide) != nullptr);
                 wxCommandEvent add(wxEVT_MENU, kAddHorizontalGuide);
                 add.SetEventObject(menu.get());
                 menu->ProcessEvent(add);
                 check("held changes: a guide added is applied to the page", changing());
             }});
        steps_.push_back(
            {"held changes: a guide added, the picture still", [] {},
             [this] { return heldReady(); },
             [this] {
                 checkHeld("a guide added");
                 auto *canvas = frame_->canvas_;
                 const auto from = canvas->selfTestInView(held_guide_.from),
                            to = canvas->selfTestInView(held_guide_.to);
                 std::size_t points = 0;
                 double farthest = 0.;
                 for (const auto &control : frame_->controls())
                     if (!kept_ids_.count(control.id)) {
                         ++points;
                         const auto shown = canvas->selfTestInView(control.position);
                         farthest = std::max(farthest, distanceToSegment(shown, from, to));
                     }
                 std::printf("SELF-TEST NOTE: the guide added has %zu points, %.1f px at most "
                             "from where it was drawn\n",
                             points, farthest);
                 check("held changes: the guide's points stay where it was drawn",
                       points >= 2 && farthest <= 3.);
                 const auto corner = [this](int which) {
                     return controlWhere([which](const auto &control) {
                                return control.music_corner == which;
                            })
                         ->position;
                 };
                 const auto origin = corner(0);
                 held_fold_ = origin + (corner(1) - origin) * .75 + (corner(3) - origin) * .5;
                 const auto &image = frame_->document_->state.current();
                 held_folds_ = engine::pageFolds(*image.document, image.page).size();
                 frame_->addPageFold(held_fold_);
                 check("held changes: a page fold added is applied to the page", changing());
             }});
        steps_.push_back(
            {"held changes: a page fold added, the picture still", [] {},
             [this] {
                 return heldReady() && frame_->pageFolds() &&
                        frame_->pageFolds()->lines.size() == held_folds_ + 1;
             },
             [this] {
                 checkHeld("a page fold added");
                 auto *canvas = frame_->canvas_;
                 const auto at = canvas->selfTestInView(held_fold_);
                 const auto &line = frame_->pageFolds()->lines.back();
                 double nearest = std::numeric_limits<double>::infinity();
                 for (std::size_t i = 1; i < line.size(); ++i)
                     nearest = std::min(nearest,
                                        distanceToSegment(at, canvas->selfTestInView(line[i - 1]),
                                                          canvas->selfTestInView(line[i])));
                 std::printf("SELF-TEST NOTE: the fold added passes %.1f px from where it was "
                             "asked for\n",
                             nearest);
                 check("held changes: the fold added shows where it was asked for", nearest <= 3.);
                 const auto middle = canvas->selfTestOnCanvas(held_fold_);
                 holdDrop(middle, wxSize(40, 0));
                 check("held changes: a page fold's drop is applied to the page", changing());
             }});
        steps_.push_back(
            {"held changes: the page fold moved, the picture still", [] {},
             [this] {
                 return heldReady() && frame_->pageFolds() &&
                        frame_->pageFolds()->lines.size() == held_folds_ + 1 &&
                        frame_->pageFolds()->document.lock() ==
                            frame_->document_->state.current().document;
             },
             [this] {
                 checkHeld("a page fold moved");
                 auto *canvas = frame_->canvas_;
                 const auto &line = frame_->pageFolds()->lines.back();
                 double nearest = std::numeric_limits<double>::infinity();
                 for (std::size_t i = 1; i < line.size(); ++i)
                     nearest = std::min(
                         nearest, distanceToSegment(held_drop_, canvas->selfTestInView(line[i - 1]),
                                                    canvas->selfTestInView(line[i])));
                 std::printf("SELF-TEST NOTE: the fold moved passes %.1f px from its drop\n",
                             nearest);
                 check("held changes: the fold moved shows where it was dropped", nearest <= 3.);
                 held_document_ = frame_->document_->state.current().document;
                 auto *button = canvas->selfTestApplyButton();
                 wxCommandEvent click(wxEVT_BUTTON, button->GetId());
                 click.SetEventObject(button);
                 button->GetEventHandler()->ProcessEvent(click);
                 check("held changes: Apply Changes corrects the picture anew", changing());
             }});
        steps_.push_back(
            {"held changes: applied", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 const auto &image = frame_->document_->state.current();
                 check("held changes: applied, the picture shows the page, without the button",
                       image.document == held_document_ &&
                           canvas->shownDocument() == image.document &&
                           !sameImage(held_pixels_, canvas->selfTestImage()) &&
                           !applyShown(canvas) && !applyEnabled() &&
                           &frame_->controls() == &image.document->pages[image.page].controls);
#ifdef __WXOSX__
                 check("held changes: a screen reader no longer finds Apply Changes once applied",
                       !reachable(canvas, _("Apply Changes")));
#endif
                 holdDrop(handleOnCanvas(canvas, held_id_), wxSize(-20, 15));
                 check("held changes: another staff point's drop is applied", changing());
             }});
        steps_.push_back({"held changes: Return to Preview", [] {}, [this] { return heldReady(); },
                          [this] {
                              checkHeld("a staff point moved again");
                              frame_->toggleControlEditing();
                          }});
        steps_.push_back({"held changes: Return to Preview shows the page", [] {},
                          [this] {
                              return !frame_->editing_control_points_ && idle() && !changing() &&
                                     frame_->canvas_->shownDocument() ==
                                         frame_->document_->state.current().document;
                          },
                          [this] {
                              check("held changes: Return to Preview shows the changes",
                                    !applyShown(frame_->canvas_));
                              frame_->showControlPoints();
                          }});
        steps_.push_back(
            {"held changes: editing again", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 check("held changes: editing again shows the page as it is",
                       canvas->shownDocument() == frame_->document_->state.current().document &&
                           !applyShown(canvas));
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 holdDrop(handleOnCanvas(canvas, corner->id), wxSize(-15, -10));
                 check("held changes: a corner's drop is applied again", changing());
             }});
        steps_.push_back({"held changes: another image", [] {}, [this] { return heldReady(); },
                          [this] {
                              checkHeld("a corner moved again");
                              choose(1);
                          }});
        steps_.push_back({"held changes: back again", [] {},
                          [this] {
                              return frame_->displayed_page_ ==
                                         previewKey(frame_->document_->state.images.at(1)) &&
                                     frame_->canvas_->showsControlPointPreview() && idle() &&
                                     !changing();
                          },
                          [this] { choose(0); }});
        steps_.push_back(
            {"held changes: the image shown again", [] {},
             [this] {
                 return frame_->displayed_page_ ==
                            previewKey(frame_->document_->state.images.at(0)) &&
                        frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 check("held changes: another image and back show the changes",
                       canvas->shownDocument() == frame_->document_->state.current().document &&
                           !applyShown(canvas));
                 holdDrop(handleOnCanvas(canvas, held_id_), wxSize(25, -10));
                 check("held changes: a staff point's drop is applied again", changing());
             }});
        steps_.push_back(
            {"held changes: undo and redo", [] {}, [this] { return heldReady(); },
             [this] {
                 checkHeld("a staff point moved before an undo");
                 held_document_ = frame_->document_->state.current().document;
                 frame_->stepHistory(false);
                 auto *canvas = frame_->canvas_;
                 check("held changes: an undo back to the page shown needs no Apply Changes",
                       frame_->document_->state.current().document == held_picture_ &&
                           canvas->shownDocument() == held_picture_ && !applyShown(canvas) &&
                           !changing());
                 frame_->stepHistory(true);
                 check("held changes: a redo holds the picture still, Apply Changes shown",
                       frame_->document_->state.current().document == held_document_ &&
                           canvas->shownDocument() == held_picture_ && applyShown(canvas) &&
                           !changing());
             }});
        steps_.push_back(
            {"held changes: Apply Changes never see-through",
             [this] {
                 auto *canvas = frame_->canvas_;
                 canvas->setZoom(3.);
                 const auto face = onCanvas(canvas, canvas->selfTestApplyButton());
                 canvas->selfTestScrollToAnchor(pagePlace(),
                                                canvas->selfTestViewportPoint(face.GetPosition()));
             },
             [this] { return heldReady() && settledFor(500); },
             [this] {
                 auto *canvas = frame_->canvas_;
                 auto *button = canvas->selfTestApplyButton();
                 auto *plate = button->GetParent();
                 const auto face = onCanvas(canvas, button), bar = onCanvas(canvas, plate);
                 check("held changes: Apply Changes floats by itself, with no box around it",
                       plate != canvas && plate->GetParent() == canvas && plate->IsShown() &&
                           bar == face);
#ifdef __WXOSX__
                 const wxRect visible(face.GetPosition() -
                                          canvas->selfTestViewportPoint(face.GetPosition()),
                                      canvas->selfTestViewportSize());
                 const auto around = wxRect(face).Inflate(dipPixels(canvas, 64)).Intersect(visible);
                 const auto part = [&around](const cv::Mat &image, const wxRect &rect) {
                     const double scale = double(image.cols) / around.width;
                     return image(cv::Rect(
                         cvRound((rect.x - around.x) * scale), cvRound((rect.y - around.y) * scale),
                         cvRound(rect.width * scale), cvRound(rect.height * scale)));
                 };
                 for (const std::string appearance : {"light", "dark"}) {
                     const auto picture = [&](const std::string &over) {
                         const auto name = "apply-changes-" + appearance + "-over-" + over + ".png";
                         const auto path = folder_ / name;
                         check("held changes: Apply Changes pictured: " + name,
                               dewarper::gui::selfTestSnapshot(canvas, around, appearance == "dark",
                                                               path.string()));
                         return cv::imread(path.string(), cv::IMREAD_UNCHANGED);
                     };
                     picture("the-page");
                     canvas->selfTestFill(*wxBLACK);
                     const auto black = picture("black");
                     canvas->selfTestFill(*wxWHITE);
                     const auto white = picture("white");
                     canvas->selfTestFill(std::nullopt);
                     const auto same = [&](const wxRect &rect) {
                         return cv::norm(part(black, rect), part(white, rect), cv::NORM_INF) == 0.;
                     };
                     check("held changes: nothing of the picture shows through Apply Changes, in "
                           "the " +
                               appearance + " appearance",
                           same(wxRect(face).Deflate(dipPixels(canvas, 7), 0)) &&
                               same(wxRect(face).Deflate(0, dipPixels(canvas, 7))));
                 }
#endif
                 canvas->fitToWindow();
             }});
        steps_.push_back(
            {"held changes: the preference turned on", [] {}, [this] { return heldReady(); },
             [this] {
                 checkHeld("a redo");
                 wxConfigBase::Get()->Write(kApplyDewarpingKey, true);
                 application().dewarpingPreferenceChanged();
                 check("held changes: turning the preference on applies the changes",
                       apply_dewarping_preference && changing() && !applyShown(frame_->canvas_));
             }});
        steps_.push_back(
            {"held changes: with the preference on", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing() &&
                        frame_->canvas_->shownDocument() ==
                            frame_->document_->state.current().document;
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 holdDrop(handleOnCanvas(canvas, corner->id), wxSize(10, 10));
                 check("held changes: with the preference on, a drop waits for its picture",
                       changing() && !applyShown(canvas));
             }});
        steps_.push_back(
            {"held changes: the edit shown at once", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 check("held changes: with the preference on, the picture follows the edit",
                       canvas->shownDocument() == frame_->document_->state.current().document &&
                           !sameImage(held_pixels_, canvas->selfTestImage()) &&
                           !applyShown(canvas));
                 wxConfigBase::Get()->Write(kApplyDewarpingKey, false);
                 application().dewarpingPreferenceChanged();
#ifdef __WXOSX__
                 application().showPreferencesWindow();
#endif
             }});
        steps_.push_back(
            {"held changes: the preference's place", [] {},
             [this] { return !preferenceFlags().empty(); },
             [this] {
                 const auto flags = preferenceFlags();
                 const auto at = [&flags](const wxString &label) {
                     const auto found =
                         std::find_if(flags.begin(), flags.end(), [&](const auto &flag) {
                             return flag.first == wxStripMenuCodes(label);
                         });
                     return static_cast<std::size_t>(found - flags.begin());
                 };
                 const auto apply = at(_("Apply control point changes &immediately"));
                 check("held changes: Preferences offers Apply control point changes immediately, "
                       "off, after Ignore TIFF thumbnails, and no live previews",
                       apply < flags.size() && !flags[apply].second &&
                           apply == at(_("Ignore TIFF &thumbnails")) + 1 &&
                           apply + 1 == at(_("Store image preview c&ache alongside project")) &&
                           at(_("Use GPU acceleration for &previews")) >
                               at(_("Enable &diagnostics")) &&
                           at(_("Enable li&ve previews when editing control points")) ==
                               flags.size());
#ifdef __WXOSX__
                 for (auto *window : wxTopLevelWindows)
                     if (window != frame_ && preferenceFlagsOf(window).size() > 0)
                         window->Close();
#endif
             }});
        steps_.push_back({"held changes: Preferences closed", [] {},
                          [this] {
#ifdef __WXOSX__
                              for (auto *window : wxTopLevelWindows)
                                  if (window->IsShown() && !preferenceFlagsOf(window).empty())
                                      return false;
#endif
                              return idle();
                          },
                          [] {}});
        steps_.push_back({"dropped handles: the page", [] {}, [this] { return idle(); },
                          [this] {
                              apply_dewarping_preference = true;
                              beginProject({markedPage("dropped-handles.png")});
                              choose(0);
                              frame_->showControlPoints();
                              watchFirstPlacements();
                          }});
        steps_.push_back(
            {"dropped handles: a perspective corner", [] {},
             [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
             [this] {
                 auto *canvas = frame_->canvas_;
                 canvas->setZoom(3.);
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 check("the dropped handles' page has a perspective rectangle", bool(corner));
                 showAtTwoFifths(corner->position);
                 const auto press = handleOnCanvas(canvas, corner->id);
                 drop(press, press + wxSize(40, 30),
                      [this, id = corner->id] { return handleInView(id); });
                 check("a perspective corner's drop applies it", changing());
             }});
        steps_.push_back(
            {"dropped handles: the corner stays where it was dropped", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a dropped perspective corner stays where it was dropped");
                 const auto first =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 const auto second =
                     controlWhere([](const auto &control) { return control.music_corner == 1; });
                 showAtTwoFifths((first->position + second->position) * .5);
                 const auto a = handleOnCanvas(frame_->canvas_, first->id),
                            b = handleOnCanvas(frame_->canvas_, second->id);
                 const auto press = between(a, b), release = press + wxSize(10, 36);
                 const cv::Point2d along(b.x - a.x, b.y - a.y);
                 side_drop_along_ =
                     cv::Point2d(release.x - a.x, release.y - a.y).dot(along) / along.dot(along);
                 drop(press, release, [this, a = first->id, b = second->id] {
                     const auto added = sidePointAdded();
                     return added ? handleInView(added->id)
                                  : between(handleInView(a), handleInView(b));
                 });
                 check("a rectangle side's drop applies it", changing());
                 frame_->canvas_->setZoom(frame_->canvas_->zoom() * 1.25);
             }});
        steps_.push_back(
            {"dropped handles: the side stays where it was dropped", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a dropped rectangle side stays where it was dropped");
                 const auto left =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 const auto right =
                     controlWhere([](const auto &control) { return control.music_corner == 1; });
                 std::size_t on_side = 0, beyond_ends = 0;
                 for (const auto &control : frame_->controls())
                     if (control.rectangle_side == 0) {
                         ++on_side;
                         const double at_corner = 1e-6 * cv::norm(right->position - left->position);
                         beyond_ends += cv::norm(control.position - left->position) > at_corner &&
                                        cv::norm(control.position - right->position) > at_corner;
                     }
                 check("a rectangle side's drop adds the one point dropped",
                       on_side == 3 && beyond_ends == 1);
                 if (const auto added = sidePointAdded()) {
                     const auto side = right->position - left->position;
                     const double at =
                         (added->position - left->position).dot(side) / side.dot(side);
                     std::printf(
                         "SELF-TEST NOTE: the side's point is %.4f along it, the drop %.4f\n", at,
                         side_drop_along_);
                     check("a rectangle side's point goes on it straight across from the drop",
                           std::abs(at - side_drop_along_) < 1e-3);
                     checkNothingLeft(
                         "changes applied immediately: a bent side",
                         frame_->canvas_->selfTestOnCanvas(
                             left->position + (added->position - left->position) * .5));
                 } else
                     check("a rectangle side's point goes on it straight across from the drop",
                           false);
                 const auto point = controlWhere([](const auto &control) {
                     return engine::straightGuidePoint(control) && control.rectangle_side < 0;
                 });
                 check("the dropped handles' page has a straight guide", bool(point));
                 showAtTwoFifths(point->position);
                 const auto press = handleOnCanvas(frame_->canvas_, point->id);
                 drop(press, press + wxSize(25, -30),
                      [this, id = point->id] { return handleInView(id); });
                 check("a straight guide point's drop applies it", changing());
                 dropped_guide_point_ = point->id;
             }});
        steps_.push_back(
            {"dropped handles: the guide's point stays where it was dropped", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a dropped straight guide point stays where it was dropped");
                 const auto first = controlWhere(
                     [this](const auto &control) { return control.id == dropped_guide_point_; });
                 const auto other = controlWhere([&first](const auto &control) {
                     return control.guide_id == first->guide_id && control.id != first->id;
                 });
                 check("the straight guide keeps its two points", first && other);
                 showAtTwoFifths((first->position + other->position) * .5);
                 const auto press = between(handleOnCanvas(frame_->canvas_, first->id),
                                            handleOnCanvas(frame_->canvas_, other->id));
                 drop(press, press + wxSize(-20, 28), [this, a = first->id, b = other->id] {
                     return between(handleInView(a), handleInView(b));
                 });
                 check("a straight guide's drop by its line applies it", changing());
             }});
        steps_.push_back(
            {"dropped handles: the guide stays where it was dropped", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a straight guide dropped by its line stays where it was dropped");
                 const auto point = controlWhere([](const auto &control) {
                     return control.edited && control.guide_id < 0 && control.music_corner < 0;
                 });
                 check("the dropped handles' page has an ordinary point", bool(point));
                 unlockStaffPoints();
                 showAtTwoFifths(point->position);
                 const auto press = handleOnCanvas(frame_->canvas_, point->id);
                 drop(press, press + wxSize(30, 20),
                      [this, id = point->id] { return handleInView(id); });
                 check("an ordinary point's drop applies it", changing());
             }});
        steps_.push_back({"dropped handles: the point stays where it was dropped", [] {},
                          [this] { return redrawnAfterDrop(); },
                          [this] {
                              checkDropped("a dropped ordinary point stays where it was dropped");
                              const auto corner = controlWhere(
                                  [](const auto &control) { return control.music_corner == 2; });
                              showAtTwoFifths(corner->position);
                              auto *canvas = frame_->canvas_;
                              canvas->selectPoint(corner->id);
                              dropping([this, id = corner->id] { return handleInView(id); });
                              dropped_at_ = handleInView(corner->id) + wxSize(5, -3);
                              for (const int key : {WXK_RIGHT, WXK_RIGHT, WXK_RIGHT, WXK_RIGHT,
                                                    WXK_RIGHT, WXK_UP, WXK_UP, WXK_UP})
                                  canvasKey(canvas, key);
                              check("a corner's nudges wait to be applied",
                                    frame_->page_edits_.empty() && !changing());
                          }});
        steps_.push_back({"dropped handles: the nudged corner stays where it was drawn", [] {},
                          [this] { return redrawnAfterDrop(); },
                          [this] {
                              checkDropped("a nudged perspective corner stays where it was drawn");
                              stopWatchingPlacements();
                              frame_->canvas_->releasePoint();
                              frame_->canvas_->fitToWindow();
                              apply_dewarping_preference = false;
                          }});
        buildDroppedBoundarySteps();
        steps_.push_back({"kept views: the page", [] {}, [this] { return idle(); },
                          [this] {
                              apply_dewarping_preference = true;
                              beginProject({markedPage("kept-views.png")});
                              choose(0);
                              frame_->showControlPoints();
                              watchFirstPlacements();
                          }});
        steps_.push_back({"kept views: zoomed in", [] {},
                          [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
                          [this] { frame_->canvas_->setZoom(3.); }});
        steps_.push_back(
            {"kept views: a corner nudged", [] {}, [this] { return idle(); },
             [this] {
                 auto *canvas = frame_->canvas_;
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 2; });
                 const auto other =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 check("the kept views' page has a perspective rectangle", corner && other);
                 kept_corner_ = corner->id;
                 kept_other_corner_ = other->id;
                 showAtTwoFifths(corner->position);
                 canvas->selectPoint(corner->id);
                 dropping([this] { return handleInView(kept_corner_); });
                 dropped_at_ = handleInView(corner->id) + wxSize(5, -3);
                 for (const int key : {WXK_RIGHT, WXK_RIGHT, WXK_RIGHT, WXK_RIGHT, WXK_RIGHT,
                                       WXK_UP, WXK_UP, WXK_UP})
                     canvasKey(canvas, key);
             }});
        steps_.push_back(
            {"kept views: the corner's nudge undone", [] {}, [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a corner nudged before an undo stays where it was drawn");
                 frame_->canvas_->releasePoint();
                 stepThrough(
                     false, [this] { return handleInView(kept_corner_); },
                     handleInView(kept_corner_), kept_other_corner_);
             }});
        steps_.push_back({"kept views: the corner's nudge redone", [] {},
                          [this] { return steppedThrough(); },
                          [this] {
                              checkDropped("an undone corner nudge leaves the corner where it is");
                              stepThrough(
                                  true, [this] { return handleInView(kept_corner_); },
                                  handleInView(kept_corner_), kept_other_corner_);
                          }});
        steps_.push_back(
            {"kept views: a point moved", [] {}, [this] { return steppedThrough(); },
             [this] {
                 checkDropped("a redone corner nudge leaves the corner where it is");
                 const auto point = controlWhere([](const auto &control) {
                     return control.edited && control.guide_id < 0 && control.music_corner < 0;
                 });
                 check("the kept views' page has an ordinary point", bool(point));
                 unlockStaffPoints();
                 kept_point_ = point->id;
                 showAtTwoFifths(point->position);
                 kept_point_before_ = handleInView(point->id);
                 kept_other_before_ = handleInView(kept_other_corner_);
                 const auto press = handleOnCanvas(frame_->canvas_, point->id);
                 drop(press, press + wxSize(30, 20), [this] { return handleInView(kept_point_); });
             }});
        steps_.push_back(
            {"kept views: the point's move undone", [] {}, [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a point moved before an undo stays where it was dropped");
                 kept_point_after_ = dropped_at_;
                 kept_other_after_ = handleInView(kept_other_corner_);
                 stepThrough(
                     false, [this] { return handleInView(kept_point_); }, kept_point_before_,
                     kept_other_corner_);
             }});
        steps_.push_back(
            {"kept views: the point's move redone", [] {}, [this] { return steppedThrough(); },
             [this] {
                 checkDropped("an undone point move puts it back where it was");
                 checkShown("an undone point move puts the page back as it was before the move",
                            handleInView(kept_other_corner_), kept_other_before_);
                 stepThrough(
                     true, [this] { return handleInView(kept_point_); }, kept_point_after_,
                     kept_other_corner_);
             }});
        steps_.push_back(
            {"kept views: a point deleted", [] {}, [this] { return steppedThrough(); },
             [this] {
                 checkDropped("a redone point move puts it where it was dropped");
                 checkShown("a redone point move puts the page as it was after the move",
                            handleInView(kept_other_corner_), kept_other_after_);
                 auto *canvas = frame_->canvas_;
                 const auto point = controlWhere(
                     [this](const auto &control) { return control.id == kept_point_; });
                 kept_deleted_ = point->position;
                 showAtTwoFifths(point->position);
                 canvas->selectPoint(point->id);
                 dropping([this] { return frame_->canvas_->selfTestInView(kept_deleted_); });
                 dropped_at_ = handleInView(point->id);
                 canvasKey(canvas, WXK_DELETE);
                 check("Delete deletes the chosen point", changing());
             }});
        steps_.push_back(
            {"kept views: a point added by a double-click", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a deleted point's place stays where it was");
                 const auto first =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 const auto third =
                     controlWhere([](const auto &control) { return control.music_corner == 2; });
                 const auto at = first->position + (third->position - first->position) * .1;
                 showInMiddle(at);
                 doubleClickAt(frame_->canvas_->selfTestOnCanvas(at));
             }});
        steps_.push_back(
            {"kept views: a second point added by a double-click", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a point added by a double-click stays under the pointer");
                 const auto added = addedPoint();
                 check("the double-click added a point", bool(added));
                 kept_point_ = *added;
                 doubleClickAt(handleOnCanvas(frame_->canvas_, kept_point_) + wxSize(0, 40));
             }});
        steps_.push_back(
            {"kept views: a drop that fails", [] {}, [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a second point added by a double-click stays under the pointer");
                 auto *canvas = frame_->canvas_;
                 const auto second = addedPoint();
                 check("the second double-click added a point", bool(second));
                 dropping([this] { return handleInView(kept_point_); }, true);
                 dropped_at_ = handleInView(kept_point_);
                 dragAndDrop(canvas, handleOnCanvas(canvas, *second),
                             handleOnCanvas(canvas, kept_point_));
                 check("a drop onto another point starts its edit", changing());
             }});
        steps_.push_back(
            {"kept views: a corner reset from its context menu", [] {},
             [this] { return redrawnAfterDrop(); },
             [this] {
                 check("a drop onto another point is refused",
                       frame_->document_->state.current().document == dropped_on_);
                 const auto &shown = frame_->document_->state.current();
                 const WarnedImage edited{sourceKey(*shown.document), shown.page};
                 check("a refused edit warns of the page it was to change",
                       std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                   [&](const auto &warning) {
                                       return warning.english ==
                                                  "Staff points placed too close together." &&
                                              warning.image && *warning.image == edited;
                                   }));
                 checkDropped("a drop that fails leaves the view as it was");
                 auto *canvas = frame_->canvas_;
                 const auto corner = controlWhere(
                     [this](const auto &control) { return control.id == kept_corner_; });
                 showAtTwoFifths(corner->position);
                 const auto menu = canvas->selfTestContextMenu(
                     canvas->ClientToScreen(handleOnCanvas(canvas, kept_corner_)));
                 const auto *item = menu->FindItem(kResetCorner);
                 check("the nudged corner's context menu resets it", item && item->IsEnabled());
                 checkAccessKeys(*menu, "a corner's context menu");
                 dropping([this] { return handleInView(kept_corner_); });
                 dropped_at_ = handleInView(kept_corner_);
                 distant_ = std::make_pair(kept_other_corner_, handleInView(kept_other_corner_));
                 wxCommandEvent event(wxEVT_MENU, kResetCorner);
                 event.SetEventObject(menu.get());
                 menu->ProcessEvent(event);
                 check("Reset Corner resets it", changing());
             }});
        steps_.push_back(
            {"kept views: the corner reset", [] {}, [this] { return redrawnAfterDrop(); },
             [this] {
                 checkDropped("a corner reset from its context menu stays where it is");
                 auto *canvas = frame_->canvas_;
                 canvas->setZoom(8.);
                 const auto corner = [this](int which) {
                     return controlWhere([which](const auto &control) {
                                return control.music_corner == which;
                            })
                         ->position;
                 };
                 const auto origin = corner(0);
                 guide_place_ = origin + (corner(1) - origin) * .75 + (corner(3) - origin) * .35;
                 showAtTwoFifths(guide_place_);
                 const auto at = canvas->selfTestOnCanvas(guide_place_);
                 const auto guide = canvas->guideThrough(guide_place_, false);
                 const wxRect view(wxPoint(), canvas->selfTestViewportSize());
                 const auto from = canvas->selfTestInView(guide.from),
                            to = canvas->selfTestInView(guide.to);
                 check("a guide added to a magnified page takes half the view's height",
                       view.Contains(from) && view.Contains(to) && from.x == to.x &&
                           std::abs(std::abs(to.y - from.y) - view.height / 2) <= 2);
                 const auto edge = canvas->guideThrough(
                     canvas->selfTestPageAt(at - wxSize(0, view.height * 2 / 5 - 2)), false);
                 check("a guide added at the view's edge ends inside the view",
                       view.Contains(canvas->selfTestInView(edge.from)) &&
                           view.Contains(canvas->selfTestInView(edge.to)));
                 kept_ids_.clear();
                 for (const auto &control : frame_->controls())
                     kept_ids_.insert(control.id);
                 dropping([this] { return frame_->canvas_->selfTestInView(guide_place_); });
                 dropped_at_ = canvas->selfTestInView(guide_place_);
                 const auto menu = canvas->selfTestContextMenu(canvas->ClientToScreen(at));
                 wxCommandEvent event(wxEVT_MENU, kAddVerticalGuide);
                 event.SetEventObject(menu.get());
                 menu->ProcessEvent(event);
                 check("Add Vertical Guide adds it", changing());
             }});
        steps_.push_back({"kept views: a guide added", [] {}, [this] { return redrawnAfterDrop(); },
                          [this] {
                              checkDropped("a guide added leaves the view where it was");
                              const auto chosen = frame_->canvas_->chosenPoint();
                              check("a guide added has a point chosen",
                                    chosen && chosen->guide_id >= 0 &&
                                        !kept_ids_.count(chosen->id));
                              stopWatchingPlacements();
                              frame_->canvas_->fitToWindow();
                              apply_dewarping_preference = false;
                          }});
        steps_.push_back({"async edits: the pages", [] {}, [this] { return idle(); },
                          [this] {
                              apply_dewarping_preference = true;
                              beginProject({markedPage("async-a.png"), markedPage("async-b.png")});
                              choose(0);
                              frame_->showControlPoints();
                          }});
        steps_.push_back(
            {"async edits: a corner dropped", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 frame_->document_->Modify(false);
                 async_before_ = frame_->document_->state.current().document;
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 check("the page to edit has a perspective rectangle", bool(corner));
                 async_corner_ = corner->id;
                 self_test_hold_pictures = true;
                 const auto press = handleOnCanvas(canvas, corner->id);
                 dragAndDrop(canvas, press, press + wxSize(30, 20));
                 check("a dropped corner is being applied, the window free",
                       changing() && !frame_->busy_ && frame_->page_edits_.size() == 1);
             }});
        steps_.push_back(
            {"async edits: the dropped corner takes effect at once", [] {},
             [this] { return frame_->page_edits_.empty(); },
             [this] {
                 auto *document = frame_->document_;
                 const auto &state = document->state;
                 check("the dropped corner took effect: an undo step, the project edited",
                       state.current().document != async_before_ &&
                           frame_->history_.undoAction() == _("Move Corner") &&
                           document->IsModified() && !frame_->busy_);
                 check("the page waits for its picture: the spinner, its handles hidden, no edits",
                       changing() && frame_->busy() && frame_->canvas_->selfTestSpinning() &&
                           !frame_->canEditCorrections() && !frame_->canvas_->hasSelectedPoint());
                 const auto controls = frame_->controls().size();
                 const auto corner = controlWhere(
                     [this](const auto &control) { return control.id == async_corner_; });
                 unlockStaffPoints();
                 canvasMouse(
                     frame_->canvas_, wxEVT_LEFT_DCLICK,
                     frame_->canvas_->selfTestOnCanvas(corner->position + cv::Point2d(20., 20.)));
                 check("a double-click on the page waiting for its picture adds nothing",
                       frame_->page_edits_.empty() && frame_->controls().size() == controls);
                 const auto saved_path = folder_ / "async-edit.dewarper";
                 frame_->save(saved_path);
                 dewarper::gui::ProjectWriter::waitForAll();
                 const auto saved = engine::loadProject(saved_path);
                 bool held = false;
                 for (const auto &control : saved.images.at(0).document->pages.at(0).controls)
                     held = held || (control.id == async_corner_ &&
                                     cv::norm(control.position - corner->position) < 1e-9);
                 check("a save while the picture is drawn holds the edit", held);
                 frame_->showPage(EditorFrame::PageStep::Next);
                 check("another page shows at once, and takes changes",
                       frame_->displayed_page_ == previewKey(state.images.at(1)) && !changing() &&
                           frame_->canChangeCropSettings());
                 frame_->setCropMode(1);
                 check("a crop chosen on another page applies at once",
                       currentCrop(state).automatic == 1 && !frame_->busy_);
                 self_test_hold_pictures = false;
             }});
        steps_.push_back(
            {"async edits: the edited page's picture arrives elsewhere", [] {},
             [this] { return idle() && !frame_->tasks_.active(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto edited = previewKey(state.images.at(0));
                 const auto kept = frame_->cached_previews_.find(edited);
                 check("the edited page's picture is kept for its row, without replacing the page "
                       "shown",
                       frame_->displayed_page_ == previewKey(state.images.at(1)) &&
                           kept != frame_->cached_previews_.end() && kept->second.source &&
                           kept->second.source->document == state.images.at(0).document);
                 choose(0);
             }});
        steps_.push_back({"async edits: the edited page shows with its handles", [] {},
                          [this] {
                              return frame_->canvas_->showsControlPointPreview() && idle() &&
                                     !changing();
                          },
                          [this] {
                              check("the edited page shows with its handles again",
                                    frame_->canEditCorrections());
                              async_before_ = frame_->document_->state.current().document;
                              const auto corner = controlWhere([this](const auto &control) {
                                  return control.id == async_corner_;
                              });
                              self_test_hold_pictures = true;
                              const auto press = handleOnCanvas(frame_->canvas_, corner->id);
                              dragAndDrop(frame_->canvas_, press, press + wxSize(-25, 15));
                          }});
        steps_.push_back(
            {"async edits: undo while the picture is drawn", [] {},
             [this] { return frame_->page_edits_.empty(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 check("the second drop took effect", state.current().document != async_before_);
                 frame_->stepHistory(false);
                 check("an undo while the picture is drawn restores the page at once, from its "
                       "picture kept",
                       state.current().document == async_before_ && !changing() &&
                           frame_->history_.canRedo() &&
                           frame_->canvas_->shownDocument() == async_before_);
                 self_test_hold_pictures = false;
             }});
        steps_.push_back(
            {"async edits: the late picture discarded", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto kept = frame_->cached_previews_.find(previewKey(state.current()));
                 check("the late picture of the undone edit is discarded",
                       frame_->canvas_->shownDocument() == state.current().document &&
                           (kept == frame_->cached_previews_.end() || !kept->second.source ||
                            kept->second.source->document == state.current().document));
                 frame_->canvas_->fitToWindow();
                 apply_dewarping_preference = false;
             }});
        steps_.push_back({"multi-select: the page", [] {}, [this] { return idle(); },
                          [this] {
                              auto page = markedPage("multi-select.png");
                              std::array<cv::Point2d, 4> corners;
                              for (const auto &control : page->pages[0].controls)
                                  if (control.music_corner >= 0 && control.music_corner < 4)
                                      corners[control.music_corner] = control.position;
                              const auto centre = (corners[0] + corners[2]) * .5;
                              const auto across = corners[1] - corners[0],
                                         down = corners[3] - corners[0];
                              ms_points_.clear();
                              for (const double along : {-.25, -.1, .25})
                                  ms_points_.push_back(engine::addControlPoint(
                                      *page, 0, centre + across * along - down * .05));
                              beginProject({page});
                              choose(0);
                              frame_->showControlPoints();
                              unlockStaffPoints();
                          }});
        steps_.push_back(
            {"multi-select: rectangles, Command-clicks and clicks choose points", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 canvas->fitToWindow();
                 const auto a = ms_points_[0], b = ms_points_[1], c = ms_points_[2];
                 canvas->selfTestSelectIn(msAround({a, b}), false);
                 check("multi-select: a rectangle chooses the points inside it",
                       msChosen() == std::set<std::uint64_t>{a, b});
                 canvas->selfTestSelectIn(msAround({c}), true);
                 check("multi-select: a Command-rectangle adds the points inside it",
                       msChosen() == std::set<std::uint64_t>{a, b, c});
                 const auto items = canvas->selfTestAccessibility();
                 std::size_t selected = 0, focused = 0;
                 for (std::size_t i = 0; i < items->count(); ++i)
                     if (const auto item = items->get(i)) {
                         selected += item->selected;
                         focused += item->focused;
                     }
                 check("multi-select: screen readers see each chosen point, one of them focused",
                       selected == 3 && focused == 1);
                 canvas->selfTestSelectIn(msAround({c}), false);
                 check("multi-select: a rectangle replaces the choice",
                       msChosen() == std::set<std::uint64_t>{c});
                 canvas->selfTestSelectIn(msAround({a, b, c}), false);
                 const auto click = [canvas](wxPoint at, bool command) {
                     for (const auto type : {wxEVT_LEFT_DOWN, wxEVT_LEFT_UP}) {
                         wxMouseEvent event(type);
                         event.SetPosition(at);
                         event.SetLeftDown(type == wxEVT_LEFT_DOWN);
                         event.SetControlDown(command);
                         event.SetEventObject(canvas);
                         canvas->GetEventHandler()->ProcessEvent(event);
                     }
                 };
                 click(handleOnCanvas(canvas, b), true);
                 check("multi-select: Command-click drops a chosen point",
                       msChosen() == std::set<std::uint64_t>{a, c});
                 click(handleOnCanvas(canvas, b), true);
                 check("multi-select: Command-click adds a point and focuses it",
                       msChosen() == std::set<std::uint64_t>{a, b, c} &&
                           canvas->chosenPoint()->id == b);
                 click(handleOnCanvas(canvas, a), false);
                 check("multi-select: a click on one of several chosen points keeps them",
                       msChosen() == std::set<std::uint64_t>{a, b, c} &&
                           frame_->page_edits_.empty() && !changing());
                 ms_before_.clear();
                 for (const auto &control : frame_->controls())
                     ms_before_[control.id] = control.position;
                 const auto press = handleOnCanvas(canvas, a);
                 dragAndDrop(canvas, press, press + wxSize(30, 20));
                 check("multi-select: a chosen point dropped moves them all", changing());
             }});
        steps_.push_back(
            {"multi-select: the points moved together, one undo puts them back", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 const auto a = ms_points_[0], b = ms_points_[1], c = ms_points_[2];
                 const auto offset = msPosition(a) - ms_before_.at(a);
                 bool together = cv::norm(offset) > 0.;
                 for (const auto id : {b, c})
                     together = together && cv::norm(msPosition(id) - ms_before_.at(id) - offset) <
                                                1e-9 * cv::norm(offset);
                 check("multi-select: the chosen points moved by one offset, as one edit, still "
                       "chosen",
                       together && frame_->history_.undoAction() == _("Move Staff Points") &&
                           msChosen() == std::set<std::uint64_t>{a, b, c});
                 frame_->stepHistory(false);
                 check("multi-select: one undo puts every moved point back",
                       msPosition(a) == ms_before_.at(a) && msPosition(b) == ms_before_.at(b) &&
                           msPosition(c) == ms_before_.at(c));
             }});
        steps_.push_back(
            {"multi-select: several points deleted", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 const auto a = ms_points_[0], b = ms_points_[1], c = ms_points_[2];
                 canvas->selfTestSelectIn(msAround({a, b, c}), false);
                 const auto menu =
                     canvas->selfTestContextMenu(canvas->ClientToScreen(handleOnCanvas(canvas, b)));
                 const auto *item = menu->FindItem(wxID_DELETE);
                 checkAccessKeys(*menu, "chosen points' context menu");
                 check("multi-select: a chosen point's context menu deletes them all",
                       item &&
                           item->GetItemLabelText() == wxStripMenuCodes(_("&Delete Staff Points")));
                 ms_count_ = frame_->controls().size();
                 canvasKey(canvas, WXK_DELETE);
                 check("multi-select: Delete deletes the chosen points and lets them go",
                       changing() && canvas->chosenPoints().empty());
             }});
        steps_.push_back(
            {"multi-select: one undo brings the deleted points back", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 const auto gone = [this] {
                     return std::none_of(ms_points_.begin(), ms_points_.end(),
                                         [this](std::uint64_t id) {
                                             return controlWhere([id](const auto &control) {
                                                 return control.id == id;
                                             });
                                         });
                 };
                 check("multi-select: the chosen points went, as one edit, and nothing else",
                       gone() && frame_->controls().size() == ms_count_ - 3 &&
                           frame_->history_.undoAction() == _("Delete Staff Points"));
                 frame_->stepHistory(false);
                 check("multi-select: one undo brings every deleted point back",
                       frame_->controls().size() == ms_count_ &&
                           msPosition(ms_points_[0]) == ms_before_.at(ms_points_[0]) &&
                           msPosition(ms_points_[2]) == ms_before_.at(ms_points_[2]));
             }});
        steps_.push_back(
            {"multi-select: Select All, then Escape", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *canvas = frame_->canvas_;
                 canvas->SetFocus();
                 if (wxWindow::FindFocus() == canvas) {
                     wxCommandEvent event(wxEVT_MENU, wxID_SELECTALL);
                     event.SetEventObject(frame_);
                     frame_->ProcessWindowEvent(event);
                 } else {
                     std::printf("SELF-TEST NOTE: the canvas takes no focus here: Select All "
                                 "asked of it directly\n");
                     canvas->selectAllPoints();
                 }
                 check("multi-select: Select All chooses every control point",
                       msChosen().size() == frame_->controls().size());
                 canvasKey(canvas, WXK_ESCAPE);
                 check("multi-select: Escape lets every point go", canvas->chosenPoints().empty());
             }});
        steps_.push_back({"delete-all: the page", [] {}, [this] { return idle(); },
                          [this] {
                              auto page = markedPage("delete-all.png");
                              const auto corner = std::find_if(
                                  page->pages[0].controls.begin(), page->pages[0].controls.end(),
                                  [](const auto &control) { return control.music_corner == 1; });
                              engine::moveControlPoint(*page, 0, corner->id,
                                                       corner->position + cv::Point2d(12., 9.));
                              beginProject({page});
                              choose(0);
                              frame_->showControlPoints();
                          }});
        steps_.push_back(
            {"delete-all: Delete All Staff Points asked for", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto *button = frame_->clear_controls_button_;
                 const auto *item = frame_->GetMenuBar()->FindItem(kMenuClearControlPoints);
                 check("delete-all: the button and the menu item say Delete All Staff Points",
                       button->GetLabel() == _("Delete All Staff Points") && item &&
                           item->GetItemLabelText() ==
                               wxStripMenuCodes(_("Delete A&ll Staff Points")));
                 const auto &image = frame_->document_->state.current();
                 da_before_ = image.document;
                 check("delete-all: the page has points and guides besides its corrected rectangle",
                       button->IsEnabled() &&
                           engine::musicCornerCorrected(*image.document, image.page, 1) &&
                           controlWhere([](const auto &control) {
                               return control.music_corner < 0 && control.guide_id < 0;
                           }) &&
                           controlWhere([](const auto &control) { return control.guide_id >= 0; }));
                 wxCommandEvent click(wxEVT_BUTTON, button->GetId());
                 click.SetEventObject(button);
                 button->GetEventHandler()->ProcessEvent(click);
                 check("delete-all: the button applies at once", changing());
             }});
        steps_.push_back(
            {"delete-all: the points and guides went, the rectangle stayed", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 const auto &page = image.document->pages[image.page];
                 const auto &before = da_before_->pages[image.page];
                 bool corners = page.controls.size() == 4 && page.keystone && before.keystone;
                 for (int corner = 0; corners && corner < 4; ++corner) {
                     const auto at = [corner](const engine::PageResult &result) {
                         for (const auto &control : result.controls)
                             if (control.music_corner == corner)
                                 return control.position;
                         return cv::Point2d(-1e300, -1e300);
                     };
                     corners = cv::norm(at(page) - at(before)) < 1e-9;
                 }
                 corners = corners && cv::norm((*page.keystone)[1] - (*before.keystone)[1]) < 1e-6;
                 check("delete-all: only the perspective rectangle is left, as it was, in one "
                       "undo step",
                       corners && engine::musicCornerCorrected(*image.document, image.page, 1) &&
                           !frame_->clear_controls_button_->IsEnabled() &&
                           frame_->history_.undoAction() == _("Delete All Staff Points"));
                 frame_->stepHistory(false);
                 check("delete-all: one undo brings the points and guides back",
                       frame_->document_->state.current().document == da_before_);
             }});
        steps_.push_back({"page corrections: the pages", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({printedPage(3), printedPage(4)});
                              choose(0);
                          }});
        steps_.push_back(
            {"page corrections: an Import change asked for", [] {}, [this] { return idle(); },
             [this] {
                 auto *document = frame_->document_;
                 const auto &state = document->state;
                 document->Modify(false);
                 self_test_hold_corrections = true;
                 auto slots = std::make_shared<dewarper::gui::WorkerChannel>(nullptr);
                 for (int slot = 0; slot < dewarper::gui::loadSimultaneousImages(); ++slot) {
                     dewarper::gui::Task taken;
                     taken.kind = dewarper::gui::TaskKind::Inspect;
                     taken.source = folder_ / ("slot-" + std::to_string(slot) + ".png");
                     frame_->tasks_.started(frame_->tasks_.add(taken), slots);
                 }
                 pc_crinkles_ = frame_->crinkle_setting_->GetSelection() == 1 ? 2 : 1;
                 chooseItem(frame_->crinkle_setting_, pc_crinkles_);
                 const auto image = sourceKey(*state.images.at(0).document);
                 check("an Import change is asked for at once: an undo step, the project edited, "
                       "the window free",
                       !frame_->busy_ && state.corrections.size() == 1 &&
                           state.corrections[0].image == image &&
                           frame_->history_.undoAction() == _("Crinkle Correction Change") &&
                           document->IsModified());
                 const auto caption = frame_->correctedSidebarCaption(state.images.at(0), 0);
                 check("the page says it is being corrected, shows the change asked for, and "
                       "takes no edits",
                       changing() &&
                           (caption.Contains(_(L"Correcting…")) ||
                            caption.Contains(_(L"Waiting…"))) &&
                           frame_->shownImportSettings().crinkles == pc_crinkles_ &&
                           !frame_->canEditCorrections());
                 const auto *task = [&]() -> const dewarper::gui::Task * {
                     for (const auto &work : frame_->tasks_.tasks())
                         if (work.kind == dewarper::gui::TaskKind::ApplySettings)
                             return &work;
                     return nullptr;
                 }();
                 check("the page on display's correction starts with every image slot taken",
                       task && task->state == dewarper::gui::TaskState::Running &&
                           task->foreground);
                 frame_->tasks_.removeIf([](const dewarper::gui::Task &work) {
                     return work.source.filename().u8string().rfind("slot-", 0) == 0;
                 });
                 frame_->showTasks();
                 auto *list = queueList();
                 const auto listed = frame_->tasks_.displayOrder();
                 check(
                     "the Queue window lists no page's correction",
                     list &&
                         static_cast<wxDataViewVirtualListModel *>(list->GetModel())->GetCount() ==
                             listed.size() &&
                         std::none_of(listed.begin(), listed.end(),
                                      [this](std::uint64_t id) {
                                          return frame_->tasks_.find(id)->kind ==
                                                 dewarper::gui::TaskKind::ApplySettings;
                                      }) &&
                         frame_->tasks_.listedRemaining() <
                             std::size_t(std::count_if(
                                 frame_->tasks_.tasks().begin(), frame_->tasks_.tasks().end(),
                                 [](const auto &work) { return work.active(); })));
                 frame_->task_window_->Close();
                 pc_music_ = frame_->music_setting_->GetSelection() == 2 ? 0 : 2;
                 chooseItem(frame_->music_setting_, pc_music_);
                 const auto &copied = state.corrections.at(0).copy->copied;
                 check("a newer change of the page takes the place of its pending one, with its "
                       "changes",
                       state.corrections.size() == 1 && copied[copy_setting::Crinkles] &&
                           copied[copy_setting::Music] &&
                           frame_->shownImportSettings().crinkles == pc_crinkles_ &&
                           frame_->shownImportSettings().music == pc_music_);
                 choose(1);
                 check("another page is free while one is being corrected",
                       !changing() && frame_->canChangeCropSettings());
                 choose(0);
                 pending_project_ = folder_ / "pending-correction.dewarper";
                 frame_->save(pending_project_);
                 dewarper::gui::ProjectWriter::waitForAll();
                 const auto saved = engine::readProjectJson(pending_project_);
                 const auto pending = saved.value("gui_state", nlohmann::json::object())
                                          .value("pending_corrections", nlohmann::json::array());
                 check("a project saved while its page's correction is pending keeps it",
                       saved.value("version", 0) == 7 && pending.size() == 1 &&
                           pending[0].value("source", std::string()) ==
                               image.first.generic_u8string() &&
                           pending[0].value("import", false));
             }});
        steps_.push_back(
            {"page corrections: the correction made", [] { self_test_hold_corrections = false; },
             [this] { return idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto &image = state.images.at(0);
                 const auto caption = frame_->correctedSidebarCaption(image, 0);
                 check("the page has its correction, and says nothing more of it",
                       automaticChoice(image.analysisOptions(0).crinkled) == pc_crinkles_ &&
                           engine::contentChoice(image.analysisOptions(0)) == pc_music_ &&
                           !caption.Contains(_(L"Correcting…")) &&
                           !caption.Contains(_(L"Waiting…")) && !changing());
                 check("a correction made after a save leaves the project edited",
                       frame_->document_->IsModified());
                 frame_->open(pending_project_);
             }});
        steps_.push_back(
            {"page corrections: opened again, the saved correction is made", [] {},
             [this] { return !frame_->loading_project_ && idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto found =
                     std::find_if(state.images.begin(), state.images.end(), [](const auto &image) {
                         return image.document->source_path.filename() == "printed-4.png";
                     });
                 check("a project saved with a correction pending makes it as it opens",
                       found != state.images.end() && state.corrections.empty() &&
                           automaticChoice(found->analysisOptions(0).crinkled) == pc_crinkles_ &&
                           engine::contentChoice(found->analysisOptions(0)) == pc_music_);
             }});
        steps_.push_back({"page corrections: undo order", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({printedPage(3), printedPage(4)});
                              choose(1);
                              const auto &state = frame_->document_->state;
                              uo_original_ = state.images.at(0).document;
                              dewarper::gui::BackgroundJobs::self_test_hold_tasks = true;
                              frame_->correctAgain({previewKey(state.images.at(0))});
                              frame_->setCropMode(1);
                              check("Correct Again of another page, then a crop: two undo steps",
                                    state.corrections.size() == 1 &&
                                        frame_->history_.undoAction() == _("Crop Change"));
                              dewarper::gui::BackgroundJobs::self_test_hold_tasks = false;
                          }});
        steps_.push_back(
            {"page corrections: undo takes back the later step alone", [] {},
             [this] { return idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto corrected = state.images.at(0).document;
                 check("Correct Again took effect", corrected != uo_original_);
                 frame_->stepHistory(false);
                 check("undoing the later crop takes it back alone, the correction made after "
                       "it stays",
                       currentCrop(state).automatic != 1 &&
                           state.images.at(0).document == corrected && state.corrections.empty());
                 frame_->stepHistory(false);
                 check("the next undo takes the correction back",
                       state.images.at(0).document == uo_original_);
             }});
        steps_.push_back({"page corrections: Correct Again of the page shown", [] {},
                          [this] { return idle(); },
                          [this] {
                              beginProject({markedPage("hazard-again.png")});
                              choose(0);
                              frame_->showControlPoints();
                              unlockStaffPoints();
                          }});
        steps_.push_back(
            {"page corrections: an edit while the page is corrected again", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 self_test_hold_corrections = true;
                 frame_->correctAgain({*frame_->displayed_page_});
                 const auto controls = frame_->controls().size();
                 canvasMouse(frame_->canvas_, wxEVT_LEFT_DCLICK, freePlace());
                 check("the page being corrected again takes no edit",
                       changing() && !frame_->canEditCorrections() && frame_->page_edits_.empty() &&
                           frame_->controls().size() == controls);
                 self_test_hold_corrections = false;
             }});
        steps_.push_back(
            {"page corrections: the edit after Correct Again", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 check("the page corrected again takes edits again",
                       frame_->canEditCorrections() && frame_->canvas_->selfTestEditingEnabled() &&
                           !frame_->busy());
                 const auto middle = frame_->canvas_->selfTestOnCanvas(pagePlace());
                 const auto free = freePlace();
                 std::printf("SELF-TEST NOTE: the page corrected again has %zu handles; the "
                             "nearest is %.1f px from its middle, %.1f px from the place "
                             "double-clicked\n",
                             frame_->controls().size(), handleDistance(middle),
                             handleDistance(free));
                 check("the page corrected again has a place free of its handles",
                       handleDistance(free) > dipPixels(frame_->canvas_, 13) + 2);
                 doubleClickAt(free);
             }});
        steps_.push_back({"page corrections: the edit after Correct Again stays", [] {},
                          [this] { return redrawnAfterDrop(); },
                          [this] {
                              check("an edit after Correct Again stays",
                                    addedPoint().has_value() &&
                                        frame_->document_->state.corrections.empty());
                          }});
        steps_.push_back({"page corrections: Copy Settings To while points are edited", [] {},
                          [this] { return idle(); },
                          [this] {
                              apply_dewarping_preference = true;
                              beginProject({markedPage("copy-edited.png"), printedPage(6)});
                              choose(0);
                              frame_->showControlPoints();
                          }});
        steps_.push_back(
            {"page corrections: a copy asked for, then points edited", [] {},
             [this] {
                 return frame_->canvas_->showsControlPointPreview() && idle() && !changing();
             },
             [this] {
                 auto &state = frame_->document_->state;
                 const int size = state.images.at(0).analysisOptions(0).analysis_size;
                 state.images.at(1).analysisOptions(0).analysis_size = size == 2048 ? 2560 : 2048;
                 dewarper::gui::BackgroundJobs::self_test_hold_tasks = true;
                 const auto copied = frame_->settingsCopySource();
                 copy_settings_ = copied.copy;
                 copy_setting::Fields fields{};
                 fields[copy_setting::AnalysisSize] = true;
                 frame_->chooseSettingsCopyTargets(copied.copy, copied.waiting, true, fields);
                 check("the copy is pending", state.corrections.size() == 1);
                 self_test_hold_pictures = true;
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 const auto press = handleOnCanvas(frame_->canvas_, corner->id);
                 dragAndDrop(frame_->canvas_, press, press + wxSize(20, 25));
                 check("a corner dropped while the copy runs is applied", changing());
             }});
        steps_.push_back({"page corrections: the copy ends while the edited page is drawn", [] {},
                          [this] { return frame_->page_edits_.empty(); },
                          [this] {
                              check("the edit took effect, its picture drawn", changing());
                              dewarper::gui::BackgroundJobs::self_test_hold_tasks = false;
                          }});
        steps_.push_back(
            {"page corrections: the copy's result joins the project once", [] {},
             [this] { return frame_->document_->state.corrections.empty(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 check("Copy Settings To that ends while points are edited is not thrown away",
                       state.images.at(1).analysisOptions(0).analysis_size ==
                               state.images.at(0).analysisOptions(0).analysis_size &&
                           frame_->stale_settings_tasks_.empty() && copy_settings_->applied == 1 &&
                           changing());
                 self_test_hold_pictures = false;
                 copy_settings_.reset();
                 apply_dewarping_preference = false;
             }});
        steps_.push_back(
            {"page corrections: a correction that fails", [] {}, [this] { return idle(); },
             [this] {
                 beginProject({printedPage(5)});
                 choose(0);
                 pc_music_ = frame_->music_setting_->GetSelection();
                 chooseItem(frame_->music_setting_, 1);
                 check("Music is asked for", frame_->document_->state.corrections.size() == 1);
             }});
        steps_.push_back(
            {"page corrections: the failed correction", [] {}, [this] { return idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto key = sourceKey(*state.images.at(0).document);
                 const auto failed = wxString(_("could not apply settings: %s")).BeforeFirst('%');
                 check("a correction that fails warns of its page",
                       std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                   [&](const ShownWarning &warning) {
                                       return warning.image && warning.image->source == key &&
                                              warning.text.StartsWith(failed);
                                   }));
                 check("the page keeps its settings, and takes edits again",
                       frame_->shownImportSettings().music == pc_music_ &&
                           frame_->music_setting_->GetSelection() == pc_music_ && !changing() &&
                           state.corrections.empty());
             }});
        steps_.push_back(
            {"a row chosen before the list shows a merged correction", [] {},
             [this] { return idle(); },
             [this] {
                 const auto spread = photograph("b-spread.png", 2);
                 const auto single = photograph("a-single.png");
                 beginProject({spread}, {single->source_path});
                 choose(1);
                 auto &state = frame_->document_->state;
                 auto update = std::make_shared<ImportUpdate>();
                 update->kind = ImportUpdate::Kind::Corrected;
                 update->source = sourceKey(*single);
                 update->image = engine::ProjectImage(single);
                 update->layer_crops = state.layer_crops;
                 update->synthesize_paper = synthesize_paper_preference;
                 frame_->mergeCorrectedImport(*update);
                 check("the merged correction comes first before the list shows it",
                       state.imageOf(sourceKey(*spread)) == std::optional<std::size_t>(1) &&
                           frame_->sidebar_timer_.IsRunning());
                 choose(2);
                 check("a row chosen meanwhile shows its own image and page",
                       state.active_image == 1 && state.current().page == 1 &&
                           frame_->displayed_page_ == PreviewKey{spread->source_path, 0, 1});
                 state.images.erase(state.images.begin());
                 state.active_image = 0;
                 choose(0);
                 check("a row whose image is gone lists the images afresh",
                       frame_->displayed_page_ == PreviewKey{spread->source_path, 0, 1} &&
                           frame_->sidebar_pages_.size() == 2 &&
                           !frame_->sidebar_timer_.IsRunning());
             }});
        steps_.push_back({"a page whose source goes missing", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({photograph("missing-later.png")});
                              choose(0);
                          }});
        steps_.push_back(
            {"undo while the page's source is missing", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 fs::remove(image.document->source_path);
                 frame_->missing_sources_.insert(image.document->source_path);
                 frame_->setPagesEnabled({previewKey(image)}, false);
                 check("the page is disabled", !frame_->document_->state.current().pageEnabled(0));
                 frame_->stepHistory(false);
             }});
        steps_.push_back({"undo restores the page whose source is missing", [] {},
                          [this] { return idle(); },
                          [this] {
                              check("Undo restores a page whose source is missing",
                                    frame_->document_->state.current().pageEnabled(0) &&
                                        frame_->history_.canRedo());
                              frame_->stepHistory(true);
                          }});
        steps_.push_back({"redo restores the page whose source is missing", [] {},
                          [this] { return idle(); },
                          [this] {
                              check("Redo restores a page whose source is missing",
                                    !frame_->document_->state.current().pageEnabled(0) &&
                                        frame_->history_.canUndo());
                              frame_->missing_sources_.clear();
                          }});
        steps_.push_back(
            {"missing sources: a photograph gone during its correction", [] {},
             [this] { return idle(); },
             [this] {
                 const auto path = folder_ / "ejected.png";
                 cv::imwrite(path.string(), cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 engine::ImportSettings settings;
                 settings.analysis.page_count = 1;
                 settings.analysis.orientation = 0;
                 engine::PipelineCallbacks callbacks;
                 bool removed = false;
                 callbacks.cancelled = [&] {
                     removed = removed || fs::remove(path);
                     return false;
                 };
                 const auto corrected = engine::correctImage(engine::readImage(path, 0, 0),
                                                             {path, 0}, settings, callbacks);
                 const auto gone = corrected.document;
                 check("the photograph went during its correction, which kept its pixels",
                       removed && !gone->pixel_store);
                 beginProject({}, {path});
                 choose(0);
                 auto *document = frame_->document_;
                 auto &state = document->state;
                 auto update = std::make_shared<ImportUpdate>();
                 update->kind = ImportUpdate::Kind::Corrected;
                 update->source = sourceKey(*gone);
                 update->image = corrected;
                 update->layer_crops = state.layer_crops;
                 update->synthesize_paper = synthesize_paper_preference;
                 update->source_unavailable =
                     engine::unavailableSourceWarning(path, engine::checkSource(path));
                 frame_->mergeCorrectedImport(*update);
                 check("the photograph gone during its correction joins the project, missing",
                       state.imageOf(sourceKey(*gone)).has_value() &&
                           frame_->sourceIsMissing(gone->source_path) &&
                           frame_->displayed_page_ == previewKey(state.current()) &&
                           !frame_->canvas_->hasImage());
                 check("a warning names the photograph and why, in the program's words",
                       std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                   [](const ShownWarning &warning) {
                                       return warning.subject == "ejected.png" &&
                                              warning.english.find("can no longer be found") !=
                                                  std::string::npos;
                                   }));
                 bool saved = true;
                 try {
                     engine::saveProject(folder_ / "ejected.dewarper", frame_->snapshot());
                 } catch (const std::exception &) {
                     saved = false;
                 }
                 frame_->recovery_timer_.Stop();
                 frame_->writeRecovery();
                 dewarper::gui::ProjectWriter::waitForAll();
                 const bool recovered = fs::exists(frame_->recoveryFile());
                 document->Modify(false);
                 dewarper::gui::ProjectWriter::waitForAll();
                 check("the project, and its recovery file, save without the photograph",
                       saved && recovered);
             }});
        steps_.push_back({"missing sources: an import whose photograph has gone", [] {},
                          [this] { return idle(); },
                          [this] {
                              const auto gone = folder_ / "gone-before-import.png";
                              beginProject({}, {gone});
                              dewarper::gui::Task task;
                              task.kind = dewarper::gui::TaskKind::Correction;
                              task.source = gone;
                              gone_task_ = frame_->tasks_.add(task);
                              frame_->startTask(gone_task_);
                          }});
        steps_.push_back(
            {"missing sources: the import's photograph is missing, as its warning says", [] {},
             [this] {
                 const auto *task = frame_->tasks_.find(gone_task_);
                 return idle() && task && task->state == dewarper::gui::TaskState::Failed;
             },
             [this] {
                 const auto gone = folder_ / "gone-before-import.png";
                 check("an import whose photograph has gone leaves it missing, not failed",
                       frame_->sourceIsMissing(gone) && !frame_->failed_imports_.count({gone, 0}) &&
                           std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                       [](const ShownWarning &warning) {
                                           return warning.subject == "gone-before-import.png" &&
                                                  warning.english.find("can no longer be found") !=
                                                      std::string::npos;
                                       }));
                 frame_->tasks_.clear();
                 frame_->missing_sources_.clear();
             }});
        steps_.push_back({"a failed image: a file that is no picture", [] {},
                          [this] { return idle(); },
                          [this] {
                              const auto broken = folder_ / "no-picture.png";
                              std::ofstream(broken) << "no picture at all";
                              beginProject({}, {broken});
                              frame_->image_list_->selectOnly(0);
                              frame_->selectImage();
                              dewarper::gui::Task task;
                              task.kind = dewarper::gui::TaskKind::Correction;
                              task.source = broken;
                              unreadable_task_ = frame_->tasks_.add(task);
                              frame_->startTask(unreadable_task_);
                          }});
        steps_.push_back(
            {"a failed image says why, under one name", [] {},
             [this] {
                 const auto *task = frame_->tasks_.find(unreadable_task_);
                 return idle() && task && task->state == dewarper::gui::TaskState::Failed;
             },
             [this] {
                 const SourceKey key{folder_ / "no-picture.png", 0};
                 const auto failure = frame_->failed_imports_.find(key);
                 check("a failed image's reason is kept", failure != frame_->failed_imports_.end());
                 const auto reason = displayText(failure->second.text());
                 frame_->updateCorrectPanel();
                 check(
                     "the panel above a failed image says why it could not be corrected",
                     frame_->correct_panel_->IsShown() &&
                         frame_->correct_message_->GetLabel() ==
                             wxString::Format(_("This image could not be corrected: %s"), reason));
                 check("the image list calls it what the panel does",
                       frame_->pendingSidebarCaption(*frame_->pendingImage(key)) ==
                           _("Could not be corrected"));
                 check("the Queue calls it the same, with why",
                       dewarper::gui::TaskWindow::shownState(*frame_->tasks_.find(unreadable_task_),
                                                             false)
                               .first ==
                           wxString::Format(_("Could not be corrected: %s"),
                                            wxString::FromUTF8(failure->second.line().c_str())));
                 check("Warnings give the image and why",
                       std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                   [&](const ShownWarning &warning) {
                                       return warning.subject == "no-picture.png" &&
                                              warning.text == reason;
                                   }));
                 check("its warning, naming its path, does not name it again",
                       reason.Contains("no-picture.png") &&
                           std::any_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                       [&](const ShownWarning &warning) {
                                           return warning.subject == "no-picture.png" &&
                                                  warning.line() == reason;
                                       }));
                 frame_->tasks_.clear();
                 frame_->failed_imports_.clear();
             }});
        steps_.push_back(
            {"an older project's image whose source changed is corrected again",
             [this] {
                 const auto source = folder_ / "older-changed.png";
                 const auto file = folder_ / "older-changed.dewarper";
                 cv::imwrite(source.string(),
                             cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 engine::AnalysisOptions options;
                 options.page_count = 1;
                 options.orientation = 0;
                 engine::Project older;
                 older.images.emplace_back(
                     std::make_shared<engine::Document>(engine::openDocument(source, options)));
                 engine::saveProject(file, older);
                 auto saved = engine::readProjectJson(file);
                 for (const char *key : {"content_fingerprint", "content_fingerprint_algorithm"})
                     saved["images"][0]["document"]["source"].erase(key);
                 engine::writeProjectJson(file, saved);
                 const auto opened = engine::loadProject(file, {}, {}, {},
                                                         engine::ProjectGeometryValidation::OnUse);
                 cv::imwrite(source.string(),
                             cv::Mat(300, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({opened.images.at(0).document});
                 choose(0);
             },
             [this] {
                 const auto &state = frame_->document_->state;
                 return idle() && state.pending_images.empty() && state.images.size() == 1 &&
                        engine::sourceSize(*state.images[0].document) == cv::Size(240, 300);
             },
             [this] {
                 std::size_t said = 0, others = 0;
                 for (const auto &warning : frame_->warnings_)
                     if (warning.subject == "older-changed.png") {
                         ++(warning.english ==
                                    "Image apparently changed. Automatically recorrected."
                                ? said
                                : others);
                         std::printf("SELF-TEST NOTE: warning: %s\n",
                                     warning.line().utf8_str().data());
                     }
                 check("an older project's changed image is corrected again, with its warning",
                       said == 1 && others == 0);
                 auto &state = frame_->document_->state;
                 const auto corrected = state.images[0].document;
                 frame_->correctChangedImageAgain(sourceKey(*corrected));
                 check("an image corrected again keeps that correction",
                       state.pending_images.empty() && state.images.size() == 1 &&
                           state.images[0].document == corrected);
             }});
        const auto changedWording = [](const std::string &name) {
            return displayText(
                engine::Message("%s has changed since it was corrected; remove it and add it again",
                                name)
                    .text());
        };
        const auto changedPhoto = [this, changedWording](const std::string &name) {
            return std::any_of(
                changed_photos_->warnings_.begin(), changed_photos_->warnings_.end(),
                [&](const ShownWarning &warning) {
                    return warning.image && warning.image->source.first.filename() == name &&
                           warning.image->page == std::optional<std::size_t>(0) &&
                           warning.subject == wxString::FromUTF8(name) &&
                           warning.english ==
                               name + " has changed since it was corrected; remove it and add "
                                      "it again" &&
                           warning.line() == changedWording(name);
                });
        };
        steps_.push_back(
            {"a project whose photos changed, that of its first page too", [] {},
             [this] { return idle(); },
             [this] {
                 const auto photo = [this](const std::string &name, int shade) {
                     const auto file = folder_ / name;
                     cv::imwrite(file.string(), cv::Mat(320, 240, CV_8UC3, cv::Scalar::all(shade)));
                     return file;
                 };
                 engine::AnalysisOptions options;
                 options.page_count = 1;
                 options.orientation = 0;
                 engine::Project project;
                 for (const auto &[name, shade] :
                      {std::pair{"changed-a.png", 240}, std::pair{"changed-b.png", 235}})
                     project.images.emplace_back(std::make_shared<engine::Document>(
                         engine::openDocument(photo(name, shade), options)));
                 const auto file = folder_ / "changed-photos.dewarper";
                 engine::saveProject(file, project);
                 photo("changed-a.png", 200);
                 photo("changed-b.png", 195);
                 changed_photos_ = openedFrom(displayPath(file));
                 check("a window opens for the project", changed_photos_.get() != nullptr);
             }});
        steps_.push_back(
            {"a project whose photos changed opens, on a page that says so", [] {},
             [this, changedPhoto] {
                 return !changed_photos_ ||
                        (!changed_photos_->loadingProject() && idle() &&
                         (changed_photos_->document_->state.images.empty() ||
                          (changedPhoto("changed-a.png") && changedPhoto("changed-b.png"))));
             },
             [this, changedPhoto, changedWording] {
                 check("the project's window stays", changed_photos_.get() != nullptr);
                 std::printf("SELF-TEST NOTE: status: %s\n",
                             changed_photos_->GetStatusBar()->GetStatusText().utf8_str().data());
                 bool alerted = !changed_photos_->waiting_alerts_.empty();
#ifdef __WXOSX__
                 const auto alert = dewarper::gui::selfTestSheetText(changed_photos_.get());
                 if (!alert.empty()) {
                     std::printf("SELF-TEST NOTE: alert: %s\n", alert.c_str());
                     dewarper::gui::selfTestSnapshotSheet(
                         changed_photos_.get(), (folder_ / "changed-photos-alert.png").string());
                     alerted = true;
                 }
#endif
                 auto &state = changed_photos_->document_->state;
                 check("a project opens though the photo of the page it opens on changed",
                       state.images.size() == 2 && !alerted);
                 const auto opening = sourceKey(*state.current().document);
                 check("it opens on that page, showing no picture of it",
                       opening.first.filename() == "changed-a.png" &&
                           !changed_photos_->canvas_->hasImage());
                 check("that page says its photo changed, as another such page does",
                       changedPhoto("changed-a.png") && changedPhoto("changed-b.png"));
                 const auto status = changed_photos_->GetStatusBar()->GetStatusText();
                 check("the status bar names the photo once",
                       status == changedWording("changed-a.png") ||
                           status == changedWording("changed-b.png"));
#ifdef __WXOSX__
                 check("the project pictured",
                       dewarper::gui::selfTestSnapshot(
                           changed_photos_.get(), false,
                           (folder_ / "changed-photos-window.png").string()));
#endif
                 changed_photos_->removeSources({opening});
                 check("its image can be removed, and its warning with it",
                       state.images.size() == 1 && !changedPhoto("changed-a.png") &&
                           changedPhoto("changed-b.png"));
                 changed_photos_->document_->discard_changes = true;
                 changed_photos_->Close();
             }});
        steps_.push_back({"a project whose photos changed closes", [] {},
                          [this] { return !changed_photos_ && idle(); }, [] {}});
        steps_.push_back(
            {"add images to a project of waiting images", [] {}, [this] { return idle(); },
             [this] {
                 const auto waiting = folder_ / "z-waiting.png", added = folder_ / "a-added.png";
                 for (const auto &file : {waiting, added})
                     cv::imwrite(file.string(),
                                 cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({}, {engine::comparablePath(waiting)});
                 choose(0);
                 const PreviewKey shown{engine::comparablePath(waiting), 0, 0};
                 const auto marker = frame_->history_.marker();
                 wxArrayString paths;
                 paths.Add(displayPath(added));
                 frame_->tasks_.setPaused(true);
                 frame_->addImages(paths);
                 check("adding images to waiting ones is an undo step",
                       frame_->history_.marker() != marker &&
                           frame_->history_.undoAction() == _("Add Image"));
                 check("the waiting image on display stays on display",
                       frame_->displayed_page_ == shown &&
                           frame_->document_->state.pending_images.size() == 2);
                 frame_->tasks_.clear();
                 frame_->tasks_.setPaused(false);
             }});
        steps_.push_back(
            {"the spinner stops once the page on display is corrected",
             [this] {
                 wxArrayString paths;
                 for (const auto *name : {"spinner-1.png", "spinner-2.png"}) {
                     const auto file = folder_ / name;
                     cv::imwrite(file.string(),
                                 cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                     paths.Add(displayPath(file));
                 }
                 beginProject({});
                 frame_->addImages(paths);
             },
             [this] { return frame_->document_->state.pending_images.empty() && idle(); },
             [this] {
                 check("the imported page on display is corrected",
                       frame_->document_->state.images.size() == 2 &&
                           !frame_->selectedPendingImage() && frame_->canvas_->hasImage());
                 check("the spinner stops once the page on display is corrected",
                       !frame_->canvas_->selfTestSpinning());
             }});
        const auto images_held = [this] {
            wxArrayString paths;
            for (const auto *name : {"held-1.png", "held-2.png"}) {
                const auto file = folder_ / name;
                if (!fs::exists(file))
                    cv::imwrite(file.string(),
                                cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                paths.Add(displayPath(file));
            }
            return paths;
        };
        const auto pages_held = [this] {
            const auto file = folder_ / "held-pages.tif";
            if (!fs::exists(file)) {
                std::vector<cv::Mat> pages;
                for (int page = 0; page < 3; ++page) {
                    cv::Mat pixels(320, 240, CV_8UC3, cv::Scalar(240, 241, 242));
                    cv::putText(pixels, std::to_string(page + 1), {90, 180},
                                cv::FONT_HERSHEY_SIMPLEX, 3, {0, 0, 0}, 4);
                    pages.push_back(pixels);
                }
                cv::imwritemulti(file.string(), pages);
            }
            wxArrayString paths;
            paths.Add(displayPath(file));
            return paths;
        };
        steps_.push_back(
            {"pages added again: two images imported",
             [this, images_held] {
                 beginProject({});
                 frame_->addImages(images_held());
             },
             [this] { return frame_->document_->state.pending_images.empty() && idle(); },
             [this] {
                 check("the images to add again are in the project",
                       frame_->document_->state.images.size() == 2);
             }});
        steps_.push_back({"pages added again: images already in the project", [] {},
                          [this] { return idle() && !frame_->sidebar_timer_.IsRunning(); },
                          [this, images_held] {
                              choose(0);
                              const auto marker = frame_->history_.marker();
                              frame_->addImages(images_held());
                              const auto &state = frame_->document_->state;
                              check("images already in the project are left out",
                                    state.images.size() == 2 && state.pending_images.empty() &&
                                        frame_->history_.marker() == marker);
                              check("the list shows each image once",
                                    frame_->sidebar_pages_.size() == 2 &&
                                        frame_->sidebar_order_.size() == 2);
                              check("the status bar says they are in the project already",
                                    frame_->GetStatusBar()->GetStatusText() ==
                                        _("The images are already in the project."));
                          }});
        steps_.push_back(
            {"pages added again: a TIFF page removed",
             [this, pages_held] {
                 beginProject({});
                 frame_->addImages(pages_held());
             },
             [this] { return frame_->document_->state.pending_images.empty() && idle(); },
             [this, pages_held] {
                 const auto &state = frame_->document_->state;
                 check("the TIFF's three pages are in the project", state.images.size() == 3);
                 for (const auto &image : state.images)
                     if (image.document->source_frame == 1) {
                         frame_->removeSources({engine::sourceKey(*image.document)});
                         break;
                     }
                 check("the TIFF's second page is removed", state.images.size() == 2);
                 frame_->addImages(pages_held());
                 check("only the removed page waits to come back",
                       state.pending_images.size() == 1 && state.pending_images[0].frame == 1);
             }});
        steps_.push_back(
            {"pages added again: the removed TIFF page comes back alone", [] {},
             [this] {
                 return frame_->document_->state.pending_images.empty() && idle() &&
                        !frame_->sidebar_timer_.IsRunning();
             },
             [this, pages_held] {
                 const auto &state = frame_->document_->state;
                 std::set<std::size_t> frames;
                 for (const auto &image : state.images)
                     frames.insert(image.document->source_frame);
                 check("the TIFF's pages are each in the project once",
                       state.images.size() == 3 && frames == std::set<std::size_t>{0, 1, 2});
                 check("the list shows each page once",
                       frame_->sidebar_pages_.size() == 3 && frame_->sidebar_order_.size() == 3);
                 frame_->addImages(pages_held());
                 check("the TIFF added once more is left out",
                       state.pending_images.empty() && state.images.size() == 3);
             }});
        steps_.push_back(
            {"pages added again: a waiting TIFF page removed", [] {}, [this] { return idle(); },
             [this, pages_held] {
                 beginProject({});
                 frame_->tasks_.setPaused(true);
                 const auto paths = pages_held();
                 const auto source = engine::comparablePath(folder_ / "held-pages.tif");
                 auto &state = frame_->document_->state;
                 for (const std::size_t frame : {std::size_t{0}, std::size_t{2}})
                     state.pending_images.push_back({source, frame, 3, true});
                 frame_->addImages(paths);
                 check("only the removed waiting page waits to be inspected again",
                       state.pending_images.size() == 3 &&
                           std::count_if(state.pending_images.begin(), state.pending_images.end(),
                                         [](const auto &image) {
                                             return !image.inspected && image.frame == 1;
                                         }) == 1);
                 ImportUpdate update{ImportUpdate::Kind::Inspected};
                 update.source = {source, 1};
                 update.frames = {0, 1, 2};
                 frame_->applyInspection(update);
                 std::set<std::size_t> frames;
                 for (const auto &image : state.pending_images)
                     frames.insert(image.frame);
                 check("its inspection adds back only the removed waiting page",
                       state.pending_images.size() == 3 &&
                           frames == std::set<std::size_t>{0, 1, 2} &&
                           std::all_of(state.pending_images.begin(), state.pending_images.end(),
                                       [](const auto &image) { return image.inspected; }));
                 frame_->tasks_.clear();
                 frame_->tasks_.setPaused(false);
                 beginProject({});
             }});
        steps_.push_back(
            {"many images: added, all of them exported at once",
             [this] {
                 manyPages(0, manyCount());
                 beginProject({});
                 exportTo("exports-many");
                 wxArrayString folder;
                 folder.Add(displayPath(folder_ / "many"));
                 frame_->addImages(folder);
                 frame_->exportAllImages();
                 many_export_ =
                     frame_->export_batches_.empty() ? nullptr : frame_->export_batches_.back();
             },
             [this] {
                 progressNote();
                 return manyProgress() >= 3 && !frame_->sidebar_timer_.IsRunning();
             },
             [this] {
                 const auto &state = frame_->document_->state;
                 check("the export of all of them waits for them", many_export_ != nullptr);
                 check("the images each once, corrected or waiting",
                       state.images.size() + state.pending_images.size() == manyCount() &&
                           pagesOnce());
             }});
        whileProgressing("many images: correcting the first ones", 15,
                         [this] { return frame_->document_->state.images.size() >= 5; });
        steps_.push_back(
            {"many images: edited while they import",
             [this] {
                 auto &state = frame_->document_->state;
                 check("five images corrected to edit",
                       state.images.size() >= 5 && !state.pending_images.empty());
                 many_rotated_ = state.pending_images.back().key();
                 frame_->rotatePages({{many_rotated_.first, many_rotated_.second, 0}}, 1);
                 many_cropped_ = sourceKey(*state.images[0].document);
                 choose(rowOf(many_cropped_));
                 frame_->chooseCropMode(1);
                 many_disabled_ = sourceKey(*state.images[1].document);
                 frame_->setPagesEnabled({{many_disabled_.first, many_disabled_.second, 0}}, false);
                 many_recorrected_ = sourceKey(*state.images[2].document);
                 choose(rowOf(many_recorrected_));
                 chooseItem(frame_->crinkle_setting_,
                            frame_->crinkle_setting_->GetSelection() == 1 ? 2 : 1);
             },
             [this] {
                 progressNote();
                 return !frame_->busy_ && !frame_->sidebar_timer_.IsRunning();
             },
             [this] {
                 const auto &state = frame_->document_->state;
                 check("the images still each once",
                       state.images.size() + state.pending_images.size() == manyCount() &&
                           pagesOnce());
             }});
        steps_.push_back(
            {"many images: some removed, the removal undone",
             [this] {
                 auto &state = frame_->document_->state;
                 many_removed_.clear();
                 for (const auto &image : state.pending_images)
                     if (many_removed_.size() < 3 && image.key() != many_rotated_)
                         many_removed_.push_back(image.key());
                 for (const auto &image : state.images) {
                     const auto key = sourceKey(*image.document);
                     if (many_removed_.size() < 5 && key != many_cropped_ &&
                         key != many_disabled_ && key != many_recorrected_)
                         many_removed_.push_back(key);
                 }
                 frame_->removeSources(many_removed_);
                 check("five images removed",
                       many_removed_.size() == 5 &&
                           state.images.size() + state.pending_images.size() == manyCount() - 5);
                 frame_->stepHistory(false);
             },
             [this] {
                 progressNote();
                 return !frame_->busy_ && !frame_->sidebar_timer_.IsRunning();
             },
             [this] {
                 const auto &state = frame_->document_->state;
                 const bool back = std::all_of(
                     many_removed_.begin(), many_removed_.end(), [&](const SourceKey &key) {
                         return state.imageOf(key).has_value() || frame_->pendingImage(key);
                     });
                 check("the removal undone brings the five back, each once",
                       back && state.images.size() + state.pending_images.size() == manyCount() &&
                           pagesOnce());
             }});
        steps_.push_back({"many images: added again, and more",
                          [this] {
                              wxArrayString folder;
                              folder.Add(displayPath(folder_ / "many"));
                              frame_->addImages(folder);
                              check("the folder added again adds nothing",
                                    frame_->document_->state.images.size() +
                                            frame_->document_->state.pending_images.size() ==
                                        manyCount());
                              frame_->addImages(manyPages(manyCount(), manyCount() + 5));
                          },
                          [this] {
                              progressNote();
                              return !frame_->busy_ && !frame_->sidebar_timer_.IsRunning();
                          },
                          [this] {
                              const auto &state = frame_->document_->state;
                              const bool once = pagesOnce();
                              check("five more images, each once, corrected or waiting",
                                    state.images.size() + state.pending_images.size() ==
                                            manyCount() + 5 &&
                                        once);
                          }});
        whileProgressing("many images: still correcting", 40, [this] {
            return frame_->document_->state.pending_images.empty() && idle();
        });
        steps_.push_back({"many images: all corrected, the export done", [] {},
                          [this] {
                              return frame_->document_->state.pending_images.empty() && idle() &&
                                     !frame_->sidebar_timer_.IsRunning();
                          },
                          [this] {
                              const auto &state = frame_->document_->state;
                              const auto folder = folder_ / "exports-many";
                              const auto files = static_cast<std::size_t>(std::distance(
                                  fs::directory_iterator(folder), fs::directory_iterator()));
                              std::cerr << "SELF-TEST NOTE: many images: " << state.images.size()
                                        << " corrected, export " << many_export_->count
                                        << " exported, " << many_export_->skipped << " skipped, "
                                        << many_export_->files.size() << " files listed, " << files
                                        << " files in its folder\n";
                              check("all the images corrected, each once",
                                    state.images.size() == manyCount() + 5 && pagesOnce());
                              check("the export wrote each file once, as it listed them",
                                    many_export_->files.size() == files &&
                                        std::set<fs::path>(many_export_->files.begin(),
                                                           many_export_->files.end())
                                                .size() == files);
                              check("the disabled image was not exported",
                                    exportsOf(folder, many_disabled_).empty());
                              const auto rotated = exportsOf(folder, many_rotated_);
                              const auto upright = exportsOf(folder, many_recorrected_);
                              check("the turned image and another were exported once each",
                                    rotated.size() == 1 && upright.size() == 1);
                              const auto size = [](const fs::path &file) {
                                  return cv::imread(file.string(), cv::IMREAD_UNCHANGED).size();
                              };
                              const auto turned = size(rotated[0]), other = size(upright[0]);
                              check("the image turned while it waited was exported turned",
                                    turned.width > turned.height && other.height > other.width);
                              many_expected_ = files;
                          }});
        steps_.push_back({"a page mode change from two pages to one", [] {},
                          [this] { return idle(); },
                          [this] {
                              beginProject({photograph("mode-spread.png", 2)});
                              choose(0);
                              frame_->pages_setting_->SetSelection(1);
                              frame_->selectPageMode();
                          }});
        steps_.push_back(
            {"rotate while the page mode changes", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 check("the photograph is one page", image.document->pages.size() == 1);
                 frame_->pages_setting_->SetSelection(2);
                 frame_->selectPageMode();
                 check("the page mode changes in the background",
                       !frame_->busy_ && !frame_->document_->state.corrections.empty());
                 frame_->rotateExport(1);
             }});
        steps_.push_back({"a rotation made while the page mode changed stays with its mode", [] {},
                          [this] { return idle(); },
                          [this] {
                              const auto &image = frame_->document_->state.current();
                              check("the photograph is two pages",
                                    image.document->pages.size() == 2);
                              check("the rotation made meanwhile stays with the page as one page",
                                    image.one_page && image.one_page->page_rendering.size() == 1 &&
                                        image.one_page->page_rendering[0].quarter_turns == 1);
                          }});
        steps_.push_back(
            {"a Quit that stops after Discard Changes", [] {}, [this] { return idle(); },
             [this] {
                 beginProject({photograph("discarded.png")});
                 choose(0);
                 auto *document = frame_->document_;
                 frame_->setPagesEnabled({previewKey(document->state.current())}, false);
                 document->discard_changes = true;
                 document->presenting_dialog = true;
                 const bool closed = application().closeAllDocuments();
                 document->presenting_dialog = false;
                 check("a Quit that stops keeps the edits and forgets Discard Changes",
                       !closed && document->IsModified() && !document->discard_changes);
             }});
        steps_.push_back(
            {"close with an export size typed", [] {}, [this] { return idle(); },
             [this] {
                 beginProject({photograph("typed.png")});
                 choose(0);
                 auto *document = frame_->document_;
                 document->Modify(false);
                 frame_->scale_setting_->setCanonicalValue("1.75");
                 frame_->export_sizing_timer_.Stop();
                 const auto scale = [document] {
                     return document->state.current().renderOptions(0).scale;
                 };
                 check("the typed scale waits", scale() == 1. && !document->IsModified());
                 document->discard_changes = true;
                 const bool closes = document->OnSaveModified();
                 document->discard_changes = false;
                 check("closing applies the typed scale, which Discard Changes discards",
                       closes && scale() == 1.75 && !document->IsModified());
             }});
        steps_.push_back({"close with nothing typed", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({photograph("untouched.png")});
                              choose(0);
                              auto *document = frame_->document_;
                              auto &state = document->state;
                              state.drafts.erase(state.draftKey());
                              frame_->updateSettings();
                              document->Modify(false);
                              frame_->applyTypedFields();
                              check("fields showing the page's own size are nothing typed",
                                    !document->IsModified() &&
                                        !state.drafts.count(state.draftKey()));
                              frame_->scale_setting_->setCanonicalValue("1.00");
                              frame_->applyTypedFields();
                              check("a new spelling of the page's size is still typed",
                                    document->IsModified() && state.drafts.count(state.draftKey()));
                              document->Modify(false);
                          }});
        steps_.push_back({"edit the crop of a fresh page", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({photograph("crop-padding.png")});
                              choose(0);
                              frame_->beginCropEditing();
                          }});
        steps_.push_back(
            {"the crop editor's padding", [] {},
             [this] { return frame_->canvas_->showsCropEditor() && idle(); },
             [this] {
                 auto *canvas = frame_->canvas_;
                 auto &editor = *frame_->crop_editing_->editor;
                 auto setup = editor.setup();
                 const int margin = setup.margin;
                 setup.margin = 0;
                 editor.update(setup);
                 const auto padding = canvas->selfTestPadding();
                 setup.margin = margin;
                 editor.update(setup);
                 const auto view = canvas->selfTestAvailableSize();
                 const double canvas_margin = dipPixels(canvas, 24);
                 const auto beyond =
                     padding - wxSize(static_cast<int>(canvas_margin + view.x / 2.),
                                      static_cast<int>(canvas_margin + view.y / 2.));
                 check("the crop editor pads the image by the canvas margin and half the view",
                       beyond.x >= 0 && beyond.x <= 1 && beyond.y >= 0 && beyond.y <= 1);
                 frame_->finishCropEditing(false);
             }});
        steps_.push_back({"a failed save's alert waits for the sheet showing", [] {},
                          [this] { return idle(); },
                          [this] {
                              auto *document = frame_->document_;
                              document->presenting_dialog = true;
                              frame_->showSaveFailed(engine::WriteError::Reason::DiskFull, {});
                              check("a failed save's alert waits while another sheet shows",
                                    frame_->waiting_alerts_.size() == 1);
#ifndef __WXOSX__
                              frame_->waiting_alerts_.clear();
#endif
                              document->presenting_dialog = false;
                          }});
#ifdef __WXOSX__
        steps_.push_back(
            {"a failed save's alert shows once the sheet has ended", []{},
             [this] { return !dewarper::gui::selfTestSheetText(frame_).empty(); },
             [this] {
                 const auto text = wxString::FromUTF8(dewarper::gui::selfTestSheetText(frame_));
                 check("the failed save's alert shows, with its cause",
                       frame_->waiting_alerts_.empty() &&
                           text.Contains(_("An error occurred and the project was not saved.")) &&
                           text.Contains(_("The disk is full.")));
                 check("the failed save's alert pictured",
                       dewarper::gui::selfTestSnapshotSheet(
                           frame_, (folder_ / "save-failed-alert.png").string()));
                 dewarper::gui::selfTestEndSheet(frame_);
             }});
        steps_.push_back({"a failed save's alert ended", []{},
                          [this] { return !frame_->document_->presenting_dialog && idle(); },
                          [this] {
                              check("no alert is left waiting or showing",
                                    frame_->waiting_alerts_.empty() &&
                                        dewarper::gui::selfTestSheetText(frame_).empty());
                          }});
#endif
        const auto unopened = [this](const std::string &name,
                                     std::function<void(const fs::path &)> write,
                                     std::function<wxString()> reason, bool updater = false,
                                     bool newer = false) {
            const auto path = [this, name] { return folder_ / (name + ".dewarper"); };
            const auto opening = "a project that cannot be opened (" + name + ")";
            steps_.push_back(
                {opening, [] {}, [this] { return idle(); },
                 [this, path, write, updater] {
#if DEWARPER_UPDATER
                     dewarper::gui::updates::self_test_updater_ready = updater;
                     dewarper::gui::updates::self_test_update_checks = 0;
#else
                     (void)updater;
#endif
                     write(path());
                     documents_before_ = application().manager()->GetDocuments().GetCount();
                     unopened_ = openedFrom(displayPath(path()));
                     check("a window opens for the project", unopened_.get() != nullptr);
#ifdef __WXGTK__
                     unopened_->document_->presenting_dialog = true;
#endif
                 }});
            const auto alerted = [this, path, reason](const wxString &text) {
                return text.Contains(wxString::Format(_(L"The project “%s” could not be opened."),
                                                      displayName(path()))) &&
                       text.Contains(reason());
            };
#ifdef __WXOSX__
            steps_.push_back(
                {opening + ": the alert", []{},
                 [this] {
                     return unopened_ && !dewarper::gui::selfTestSheetText(unopened_.get()).empty();
                 },
                 [this, name, alerted, offered = kUpdatesBuilt && updater && newer] {
                     check("the alert says the project could not be opened, and why: " + name,
                           alerted(wxString::FromUTF8(
                               dewarper::gui::selfTestSheetText(unopened_.get()))));
                     check("the alert pictured: " + name,
                           dewarper::gui::selfTestSnapshotSheet(
                               unopened_.get(), (folder_ / (name + "-alert.png")).string()));
                     const auto ok = _("OK").utf8_string(),
                                update = _(L"Check for Updates…").utf8_string();
                     std::vector<std::pair<std::string, bool>> buttons{{ ok, true }};
                     if (offered)
                         buttons.emplace_back(update, false);
                     for (const auto &[title, default_button] :
                          dewarper::gui::selfTestSheetButtons(unopened_.get()))
                         std::printf("SELF-TEST NOTE: the alert's button \"%s\"%s\n", title.c_str(),
                                     default_button ? ", the default" : "");
                     check(offered ? "the alert offers Check for Updates beside OK, the default"
                                   : "the alert offers OK alone: " + name,
                           dewarper::gui::selfTestSheetButtons(unopened_.get()) == buttons);
                     if (offered)
                         check("Check for Updates is pressed",
                               dewarper::gui::selfTestPressSheetButton(unopened_.get(), update));
                     else
                         dewarper::gui::selfTestEndSheet(unopened_.get());
                 }});
#elif defined(__WXMSW__)
            steps_.push_back(
                {opening + ": the alert", []{}, [] { return shownTaskDialog() != nullptr; },
                 [this, name, alerted, offered = kUpdatesBuilt && updater && newer] {
                     const auto dialog = shownTaskDialog();
                     wxString text;
                     std::vector<std::pair<wxString, int>> buttons;
                     for (const auto &item : dialogItems(dialog))
                         if (item.kind.IsSameAs("Button", false))
                             buttons.emplace_back(item.text, item.id);
                         else
                             text += item.text + "\n";
                     check("the alert says the project could not be opened, and why: " + name,
                           alerted(text));
                     check("the alert pictured: " + name,
                           pictureWindow(dialog, folder_ / (name + "-alert.png")));
                     std::vector<std::pair<wxString, int>> expected{{ _("OK"), IDCANCEL }};
                     if (offered)
                         expected.emplace_back(_(L"Check for &Updates…"), IDHELP);
                     check(offered ? "the alert offers Check for Updates after OK, the default"
                                   : "the alert offers OK alone: " + name,
                           buttons == expected);
                     SendMessageW(dialog, TDM_CLICK_BUTTON, offered ? IDHELP : IDCANCEL, 0);
                 }});
#endif
#if defined(__WXOSX__) || defined(__WXMSW__)
            steps_.push_back(
                {opening + ": no window left", []{}, [this] { return !unopened_ && idle(); },
                 [this, name, offered = kUpdatesBuilt && updater && newer] {
                     check("no window is left for the project: " + name,
                           application().manager()->GetDocuments().GetCount() == documents_before_);
#if DEWARPER_UPDATER
                     check(offered ? "Check for Updates ran the updater's check"
                                   : "the updater's check did not run: " + name,
                           dewarper::gui::updates::self_test_update_checks == (offered ? 1 : 0));
                     dewarper::gui::updates::self_test_updater_ready = false;
#endif
                 }});
#else
            steps_.push_back(
                {opening + ": the alert", []{},
                 [this] { return unopened_ && !unopened_->waiting_alerts_.empty(); },
                 [this, name, alerted, newer] {
                     const auto alert = unopened_->waiting_alerts_.front();
                     check("the alert says the project could not be opened, and why: " + name,
                           alerted(alert.what + "\n" + alert.cause));
                     check("the alert knows whether a newer version saved the project: " + name,
                           alert.newer_project == newer);
                     unopened_->waiting_alerts_.clear();
                     unopened_->document_->presenting_dialog = false;
                     unopened_->Close();
#if DEWARPER_UPDATER
                     dewarper::gui::updates::self_test_updater_ready = false;
#endif
                 }});
#endif
        };
        const auto newer_project = [](const fs::path &path) {
            engine::writeProjectJson(path, {{"format", "dewarper-project"},
                                            {"version", 99},
                                            {"last_saved_with", "99.0"},
                                            {"images", nlohmann::json::array()}});
        };
        const auto newer_reason = [] {
            return displayText(engine::Message("It was saved by a newer version of Dewarper "
                                               "(%s). Update Dewarper to open it.",
                                               "99.0")
                                   .text());
        };
        unopened("newer", newer_project, newer_reason, false, true);
        unopened("newer-updatable", newer_project, newer_reason, true, true);
        unopened(
            "damaged", [](const fs::path &path) { std::ofstream(path) << "not a project at all"; },
            [] {
                return displayText(
                    engine::Message("The file is damaged, or is not a Dewarper project.").text());
            },
            true);
        unopened(
            "out-of-memory",
            [this](const fs::path &path) {
                engine::saveProject(path, frame_->snapshot());
                self_test_out_of_memory = true;
            },
            [] { return displayText(engine::describe(std::bad_alloc()).text()); });
        steps_.push_back(
            {"a project named by a relative path", [] {}, [this] { return idle(); },
             [this] {
                 const auto project = folder_ / "relative.dewarper";
                 engine::saveProject(project, frame_->snapshot());
                 const auto working = wxGetCwd();
                 wxSetWorkingDirectory(displayPath(folder_));
                 relative_ = openedFrom(displayPath(project.filename()));
                 wxSetWorkingDirectory(working);
                 check("a window opens for the project", relative_.get() != nullptr);
                 const auto opened = filePath(relative_->document_->GetFilename());
                 check("a project named by a relative path is known by its whole path",
                       opened.is_absolute() && fs::equivalent(opened, project) &&
                           filePath(application().manager()->GetHistoryFile(0)).is_absolute());
             }});
        steps_.push_back({"a project named by a relative path closes", [] {},
                          [this] { return relative_ && !relative_->loadingProject() && idle(); },
                          [this] {
                              relative_->document_->discard_changes = true;
                              relative_->Close();
                          }});
        steps_.push_back({"a project named by a relative path closed", [] {},
                          [this] { return !relative_ && idle(); }, [] {}});
        steps_.push_back({"a recovery of a project open as saved", [] {}, [this] { return idle(); },
                          [this] {
                              const auto project = folder_ / "twin.dewarper";
                              engine::saveProject(project, frame_->snapshot());
                              twin_ = openedFrom(displayPath(project));
                              check("a window opens for the project", twin_.get() != nullptr);
                          }});
        const auto twinRecovery = [this](const std::string &session) {
            const auto project = folder_ / "twin.dewarper";
            const auto file = folder_ / "twin-recoveries" / session / "twin.dewarper";
            fs::create_directories(file.parent_path());
            fs::copy_file(project, file, fs::copy_options::overwrite_existing);
            return dewarper::gui::Recovery{file, project, "twin"};
        };
        steps_.push_back(
            {"a recovery of a project open as saved is restored in its place", [] {},
             [this] { return twin_ && !twin_->loadingProject() && idle(); },
             [this, twinRecovery] {
                 auto *manager = application().manager();
                 const auto count = manager->GetDocuments().GetCount();
                 const auto kept = application().selfTestRestore({twinRecovery("a")});
                 auto *last = manager->GetDocuments().GetLast()->GetData();
                 restored_twin_ = static_cast<DewarperDocument *>(last)->editor();
                 check("a recovery of a project open as saved takes the place of its window",
                       kept.empty() && restored_twin_.get() != nullptr &&
                           restored_twin_.get() != twin_.get() &&
                           manager->GetDocuments().GetCount() == count &&
                           !manager->FindDocumentByPath(displayPath(folder_ / "twin.dewarper")));
             }});
        steps_.push_back(
            {"a recovery of a project whose window was edited waits", [] {},
             [this] { return restored_twin_ && !restored_twin_->loadingProject() && idle(); },
             [this, twinRecovery] {
                 auto *manager = application().manager();
                 const auto *twin =
                     manager->FindDocumentByPath(displayPath(folder_ / "twin.dewarper"));
                 check("the restored project has the one window of its file",
                       twin == restored_twin_->document_ && twin->IsModified());
                 const auto count = manager->GetDocuments().GetCount();
                 const auto kept = application().selfTestRestore({twinRecovery("b")});
                 check("a recovery of a project whose window was edited waits for the next launch",
                       kept.size() == 1 && manager->GetDocuments().GetCount() == count &&
                           restored_twin_.get() != nullptr);
                 restored_twin_->document_->discard_changes = true;
                 restored_twin_->Close();
             }});
        steps_.push_back({"a recovery of a project open as saved: closed", [] {},
                          [this] { return !restored_twin_ && !twin_ && idle(); }, [] {}});
        steps_.push_back(
            {"a closed window's export names", [] {}, [this] { return idle(); },
             [this] {
                 auto *window = openMemoryProject();
                 check("a window opens", window != nullptr);
                 const auto folder = folder_ / "exports-at-close";
                 fs::create_directories(folder);
                 auto names =
                     std::make_shared<engine::ExportNames>(window->document_->state, false);
                 names->reserve(folder / "page.tif");
                 auto batch = std::make_shared<ExportBatch>();
                 batch->plan.names = names;
                 window->export_names_ = std::move(names);
                 window->export_batches_.push_back(std::move(batch));
                 check("the export names hold a reservation", reservations(folder) == 1);
                 dewarper::gui::BackgroundJobs::self_test_hold_threads = true;
                 closed_exports_ = window;
                 window->Close();
             }});
        steps_.push_back({"a closed window's export names are released in the background", [] {},
                          [this] { return !closed_exports_; },
                          [this] {
                              const auto kept = reservations(folder_ / "exports-at-close");
                              dewarper::gui::BackgroundJobs::self_test_hold_threads = false;
                              check("closing a window leaves its export names to the background",
                                    kept == 1);
                          }});
        steps_.push_back({"a closed window's export names released", [] {},
                          [this] { return idle(); },
                          [this] {
                              check("the background releases a closed window's export names",
                                    reservations(folder_ / "exports-at-close") == 0);
                          }});
        steps_.push_back(
            {"an export that waited for corrections is planned", [] {}, [this] { return idle(); },
             [this] {
                 beginProject({photograph("waited-export.png")});
                 choose(0);
                 exportTo("exports-waited");
                 auto batch = std::make_shared<ExportBatch>();
                 batch->image = sourceKey(*frame_->document_->state.current().document);
                 batch->priority = kUrgentTask;
                 frame_->export_batches_.push_back(batch);
                 dewarper::gui::Task waiting;
                 waiting.kind = dewarper::gui::TaskKind::Export;
                 waiting.source = batch->image->first;
                 waiting.frame = batch->image->second;
                 waiting.priority = batch->priority;
                 waiting.requested = true;
                 waiting.batch = batch;
                 waiting.after_corrections = true;
                 frame_->startTask(frame_->tasks_.add(waiting));
                 frame_->updateProgress();
                 check("an export about to be planned keeps its progress",
                       frame_->exportProgress() && frame_->export_batches_.size() == 1);
                 waited_export_ = batch;
             }});
        steps_.push_back(
            {"the export that waited for corrections ends", [] {}, [this] { return idle(); },
             [this] {
                 check("the export that waited was planned and written",
                       waited_export_->plan.jobs.size() == 1 && waited_export_->count == 1);
                 waited_export_.reset();
             }});
        steps_.push_back({"export an image, whose names make reservations", [] {},
                          [this] { return idle(); },
                          [this] {
                              beginProject({photograph("reserved.png")});
                              choose(0);
                              exportTo("exports-reserved");
                              frame_->exportImage();
                              check("the export is under way",
                                    frame_->exportActive() && !frame_->export_batches_.empty());
                              reserving_export_ = frame_->export_batches_.back();
                          }});
        steps_.push_back(
            {"an export that ended leaves no reservations", [] {}, [this] { return idle(); },
             [this] {
                 std::size_t images = 0, reservations = 0;
                 for (const auto &entry : fs::directory_iterator(folder_ / "exports-reserved")) {
                     const auto name = entry.path().filename().u8string();
                     images += entry.path().extension() == ".tif";
                     reservations += name.rfind(".dewarper-reservations", 0) == 0;
                 }
                 check("the export wrote its image", images > 0);
                 check("an export that ended leaves no reservations in its folder",
                       reservations == 0 && !frame_->export_names_ &&
                           !reserving_export_->plan.names);
                 dewarper::gui::Task failed;
                 failed.kind = dewarper::gui::TaskKind::Export;
                 failed.source = reserving_export_->plan.jobs.at(0).image->document->source_path;
                 failed.batch = reserving_export_;
                 failed.requested = true;
                 const auto id = frame_->tasks_.add(failed);
                 frame_->tasks_.failed(id, "failed in the checks");
                 frame_->resumeTask(id);
             }});
        steps_.push_back(
            {"an image exported again leaves no reservations", [] {}, [this] { return idle(); },
             [this] {
                 std::size_t reservations = 0;
                 for (const auto &entry : fs::directory_iterator(folder_ / "exports-reserved"))
                     reservations +=
                         entry.path().filename().u8string().rfind(".dewarper-reservations", 0) == 0;
                 check("an image exported again after its export ended is written anew",
                       reserving_export_->count == 2);
                 check("an image exported again leaves no reservations", reservations == 0);
                 reserving_export_.reset();
             }});
        steps_.push_back(
            {"choose a waiting image while a job runs", [] {}, [this] { return idle(); },
             [this] {
                 const auto waiting = folder_ / "a-chosen-waiting.png";
                 cv::imwrite(waiting.string(),
                             cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({photograph("b-job-page.png")}, {waiting});
                 frame_->unchecked_sources_.insert(waiting);
                 choose(1);
                 frame_->setPagesEnabled({previewKey(frame_->document_->state.current())}, false);
                 frame_->stepHistory(false);
                 check("an undo takes effect at once",
                       !frame_->busy_ && frame_->document_->state.current().pageEnabled(0));
                 iq_job_held_ = true;
                 frame_->run(
                     [state = frame_->document_->state](const JobCallbacks &callbacks) {
                         while (iq_job_held_ && !callbacks.cancelled())
                             std::this_thread::sleep_for(std::chrono::milliseconds(2));
                         WorkerResult result;
                         result.state = state;
                         result.replace_state = true;
                         return result;
                     },
                     false);
                 check("the job runs", frame_->busy_);
                 choose(0);
                 check("a waiting image shows while the job runs",
                       frame_->displayed_page_ == PreviewKey{waiting, 0, 0});
                 iq_job_held_ = false;
             }});
        steps_.push_back({"a job that ends leaves the waiting image chosen meanwhile", [] {},
                          [this] { return idle(); },
                          [this] {
                              check("the waiting image chosen meanwhile stays on display",
                                    frame_->displayed_page_ ==
                                            PreviewKey{folder_ / "a-chosen-waiting.png", 0, 0} &&
                                        frame_->selectedPendingImage() &&
                                        frame_->document_->state.current().pageEnabled(0));
                              frame_->unchecked_sources_.clear();
                          }});
        steps_.push_back(
            {"disable the page on display with nothing selected", [] {}, [this] { return idle(); },
             [this] {
                 const auto first = photograph("a-toggled.png"),
                            second = photograph("b-toggled.png");
                 beginProject({first, second});
                 choose(0);
                 frame_->image_list_->DeselectAll();
                 const auto &state = frame_->document_->state;
                 const auto label = [this] {
                     wxUpdateUIEvent update(kTogglePage);
                     frame_->ProcessWindowEvent(update);
                     return update.GetEnabled() ? update.GetText() : wxString();
                 };
                 const auto toggle = [this] {
                     wxCommandEvent command(wxEVT_MENU, kTogglePage);
                     frame_->ProcessWindowEvent(command);
                 };
                 check("Disable Page names the page on display", label() == _("&Disable Page"));
                 toggle();
                 check("Disable Page disables the page on display",
                       !state.images[0].pageEnabled(0) && state.images[1].pageEnabled(0));
                 frame_->image_list_->Select(0);
                 frame_->image_list_->Select(1);
                 check("Enable Pages names the pages selected", label() == _("&Enable Pages"));
                 toggle();
                 check("Enable Pages enables the pages selected",
                       state.images[0].pageEnabled(0) && state.images[1].pageEnabled(0));
             }});
        auto chosen = std::make_shared<std::pair<int, std::uint64_t>>();
        steps_.push_back(
            {"choose the Import tab's choices already chosen", [] {}, [this] { return idle(); },
             [this, chosen] {
                 beginProject({photograph("chosen-again.png")});
                 choose(0);
                 const auto marker = frame_->history_.marker();
                 for (auto *control :
                      {frame_->pages_setting_, frame_->music_setting_, frame_->crinkle_setting_})
                     chooseItem(control, control->GetSelection());
                 check("the choices already chosen change nothing",
                       frame_->history_.marker() == marker &&
                           frame_->document_->state.corrections.empty());
                 const int music = frame_->music_setting_->GetSelection() == 2 ? 0 : 2;
                 chooseItem(frame_->music_setting_, music);
                 check("another choice applies at once, its correction pending",
                       !frame_->busy_ && !frame_->document_->state.corrections.empty() &&
                           frame_->history_.undoAction() == _("Content Type Change") &&
                           frame_->shownImportSettings().music == music);
                 *chosen = {music, marker};
             }});
        steps_.push_back({"a choice applied is one undo step", [] {}, [this] { return idle(); },
                          [this, chosen] {
                              const auto [music, marker] = *chosen;
                              check("the page has the choice applied",
                                    frame_->shownImportSettings().music == music &&
                                        frame_->music_setting_->GetSelection() == music);
                              check("the choice is one undo step",
                                    frame_->history_.marker() != marker &&
                                        frame_->history_.undoAction() == _("Content Type Change"));
                              frame_->stepHistory(false);
                          }});
        steps_.push_back({"undo takes the choice back", [] {}, [this] { return idle(); },
                          [this, chosen] {
                              check("one undo takes the choice back",
                                    frame_->history_.marker() == chosen->second &&
                                        frame_->shownImportSettings().music != chosen->first &&
                                        frame_->music_setting_->GetSelection() != chosen->first);
                          }});
        steps_.push_back({"cancel a change of import settings", [] {}, [this] { return idle(); },
                          [this, chosen] {
                              beginProject({photograph("canceled-change.png")});
                              choose(0);
                              const int crinkles = frame_->crinkle_setting_->GetSelection();
                              chooseItem(frame_->crinkle_setting_, crinkles == 1 ? 2 : 1);
                              check("the change applies at once, its correction pending",
                                    !frame_->document_->state.corrections.empty());
                              frame_->cancelWork();
                              *chosen = {crinkles, frame_->history_.marker()};
                          }});
        steps_.push_back({"a change canceled leaves the page's settings", [] {},
                          [this] { return idle(); },
                          [this, chosen] {
                              check("a change canceled leaves the page's settings shown",
                                    frame_->crinkle_setting_->GetSelection() == chosen->first &&
                                        frame_->shownImportSettings().crinkles == chosen->first &&
                                        frame_->history_.marker() == chosen->second);
                          }});
        const auto uncorrected_file = folder_ / "no-auto-correction.png";
        steps_.push_back(
            {"Correction type None: chosen for a waiting image",
             [this, uncorrected_file] {
                 cv::Mat pixels(900, 700, CV_8UC3, cv::Scalar(60, 70, 80));
                 const std::vector<cv::Point> page{{90, 70}, {620, 100}, {650, 840}, {60, 860}};
                 cv::fillConvexPoly(pixels, page, cv::Scalar(225, 232, 236), cv::LINE_AA);
                 for (int row = 0; row < 14; ++row)
                     cv::putText(pixels, "AS PHOTOGRAPHED " + std::to_string(row),
                                 {130, 150 + row * 48}, cv::FONT_HERSHEY_SIMPLEX, .7,
                                 cv::Scalar::all(30), 2, cv::LINE_AA);
                 cv::imwrite(uncorrected_file.string(), pixels);
                 beginProject({}, {engine::comparablePath(uncorrected_file)});
                 choose(0);
                 auto *waiting = frame_->selectedPendingImage();
                 check("the waiting image is on display", waiting != nullptr);
                 chooseItem(frame_->correction_setting_, kNoCorrection);
                 check("None grays out Page configuration, Content type and Crinkle correction",
                       !frame_->pages_setting_->IsThisEnabled() &&
                           !frame_->crinkle_setting_->IsThisEnabled() &&
                           !frame_->music_setting_->IsThisEnabled() &&
                           frame_->correction_setting_->IsThisEnabled());
                 check("the waiting image takes Correction type None",
                       waiting->applied_settings &&
                           waiting->applied_settings->correction == kNoCorrection);
             },
             [this] {
                 const auto &state = frame_->document_->state;
                 return idle() && state.pending_images.empty() && state.images.size() == 1;
             },
             [this] {
                 const auto &image = frame_->document_->state.images[0];
                 const auto &document = *image.document;
                 check("an image imported with Correction type None is one page, as photographed",
                       document.pages.size() == 1 && !engine::corrects(document.options) &&
                           !engine::corrects(image.analysisOptions(0)) &&
                           uncorrectedPage(document.pages[0]));
                 check("its page has no correction to reset or clear",
                       engine::automaticControlPoints(document, 0) &&
                           !engine::controlPointsClearable(document, 0));
                 std::size_t warned = 0;
                 for (const auto &warning : frame_->warnings_)
                     warned += warning.subject == "no-auto-correction.png";
                 check("its import warned of nothing", warned == 0);
                 choose(0);
                 check("the Import tab shows None, Page configuration, Content type and Crinkle "
                       "correction grayed out",
                       frame_->correction_setting_->GetSelection() == kNoCorrection &&
                           !frame_->pages_setting_->IsThisEnabled() &&
                           !frame_->music_setting_->IsThisEnabled() &&
                           !frame_->crinkle_setting_->IsThisEnabled());
             }});
        steps_.push_back({"Correction type None: a perspective rectangle added",
                          [this] { frame_->showControlPoints(); },
                          [this] { return frame_->canvas_->showsControlPointPreview() && idle(); },
                          [this] {
                              frame_->addPerspectiveRectangle();
                              check("Add Perspective Rectangle applies at once", changing());
                          }});
        steps_.push_back(
            {"Correction type None: a corner of the rectangle moved", [] {},
             [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 check("the page has its perspective rectangle, which corrects nothing yet",
                       engine::perspectiveRectangleShown(*image.document, image.page) &&
                           !image.document->pages[image.page].keystone);
                 const auto corner =
                     controlWhere([](const auto &control) { return control.music_corner == 0; });
                 check("the rectangle has its first corner", corner.has_value());
                 frame_->movePoint(corner->id, corner->position - cv::Point2d(40., 30.));
                 check("moving a corner applies at once", changing());
             }});
        steps_.push_back(
            {"Correction type None: the page corrected by its rectangle", [] {},
             [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 const auto &page = image.document->pages[image.page];
                 check("a corner moved corrects a page with Correction type None in perspective",
                       page.keystone &&
                           engine::musicCornerCorrected(*image.document, image.page, 0) &&
                           !engine::controlPointsClearable(*image.document, image.page) &&
                           frame_->history_.undoAction() == _("Move Corner"));
                 check("the page keeps Correction type None",
                       !engine::corrects(image.document->options) && uncorrectedPage(page));
                 chooseItem(frame_->correction_setting_, 0);
                 check("Full applies at once, its correction pending",
                       !frame_->document_->state.corrections.empty() &&
                           frame_->shownImportSettings().correction == 0);
             }});
        steps_.push_back({"Correction type None: Full again corrects the page automatically", [] {},
                          [this] { return idle(); },
                          [this] {
                              const auto &image = frame_->document_->state.current();
                              const auto &page = image.document->pages[image.page];
                              check("Full corrects the page automatically again",
                                    engine::corrects(image.document->options) &&
                                        engine::corrects(image.analysisOptions(image.page)) &&
                                        !uncorrectedPage(page) && !page.keystone);
                              check("Page configuration, Content type and Crinkle correction are "
                                    "available again",
                                    frame_->pages_setting_->IsThisEnabled() &&
                                        frame_->music_setting_->IsThisEnabled() &&
                                        frame_->crinkle_setting_->IsThisEnabled());
                              check("the change is one undo step",
                                    frame_->history_.undoAction() == _("Correction Type Change"));
                              frame_->stepHistory(false);
                          }});
        steps_.push_back(
            {"Correction type None: undo takes Full back", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 const auto &page = image.document->pages[image.page];
                 check("an undo restores Correction type None and the rectangle's correction",
                       !engine::corrects(image.document->options) && uncorrectedPage(page) &&
                           page.keystone &&
                           frame_->correction_setting_->GetSelection() == kNoCorrection &&
                           !frame_->pages_setting_->IsThisEnabled());
             }});
        steps_.push_back({"Correction type None: chosen for a page of a spread", [] {},
                          [this] { return idle(); },
                          [this] {
                              beginProject({photograph("no-auto-correction-spread.png", 2)});
                              choose(1);
                              check("the spread's second page is on display",
                                    frame_->document_->state.current().page == 1);
                              chooseItem(frame_->correction_setting_, kNoCorrection);
                              check("None applies at once, its correction pending",
                                    !frame_->document_->state.corrections.empty());
                          }});
        steps_.push_back(
            {"Correction type None: the page of the spread as photographed", [] {},
             [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 check("a page of a spread given Correction type None is that page's alone",
                       image.document->pages.size() == 2 && image.page == 1 &&
                           uncorrectedPage(image.document->pages[1]) &&
                           !uncorrectedPage(image.document->pages[0]) &&
                           engine::corrects(image.analysisOptions(0)));
                 check("its Pages keeps two pages, grayed out",
                       frame_->pages_setting_->GetSelection() == 2 &&
                           !frame_->pages_setting_->IsThisEnabled());
                 chooseItem(frame_->correction_setting_, 0);
                 check("Full applies at once, its correction pending",
                       !frame_->document_->state.corrections.empty());
             }});
        steps_.push_back(
            {"Correction type None: Full corrects the page of the spread again", [] {},
             [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 check("a page of a spread corrected automatically again is fitted alone",
                       image.document->pages.size() == 2 && image.page == 1 &&
                           !uncorrectedPage(image.document->pages[0]) &&
                           !uncorrectedPage(image.document->pages[1]) &&
                           frame_->pages_setting_->IsThisEnabled());
                 chooseItem(frame_->correction_setting_, kPerspectiveOnly);
                 check("Perspective Only applies at once, its correction pending, Crinkle "
                       "correction grayed out and Content type available",
                       !frame_->document_->state.corrections.empty() &&
                           frame_->shownImportSettings().correction == kPerspectiveOnly &&
                           !frame_->crinkle_setting_->IsThisEnabled() &&
                           frame_->music_setting_->IsThisEnabled() &&
                           frame_->pages_setting_->IsThisEnabled());
             }});
        steps_.push_back(
            {"Correction type Perspective Only: the page of the spread corrected as flat", [] {},
             [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 const auto &model = image.document->pages[1].model;
                 check("a page given Perspective Only is corrected as a flat page, alone",
                       image.document->pages.size() == 2 && image.page == 1 &&
                           image.analysisOptions(1).correction == engine::Correction::Perspective &&
                           image.analysisOptions(0).correction == engine::Correction::Full &&
                           !uncorrectedPage(image.document->pages[1]) && model.curvature == 0 &&
                           model.skew == 0 && model.height_grid.empty());
                 check("the change is one undo step",
                       frame_->history_.undoAction() == _("Correction Type Change"));
             }});
        steps_.push_back(
            {"Music on a spread: the page without staves", [] {}, [this] { return idle(); },
             [this] {
                 const auto spread = musicFacingTitle("music-facing-title.png");
                 check("the spread imported with Music is music facing a page without staves",
                       spread->pages.size() == 2 && !spread->pages[0].staves.empty() &&
                           spread->pages[1].model.diagnostics.contains("music_not_found"));
                 beginProject({spread});
                 choose(0);
                 check("the page of music shows no note under Content",
                       !frame_->music_note_->IsShown());
                 choose(1);
                 check("the page without staves says it is corrected without music",
                       frame_->document_->state.current().page == 1 &&
                           frame_->music_note_->IsShown());
                 music_spread_ = frame_->document_->state.current().document;
                 frame_->correctAgain({*frame_->displayed_page_});
                 check("Correct Again of the page without staves is pending",
                       !frame_->document_->state.corrections.empty());
             }});
        steps_.push_back(
            {"Music on a spread: the page without staves corrected again", [] {},
             [this] { return idle() && !changing(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 std::size_t warned = 0;
                 for (const auto &warning : frame_->warnings_)
                     if (warning.subject == "music-facing-title.png") {
                         ++warned;
                         std::printf("SELF-TEST NOTE: warning: %s\n",
                                     warning.line().utf8_str().data());
                     }
                 std::printf("SELF-TEST NOTE: the page shown is %zu of %zu; %zu warnings listed, "
                             "%zu of them of this photograph\n",
                             image.page, image.document->pages.size(), frame_->warnings_.size(),
                             warned);
                 check("the page without staves is still on display",
                       image.page == 1 && image.document->pages.size() == 2);
                 check("Correct Again of the page without staves took effect",
                       image.document != music_spread_);
                 check("the page corrected again is corrected without music, as at its import",
                       image.document->pages[1].model.diagnostics.contains("music_not_found"));
                 check("Correct Again of the page without staves warned of nothing", warned == 0);
                 check("the page corrected again says it is corrected without music",
                       frame_->music_note_->IsShown());
                 music_spread_.reset();
             }});
        addOrientationSteps();
        addIndependentPageSteps();
        steps_.push_back(
            {"Correction type: the Defaults gray out what each type does not use", [] {},
             [this] { return idle(); },
             [this] {
                 wxDialog holder(nullptr, wxID_ANY, "Defaults");
                 auto *pane = new wxPanel(&holder);
                 auto *layout = new wxBoxSizer(wxVERTICAL);
                 dewarper::gui::appendDefaultSettingsControls(pane, layout);
                 pane->SetSizer(layout);
                 std::vector<wxChoice *> choices;
                 std::function<void(wxWindow *)> find = [&](wxWindow *window) {
                     for (auto *child : window->GetChildren()) {
                         if (auto *choice = dynamic_cast<wxChoice *>(child))
                             choices.push_back(choice);
                         find(child);
                     }
                 };
                 find(pane);
                 check("the Defaults list Correction type above Content type",
                       choices.size() >= 4 && choices[1]->GetCount() == 3 &&
                           choices[1]->GetString(0) == _("Full") &&
                           choices[1]->GetString(kPerspectiveOnly) == _("Perspective Only") &&
                           choices[1]->GetString(kNoCorrection) == _("None") &&
                           choices[2]->GetCount() == 3);
                 auto *pages = choices[0], *correction = choices[1], *content = choices[2],
                      *crinkles = choices[3];
                 const int kept = correction->GetSelection();
                 chooseItem(correction, kNoCorrection);
                 check("None in the Defaults grays out Page configuration, Content type and "
                       "Crinkle correction",
                       !pages->IsThisEnabled() && !content->IsThisEnabled() &&
                           !crinkles->IsThisEnabled() &&
                           !engine::corrects(dewarper::gui::loadDefaultAnalysis()));
                 chooseItem(correction, kPerspectiveOnly);
                 check("Perspective Only in the Defaults grays out Crinkle correction alone",
                       pages->IsThisEnabled() && content->IsThisEnabled() &&
                           !crinkles->IsThisEnabled() &&
                           dewarper::gui::loadDefaultAnalysis().correction ==
                               engine::Correction::Perspective);
                 chooseItem(correction, 0);
                 check("Full in the Defaults makes them available again",
                       pages->IsThisEnabled() && content->IsThisEnabled() &&
                           crinkles->IsThisEnabled() &&
                           dewarper::gui::loadDefaultAnalysis().correction ==
                               engine::Correction::Full);
                 chooseItem(correction, kept);
             }});
        steps_.push_back(
            {"an analysis dimension applies once entered", [] {}, [this] { return idle(); },
             [this, chosen] {
                 beginProject({photograph("entered-dimension.png")});
                 choose(0);
                 auto *field = frame_->analysis_size_;
                 const auto applied = [this] {
                     const auto &image = frame_->document_->state.current();
                     return image.analysisOptions(image.page).analysis_size;
                 };
                 const int before = applied(), typed = before == 2048 ? 2560 : 2048;
                 field->changeCanonicalValue(wxString::Format("%d", typed));
                 sendTextEvent(field, wxEVT_TEXT);
                 check("typing a dimension applies nothing",
                       frame_->document_->state.corrections.empty() && applied() == before);
                 field->changeCanonicalValue("100");
                 sendTextEvent(field, wxEVT_TEXT);
                 frame_->enterAnalysisSize();
                 check("an unusable dimension gives way to the page's own",
                       frame_->document_->state.corrections.empty() &&
                           field->canonicalValue() == wxString::Format("%d", before));
                 field->changeCanonicalValue(wxString::Format("%d", typed));
                 sendTextEvent(field, wxEVT_TEXT);
                 sendTextEvent(field, wxEVT_TEXT_ENTER);
                 check("Return applies the dimension",
                       !frame_->document_->state.corrections.empty());
                 check("the dimension applied is the one typed",
                       frame_->shownImportSettings().analysis_size == std::to_string(typed));
                 *chosen = {typed, 0};
             }});
        steps_.push_back(
            {"the dimension entered is the page's", [] {}, [this] { return idle(); },
             [this, chosen] {
                 const auto &image = frame_->document_->state.current();
                 check("the dimension entered is the page's",
                       image.analysisOptions(image.page).analysis_size == chosen->first &&
                           frame_->history_.undoAction() == _("Analysis Dimension Change"));
             }});
        steps_.push_back(
            {"copy the settings of a waiting image", [] {}, [this] { return idle(); },
             [this] {
                 const auto source = folder_ / "a-copied-waiting.png",
                            target = folder_ / "b-copied-waiting.png";
                 for (const auto &file : {source, target})
                     cv::imwrite(file.string(),
                                 cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({photograph("c-copied-corrected.png")}, {source, target});
                 frame_->unchecked_sources_.insert(source);
                 frame_->unchecked_sources_.insert(target);
                 choose(0);
                 frame_->updateEnabledState();
                 auto *waiting = frame_->selectedPendingImage();
                 check("Copy Settings To is available for a waiting image",
                       waiting && frame_->apply_settings_button_->IsEnabled());
                 if (!waiting)
                     return;
                 auto settings = frame_->shownImportSettings();
                 settings.analysis_size = "2048";
                 waiting->applied_settings = settings;
                 waiting->export_geometry = ExportGeometry{};
                 waiting->export_geometry->quarter_turns = 1;
                 frame_->updateSettings();
                 const auto copied = frame_->settingsCopySource();
                 check("the settings copied are the waiting image's",
                       copied.waiting == SourceKey{source, 0} &&
                           copied.copy->analysis.analysis_size == 2048 &&
                           copied.copy->rendering.quarter_turns == 1);
                 copy_setting::Fields fields{};
                 fields[copy_setting::AnalysisSize] = fields[copy_setting::Rotation] = true;
                 frame_->chooseSettingsCopyTargets(copied.copy, copied.waiting, true, fields);
                 const auto *other = frame_->pendingImage({target, 0});
                 check("another waiting image takes them",
                       other && other->applied_settings &&
                           other->applied_settings->analysis_size == "2048" &&
                           other->export_geometry && other->export_geometry->quarter_turns == 1);
                 check("the waiting image they come from takes nothing",
                       !frame_->pendingImage({source, 0})->draft);
             }});
        steps_.push_back({"a corrected page takes the settings of a waiting image", [] {},
                          [this] { return idle() && !frame_->tasks_.active(); },
                          [this] {
                              const auto &image = frame_->document_->state.images.at(0);
                              check("a corrected page takes the settings of a waiting image",
                                    image.analysisOptions(0).analysis_size == 2048 &&
                                        image.renderOptions(0).quarter_turns == 1);
                              frame_->unchecked_sources_.clear();
                          }});
#if wxCHECK_VERSION(3, 1, 6)
        const auto settings_choice = []() -> wxDialog * {
            for (auto *window : wxTopLevelWindows)
                if (auto *dialog = dynamic_cast<wxDialog *>(window);
                    dialog && dialog->IsShown() &&
                    dialog->GetTitle() == _("Copy Settings to Other Pages"))
                    return dialog;
            return nullptr;
        };
        steps_.push_back(
            {"copy settings: the settings to copy, by tab",
             [this] { frame_->CallAfter([this] { frame_->applySettingsToImages(); }); },
             [settings_choice] { return settings_choice() != nullptr; },
             [this, settings_choice] {
                 auto *dialog = settings_choice();
                 struct Row {
                     wxString label;
                     wxCheckBoxState state;
                     bool heading;
                 };
#ifdef __WXOSX__
                 const auto rows = [dialog] {
                     std::vector<Row> found;
                     for (const auto &row : dewarper::gui::selfTestCheckRows(dialog))
                         found.push_back({row.label,
                                          row.state == 1   ? wxCHK_CHECKED
                                          : row.state == 0 ? wxCHK_UNCHECKED
                                                           : wxCHK_UNDETERMINED,
                                          row.level == 0});
                     return found;
                 };
                 const auto click = [dialog](std::size_t row) {
                     dewarper::gui::selfTestPressCheckRow(dialog, static_cast<int>(row));
                 };
#else
#ifdef __WXMSW__
                 using Tree = wxTreeCtrl;
                 using Item = wxTreeItemId;
                 const auto state = [](Tree *tree, const Item &item) {
                     return static_cast<wxCheckBoxState>(tree->GetItemState(item));
                 };
                 const auto first = [](Tree *tree, const Item &parent) {
                     wxTreeItemIdValue cookie;
                     return tree->GetFirstChild(parent, cookie);
                 };
#else
                 using Tree = wxTreeListCtrl;
                 using Item = wxTreeListItem;
                 const auto state = [](Tree *tree, const Item &item) {
                     return tree->GetCheckedState(item);
                 };
                 const auto first = [](Tree *tree, const Item &parent) {
                     return tree->GetFirstChild(parent);
                 };
#endif
                 Tree *tree = nullptr;
                 for (auto *child : dialog->GetChildren())
                     if (auto *list = dynamic_cast<Tree *>(child))
                         tree = list;
                 check("Copy Settings To shows a tree", tree != nullptr);
                 if (!tree)
                     return;
                 std::vector<Item> items;
                 for (auto heading = first(tree, tree->GetRootItem()); heading.IsOk();
                      heading = tree->GetNextSibling(heading)) {
                     items.push_back(heading);
                     if (tree->IsExpanded(heading))
                         for (auto item = first(tree, heading); item.IsOk();
                              item = tree->GetNextSibling(item))
                             items.push_back(item);
                 }
                 const auto rows = [&] {
                     std::vector<Row> found;
                     for (const auto &item : items)
                         found.push_back({tree->GetItemText(item), state(tree, item),
                                          tree->GetItemParent(item) == tree->GetRootItem()});
                     return found;
                 };
                 const auto click = [&](std::size_t row) {
                     const auto &item = items.at(row);
#ifdef __WXMSW__
                     wxTreeEvent event(wxEVT_TREE_STATE_IMAGE_CLICK, tree, item);
                     tree->ProcessWindowEvent(event);
#else
                     wxVariant value;
                     value << wxDataViewCheckIconText(
                         tree->GetItemText(item), wxBitmapBundle(),
                         state(tree, item) == wxCHK_UNCHECKED ? wxCHK_CHECKED : wxCHK_UNCHECKED);
                     tree->GetDataView()->GetModel()->ChangeValue(value,
                                                                  wxDataViewItem(item.GetID()), 0);
#endif
                 };
#endif
                 std::vector<wxString> names;
                 for (const auto &row : rows())
                     if (row.heading)
                         names.push_back(row.label);
                 check("the settings to copy are under Import, Crop and Export",
                       names == std::vector<wxString>{_("Import"), _("Crop"), _("Export")});
                 check("the settings to copy start expanded", rows().size() == 16);
                 if (rows().size() != 16)
                     return;
                 constexpr std::size_t crop = 7;
                 const auto all_crop = [&](wxCheckBoxState wanted) {
                     const auto shown = rows();
                     return std::all_of(shown.begin() + crop, shown.begin() + crop + 4,
                                        [&](const Row &row) { return row.state == wanted; });
                 };
                 if (rows()[crop].state != wxCHK_CHECKED)
                     click(crop);
                 check("every crop setting is ticked", all_crop(wxCHK_CHECKED));
                 click(crop + 1);
                 check("a tab with some settings unticked is partly ticked",
                       rows()[crop + 1].state == wxCHK_UNCHECKED &&
                           rows()[crop].state == wxCHK_UNDETERMINED &&
                           rows()[0].state == wxCHK_CHECKED);
#ifdef __WXOSX__
                 const wxWindow *list = nullptr;
                 for (const auto *child : dialog->GetChildren())
                     if (!list || child->GetSize().y > list->GetSize().y)
                         list = child;
                 check("Copy Settings To's buttons meet its margins",
                       dialog->FindWindow(wxID_NO)->GetRect().GetLeft() ==
                               list->GetRect().GetLeft() &&
                           dialog->FindWindow(wxID_OK)->GetRect().GetRight() ==
                               list->GetRect().GetRight());
                 check("Copy Settings To pictured",
                       dewarper::gui::selfTestSnapshot(
                           dialog, true, (folder_ / "copy-settings-dark.png").string()) &&
                           dewarper::gui::selfTestSnapshot(
                               dialog, false, (folder_ / "copy-settings-light.png").string()));
#elif defined(__WXMSW__)
                 wxBitmap pictured(dialog->GetClientSize(), 24);
                 {
                     wxMemoryDC canvas(pictured);
                     canvas.SetBackground(dialog->GetBackgroundColour());
                     canvas.Clear();
                     SendMessageW(dialog->GetHWND(), WM_PRINT,
                                  reinterpret_cast<WPARAM>(canvas.GetHDC()),
                                  PRF_CLIENT | PRF_CHILDREN | PRF_ERASEBKGND);
                     wxBitmap own(tree->GetClientSize(), 24);
                     wxMemoryDC drawing(own);
                     SendMessageW(tree->GetHWND(), WM_PRINTCLIENT,
                                  reinterpret_cast<WPARAM>(drawing.GetHDC()), PRF_CLIENT);
                     canvas.Blit(tree->GetPosition(), own.GetSize(), &drawing, wxPoint());
                     for (auto *child : dialog->GetChildren())
                         if (dynamic_cast<wxStaticText *>(child)) {
                             child->Refresh();
                             child->Update();
                             wxClientDC shown(child);
                             canvas.Blit(child->GetPosition(), child->GetClientSize(), &shown,
                                         wxPoint());
                         }
                 }
                 pictured.ConvertToImage().SaveFile((folder_ / "copy-settings.png").wstring(),
                                                    wxBITMAP_TYPE_PNG);
#endif
                 click(crop);
                 check("a partly ticked tab ticks all its settings", all_crop(wxCHK_CHECKED));
#ifdef __WXOSX__
                 check("Space presses the selected tab",
                       dewarper::gui::selfTestKeyInCheckRow(dialog, crop, ' '));
#else
                 click(crop);
#endif
                 check("a ticked tab unticks all its settings",
                       all_crop(wxCHK_UNCHECKED) && dialog->FindWindow(wxID_OK)->IsEnabled());
                 click(0);
                 click(11);
                 check("nothing ticked, nothing to copy",
                       !dialog->FindWindow(wxID_OK)->IsEnabled());
#ifdef __WXOSX__
                 dewarper::gui::selfTestKeyInCheckRow(dialog, 0, 27);
#else
                 wxCommandEvent cancel(wxEVT_BUTTON, wxID_CANCEL);
                 cancel.SetEventObject(dialog->FindWindow(wxID_CANCEL));
                 dialog->ProcessWindowEvent(cancel);
#endif
             }});
        steps_.push_back({"copy settings: canceled", []{},
                          [this, settings_choice] {
                              return !settings_choice() && !frame_->document_->presenting_dialog;
                          },
                          [] {}});
#endif
        const auto page_choice = []() -> wxDialog * {
            for (auto *window : wxTopLevelWindows)
                if (auto *dialog = dynamic_cast<wxDialog *>(window);
                    dialog && dialog->IsShown() &&
                    dialog->GetTitle() == _("Copy Settings to Selected Pages"))
                    return dialog;
            return nullptr;
        };
        steps_.push_back(
            {"copy settings to the following pages",
             [this] {
                 std::vector<fs::path> waiting;
                 for (const char *name : {"a", "b", "d", "e", "f", "g"}) {
                     waiting.push_back(folder_ / (std::string(name) + "-following.png"));
                     cv::imwrite(waiting.back().string(),
                                 cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 }
                 beginProject({photograph("c-following.png")}, waiting);
                 for (const auto &file : waiting)
                     frame_->unchecked_sources_.insert(file);
                 choose(2);
                 frame_->CallAfter([this] {
                     const auto copied = frame_->settingsCopySource();
                     copy_setting::Fields fields{};
                     fields[copy_setting::Rotation] = true;
                     frame_->chooseSettingsCopyTargets(copied.copy, copied.waiting, false, fields);
                 });
             },
             [page_choice] { return page_choice() != nullptr; },
             [this, page_choice] {
                 auto *dialog = page_choice();
                 wxCheckListBox *pages = nullptr;
                 for (auto *child : dialog->GetChildren())
                     if (auto *list = dynamic_cast<wxCheckListBox *>(child))
                         pages = list;
                 const auto ticked_by = [&](const wxString &label) {
                     for (auto *child : dialog->GetChildren())
                         if (auto *button = dynamic_cast<wxButton *>(child);
                             button && button->GetLabelText() == wxStripMenuCodes(label)) {
                             wxCommandEvent press(wxEVT_BUTTON, button->GetId());
                             press.SetEventObject(button);
                             button->ProcessWindowEvent(press);
                         }
                     std::string ticked;
                     for (unsigned int index = 0; index < pages->GetCount(); ++index)
                         if (pages->IsChecked(index))
                             ticked += pages->GetString(index).ToStdString().front();
                     return ticked;
                 };
                 check("Select All Following Pages ticks the pages after the current one",
                       pages && ticked_by(_("Select All &Following Pages")) == "defg");
                 check("Select Every Other Following Page skips the next page, then every second",
                       pages && ticked_by(_("Select &Every Other Following Page")) == "eg");
                 wxCommandEvent cancel(wxEVT_BUTTON, wxID_CANCEL);
                 cancel.SetEventObject(dialog->FindWindow(wxID_CANCEL));
                 dialog->ProcessWindowEvent(cancel);
             }});
        steps_.push_back({"copy settings to the following pages: canceled", [] {},
                          [this, page_choice] {
                              return !page_choice() && !frame_->document_->presenting_dialog;
                          },
                          [this] { frame_->unchecked_sources_.clear(); }});
        steps_.push_back(
            {"copy settings while a job runs", [] {}, [this] { return idle(); },
             [this, chosen] {
                 beginProject(
                     {photograph("a-copied-in-job.png"), photograph("b-copied-in-job.png")});
                 choose(0);
                 const auto &image = frame_->document_->state.current();
                 const int size =
                     image.analysisOptions(image.page).analysis_size == 2048 ? 2560 : 2048;
                 frame_->analysis_size_->changeCanonicalValue(wxString::Format("%d", size));
                 sendTextEvent(frame_->analysis_size_, wxEVT_TEXT);
                 frame_->enterAnalysisSize();
                 frame_->updateEnabledState();
                 check("Copy Settings To is available while the page's change is pending",
                       !frame_->document_->state.corrections.empty() &&
                           frame_->apply_settings_button_->IsEnabled());
                 const auto copied = frame_->settingsCopySource();
                 copy_setting::Fields fields{};
                 fields[copy_setting::AnalysisSize] = true;
                 frame_->chooseSettingsCopyTargets(copied.copy, copied.waiting, true, fields);
                 check("the copy is asked for at once, after the page's own change",
                       frame_->deferred_copies_.empty() &&
                           frame_->document_->state.corrections.size() == 2 &&
                           copied.copy->analysis.analysis_size == size);
                 *chosen = {size, 0};
             }});
        steps_.push_back(
            {"a copy asked for while a job ran is made as it ends", [] {},
             [this] { return idle() && !frame_->tasks_.active(); },
             [this, chosen] {
                 const auto &state = frame_->document_->state;
                 check("a copy asked for while a job ran is made as it ends",
                       frame_->deferred_copies_.empty() &&
                           state.images.at(1).analysisOptions(0).analysis_size == chosen->first &&
                           state.images.at(0).analysisOptions(0).analysis_size == chosen->first);
             }});
        steps_.push_back(
            {"cancel a change whose settings were to be copied", [] {}, [this] { return idle(); },
             [this, chosen] {
                 beginProject(
                     {photograph("a-canceled-copy.png"), photograph("b-canceled-copy.png")});
                 choose(0);
                 const auto &state = frame_->document_->state;
                 const int before = state.images.at(1).analysisOptions(0).analysis_size;
                 const int changed = before == 2048 ? 2560 : 2048;
                 frame_->analysis_size_->changeCanonicalValue(wxString::Format("%d", changed));
                 sendTextEvent(frame_->analysis_size_, wxEVT_TEXT);
                 frame_->enterAnalysisSize();
                 const auto copied = frame_->settingsCopySource();
                 copy_setting::Fields fields{};
                 fields[copy_setting::AnalysisSize] = true;
                 frame_->chooseSettingsCopyTargets(copied.copy, copied.waiting, true, fields);
                 check("the copy is asked for beside the change",
                       frame_->document_->state.corrections.size() == 2);
                 frame_->cancelWork();
                 *chosen = {changed, before};
             }});
        steps_.push_back(
            {"a copy of settings a canceled change was giving is still made", [] {},
             [this] { return idle() && !frame_->tasks_.active(); },
             [this, chosen] {
                 const auto &state = frame_->document_->state;
                 check("a copy of settings a canceled change was giving is still made",
                       frame_->deferred_copies_.empty() &&
                           state.images.at(0).analysisOptions(0).analysis_size == chosen->second &&
                           state.images.at(1).analysisOptions(0).analysis_size == chosen->first);
             }});
        steps_.push_back(
            {"waiting images whose sources are missing or unchecked", [] {},
             [this] { return idle(); },
             [this] {
                 const auto missing = folder_ / "a-gone.png",
                            unchecked = folder_ / "b-unchecked.png";
                 cv::imwrite(unchecked.string(),
                             cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({}, {missing, unchecked});
                 frame_->missing_sources_.insert(missing);
                 frame_->unchecked_sources_.insert(unchecked);
                 choose(0);
                 wxUpdateUIEvent update(kCorrectAndPreview);
                 frame_->ProcessWindowEvent(update);
                 check("Correct and Preview is unavailable while the source is missing",
                       frame_->correct_panel_->IsShown() && update.GetSetEnabled() &&
                           !update.GetEnabled());
                 check("Queue Corrections has nothing to queue for sources missing or unchecked",
                       !frame_->canRequeueCorrections());
                 frame_->missing_sources_.clear();
                 frame_->unchecked_sources_.clear();
             }});
        steps_.push_back({"missing sources come back: a page", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({photograph("comes-back.png")});
                              choose(0);
                          }});
        steps_.push_back(
            {"missing sources come back: the source gone", [] {}, [this] { return idle(); },
             [this] {
                 const auto &image = frame_->document_->state.current();
                 returned_source_ = image.document->source_path;
                 fs::rename(returned_source_, folder_ / "comes-back.away");
                 frame_->markSourceUnavailable(
                     sourceKey(*image.document),
                     engine::unavailableSourceWarning(returned_source_,
                                                      engine::checkSource(returned_source_)));
                 check("the row says its source is missing",
                       frame_->image_list_->rowDescription(0).Contains(_("Source Missing")));
                 activateApplication();
             }});
        steps_.push_back(
            {"missing sources come back: activated while the source is still gone", [] {},
             [this] { return sourceCheckEnded(); },
             [this] {
                 check("a source still gone stays missing",
                       frame_->sourceIsMissing(returned_source_));
                 fs::rename(folder_ / "comes-back.away", returned_source_);
                 returned_warnings_ = frame_->warnings_.size();
                 returned_modified_ = frame_->document_->IsModified();
                 returned_page_ = frame_->displayed_page_;
                 returned_document_ = frame_->document_->state.current().document;
                 dewarper::gui::BackgroundJobs::self_test_hold_threads = true;
                 activateApplication();
                 const auto checking = frame_->source_check_channel_;
                 check("activating the application checks the missing sources in the background",
                       checking && !frame_->busy_ && frame_->sourceIsMissing(returned_source_));
                 activateApplication();
                 check("a check under way is not started again",
                       frame_->source_check_channel_ == checking);
                 dewarper::gui::BackgroundJobs::self_test_hold_threads = false;
             }});
        steps_.push_back(
            {"missing sources come back: activated once the source is back", [] {},
             [this] { return sourceCheckEnded(); },
             [this] {
                 check("a source back in its place is found when the application is activated",
                       !frame_->sourceIsMissing(returned_source_));
                 check("its row no longer says the source is missing",
                       !frame_->image_list_->rowDescription(0).Contains(_("Source Missing")));
                 check("nothing else changes: the page shown, its image, the warnings, the "
                       "project's saved state",
                       frame_->displayed_page_ == returned_page_ &&
                           frame_->document_->state.current().document == returned_document_ &&
                           frame_->warnings_.size() == returned_warnings_ &&
                           frame_->document_->IsModified() == returned_modified_);
                 returned_document_.reset();
             }});
        steps_.push_back({"missing sources come back: Locate after one came back and another went",
                          [] {}, [this] { return idle(); },
                          [this] {
                              const auto back = photograph("back-again.png"),
                                         gone = photograph("gone-meanwhile.png");
                              beginProject({back, gone});
                              frame_->missing_sources_.insert(back->source_path);
                              fs::remove(gone->source_path);
                              frame_->locateSourcesAmong({back->source_path});
                              returned_source_ = back->source_path;
                              gone_source_ = gone->source_path;
                          }});
        steps_.push_back(
            {"missing sources come back: what Locate says", [] {}, [this] { return idle(); },
             [this] {
                 check("Locate counts the missing sources it clears",
                       frame_->GetStatusBar()->GetStatusText() ==
                               displayText(
                                   engine::Message("The missing source file was found.").text()) &&
                           !frame_->sourceIsMissing(returned_source_) &&
                           frame_->sourceIsMissing(gone_source_));
                 frame_->missing_sources_.clear();
             }});
        steps_.push_back({"page folds retried: a page", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject({markedPage("folds-retried.png")});
                              choose(0);
                          }});
        steps_.push_back({"page folds retried: a fold added", [] {},
                          [this] { return idle() && !changing(); },
                          [this] {
                              frame_->addPageFold(pagePlace());
                              check("the fold is added", changing());
                          }});
        steps_.push_back({"page folds retried: the fold shown", [] {},
                          [this] {
                              return idle() && !changing() && frame_->pageFolds() &&
                                     frame_->pageFolds()->lines.size() == 1;
                          },
                          [this] { askForFoldsAgain(1); }});
        steps_.push_back(
            {"page folds retried: a preparation failed once", [] {},
             [this] { return foldsAnswered(1); },
             [this] {
                 check("a fold preparation that fails once is not taken for a page without folds",
                       !frame_->pageFolds());
                 frame_->refreshEditor();
             }});
        steps_.push_back({"page folds retried: asked again", [] {},
                          [this] { return foldsAnswered(2); },
                          [this] {
                              check("the next request prepares the page's folds again",
                                    frame_->pageFolds() && frame_->pageFolds()->lines.size() == 1);
                              askForFoldsAgain(2);
                          }});
        steps_.push_back({"page folds retried: a preparation failed once more", [] {},
                          [this] { return foldsAnswered(1); },
                          [this] {
                              check("the first of two failures is not kept", !frame_->pageFolds());
                              frame_->refreshEditor();
                          }});
        steps_.push_back(
            {"page folds retried: failed again", [] {}, [this] { return foldsAnswered(2); },
             [this] {
                 check("a preparation that fails again is kept: the page shows no folds",
                       frame_->pageFolds() && frame_->pageFolds()->lines.empty());
                 frame_->refreshEditor();
                 check("no third preparation is asked for",
                       !frame_->page_folds_channel_ &&
                           self_test_folds_answered == folds_answered_ + 2);
             }});
        steps_.push_back({"a page whose crop was reviewed", [] {}, [this] { return idle(); },
                          [this] {
                              beginProject(
                                  {photograph("a-reviewed.png"), photograph("b-unreviewed.png")});
                              choose(0);
                              auto &state = frame_->document_->state;
                              for (const auto &image : state.images)
                                  state.gui_state["processing_warnings"][cropModeKey(image, 0)] =
                                      nlohmann::json::array({kCropCutsWarning});
                              frame_->markCropReviewed(cropModeKey(state.images[0], 0));
                          }});
        steps_.push_back(
            {"edit the points of a page whose crop was reviewed", [] {}, [this] { return idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto &image = state.current();
                 const auto rendering = previewRendering(image.renderOptions(0));
                 const auto location = state.previews->location(image.document, 0, rendering,
                                                                kDisplayedPreviewSize, {});
                 check("the page's preview has a place in the cache", !location.identity.empty());
                 PreparedPreview preview(
                     engine::renderPreview(*image.document, 0, rendering, kDisplayedPreviewSize),
                     dewarper::gui::PreviewSource{image.document, 0, rendering});
                 preview.warnings.push_back(engine::Message::fromEnglish(kCropCutsWarning));
                 location.store->write(location.identity, preview);
                 frame_->warnings_.clear();
                 frame_->edit(wxS("Edit"), [](engine::Document &, std::size_t) {});
                 check("the edit runs", changing());
             }});
        steps_.push_back({"an edit of a page whose crop was reviewed lists no crop warning", [] {},
                          [this] { return idle(); },
                          [this] {
                              check("a control-point edit lists no warning of a reviewed crop",
                                    std::none_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                                 [](const ShownWarning &warning) {
                                                     return engine::isCropReviewWarning(
                                                         warning.english);
                                                 }));
                              frame_->document_->state.gui_state.erase("processing_warnings");
                          }});
        steps_.push_back({"edit a crop, then remove nothing", [] {}, [this] { return idle(); },
                          [this] {
                              const auto page = photograph("crop-kept.png");
                              page->assessment["reason"] = "sparse";
                              page->pages[0].model.diagnostics["reason"] = "sparse";
                              page->pages[0].model.diagnostics["content_assessment"] =
                                  page->assessment;
                              beginProject({page});
                              choose(0);
                              frame_->beginCropEditing();
                          }});
        steps_.push_back({"remove nothing while a crop is edited", [] {},
                          [this] { return frame_->canvas_->showsCropEditor() && idle(); },
                          [this] {
                              frame_->image_list_->DeselectAll();
                              frame_->removeImage();
                              check("removing nothing leaves the crop editor open",
                                    frame_->editingCrop() && frame_->crop_editing_ &&
                                        frame_->canvas_->showsCropEditor() &&
                                        frame_->document_->state.images.size() == 1);
                              frame_->finishCropEditing(false);
                          }});
        steps_.push_back(
            {"edit the crop of a blank page", [] {}, [this] { return idle(); },
             [this] {
                 const auto path = folder_ / "blank-leaf.png";
                 cv::imwrite(path.string(), cv::Mat(320, 240, CV_8UC3, cv::Scalar(242, 243, 244)));
                 engine::AnalysisOptions options;
                 options.page_count = 1;
                 options.orientation = 0;
                 const auto page =
                     std::make_shared<engine::Document>(engine::openDocument(path, options));
                 beginProject({page});
                 choose(0);
                 frame_->beginCropEditing();
             }});
        steps_.push_back(
            {"the crop editor on a blank page", [] {},
             [this] { return frame_->canvas_->showsCropEditor() && idle(); },
             [this] {
                 check("a blank page opens the crop editor", frame_->croppablePage() &&
                                                                 frame_->crop_editing_ &&
                                                                 frame_->crop_editing_->editor);
                 check("a blank page still has no control points to edit", !frame_->editablePage());
                 auto &editor = *frame_->crop_editing_->editor;
                 auto box = editor.box();
                 const double width = box[2] - box[0], height = box[3] - box[1];
                 box = {box[0] + width / 4, box[1] + height / 4, box[2] - width / 4,
                        box[3] - height / 4};
                 editor.setBox(box);
                 check("a blank page takes the edited crop", frame_->applyCropEditing());
                 const auto &image = frame_->document_->state.current();
                 const auto crop = engine::pageCrop(image, 0);
                 const auto canvas = engine::planCanvas(*image.document, 0, image.renderOptions(0));
                 check("a blank page's edited crop is its output, not a blank pixel",
                       crop.custom && !canvas.crop.value("blank", false) && canvas.size.width > 1 &&
                           canvas.size.height > 1);
                 frame_->finishCropEditing(false);
             }});
        steps_.push_back({"reveal: warnings of a spread's pages and of an image", [] {},
                          [this] { return idle(); },
                          [this] {
                              const auto spread = photograph("reveal-spread.png", 2),
                                         single = photograph("reveal-single.png");
                              beginProject({single, spread});
                              frame_->forgetWarnings([](const ShownWarning &) { return true; });
                              revealed_spread_ = sourceKey(*spread);
                              revealed_single_ = sourceKey(*single);
                              const auto warn = [this](const SourceKey &image,
                                                       std::optional<std::size_t> page,
                                                       const char *text) {
                                  frame_->recordWarning(engine::Message::verbatim(text).about(
                                                            image.first.filename().u8string()),
                                                        WarnedImage{image, page});
                              };
                              warn(revealed_spread_, 1, "a warning of page B");
                              warn(revealed_spread_, 0, "a warning of page A");
                              warn(revealed_single_, std::nullopt, "a warning of an image");
                              frame_->showWarnings();
                          }});
        steps_.push_back(
            {"reveal: a warning's page", [] {}, [this] { return idle(); },
             [this] {
                 const auto shows = [this](const SourceKey &image, std::size_t page) {
                     const int row = frame_->image_list_->GetCurrent();
                     return row >= 0 && frame_->sidebar_pages_[row].source == image &&
                            frame_->sidebar_pages_[row].page == page;
                 };
                 const auto group = [this](const SourceKey &image) {
                     return frame_->warning_groups_.at(
                         wxString::FromUTF8(image.first.filename().u8string().c_str()));
                 };
                 auto *tree = frame_->warnings_tree_;
                 check("the Warnings window is a tree of the warnings, grouped by image, that "
                       "chooses several at once",
                       tree && frame_->warning_groups_.size() == 2 &&
                           warningRows(group(revealed_spread_)).size() == 2 &&
                           warningRows(group(revealed_single_)).size() == 1 &&
#ifdef __WXMSW__
                           tree->HasFlag(wxTR_MULTIPLE));
#else
                           tree->HasFlag(wxDV_MULTIPLE));
#endif
                 const auto page_b = frame_->warningTarget(warningRows(group(revealed_spread_))[0]);
                 const auto spread_name = frame_->warningTarget(group(revealed_spread_));
                 const auto image_only =
                     frame_->warningTarget(warningRows(group(revealed_single_))[0]);
                 check("a page's warning names its page", page_b && page_b->page == 1);
                 if (page_b)
                     frame_->revealWarnedImage(*page_b);
                 check("revealing a warning of page B shows page B", shows(revealed_spread_, 1));
                 check("an image's name goes to its first page with a warning",
                       spread_name && spread_name->page == 0);
                 if (spread_name)
                     frame_->revealWarnedImage(*spread_name);
                 check("revealing the spread's name shows page A", shows(revealed_spread_, 0));
                 check("an image's warning names no page", image_only && !image_only->page);
                 if (image_only)
                     frame_->revealWarnedImage(*image_only);
                 check("revealing a warning of an image shows the image",
                       shows(revealed_single_, 0));
             }});
        steps_.push_back(
            {"warnings count while their pages are enabled", [] {}, [this] { return idle(); },
             [this] {
                 const auto spread = photograph("w-spread.png", 2),
                            single = photograph("w-single.png");
                 const auto waiting = folder_ / "w-waiting.png";
                 cv::imwrite(waiting.string(),
                             cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({spread, single}, {waiting});
                 frame_->unchecked_sources_.insert(waiting);
                 frame_->forgetWarnings([](const ShownWarning &) { return true; });
                 frame_->showWarnings();
                 warned_spread_ = sourceKey(*spread);
                 warned_single_ = sourceKey(*single);
                 warned_waiting_ = {waiting, 0};
                 const auto warn = [this](const SourceKey &image, std::optional<std::size_t> page,
                                          const char *text) {
                     frame_->recordWarning(
                         engine::Message::verbatim(text).about(image.first.filename().u8string()),
                         WarnedImage{image, page});
                 };
                 warn(warned_spread_, 0, "a warning of a page");
                 warn(warned_spread_, 1, "a warning of a page");
                 warn(warned_spread_, std::nullopt, "a warning of an image");
                 warn(warned_single_, 0, "a warning of a page");
                 warn(warned_waiting_, std::nullopt, "a warning of an image");
                 frame_->recordWarning(engine::Message::verbatim("a warning of no image"));
                 warn(warned_spread_, 0, "a warning of a page");
                 check("a warning of another image or page is another, one recorded again is not",
                       frame_->warnings_.size() == 6);
                 checkCountedWarnings("every page enabled");
                 check("the warnings of every image and of none count",
                       countedChecksWarnings() == 6);
                 const PreviewKey page_a{spread->source_path, 0, 0},
                     page_b{spread->source_path, 0, 1}, single_page{single->source_path, 0, 0},
                     waiting_image{waiting, 0, 0};
                 frame_->setPagesEnabled({page_b}, false);
                 checkCountedWarnings("a page disabled");
                 check("a disabled page's warning does not count", countedChecksWarnings() == 5);
                 frame_->setPagesEnabled({page_a}, false);
                 checkCountedWarnings("an image's pages disabled");
                 check("a disabled image's warnings do not count", countedChecksWarnings() == 3);
                 frame_->setPagesEnabled({single_page, waiting_image}, false);
                 checkCountedWarnings("every image disabled");
                 check("the warning of no image always counts", countedChecksWarnings() == 1);
                 frame_->setPagesEnabled({page_a, page_b, single_page, waiting_image}, true);
                 checkCountedWarnings("every page enabled again");
                 check("the warnings of pages enabled again count again",
                       countedChecksWarnings() == 6);
                 frame_->setPagesEnabled({single_page}, false);
                 frame_->SetStatusText(wxS("before"));
                 warn(warned_single_, 0, "a warning of a disabled page");
                 check("a disabled page's new warning is kept but neither counted nor said",
                       frame_->warnings_.size() == 7 && countedChecksWarnings() == 5 &&
                           frame_->GetStatusBar()->GetStatusText() == wxS("before"));
                 checkCountedWarnings("a page disabled again");
                 frame_->stepHistory(false);
             }});
        steps_.push_back(
            {"undo of a disabled page brings its warnings back", [] {}, [this] { return idle(); },
             [this] {
                 checkCountedWarnings("the disabling undone");
                 const auto &state = frame_->document_->state;
                 check("Undo of a disabled page brings its warnings back",
                       state.images.at(*state.imageOf(warned_single_)).pageEnabled(0) &&
                           countedChecksWarnings() == 7);
             }});
        steps_.push_back(
            {"Clear Warnings leaves a disabled image's warnings", [] {}, [this] { return idle(); },
             [this] {
                 auto &state = frame_->document_->state;
                 const auto &spread = state.images.at(*state.imageOf(warned_spread_));
                 const auto &single = state.images.at(*state.imageOf(warned_single_));
                 const auto spread_crop = cropModeKey(spread, 0),
                            single_crop = cropModeKey(single, 0);
                 for (const auto &key : {spread_crop, single_crop}) {
                     state.gui_state["processing_warnings"][key] =
                         nlohmann::json::array({kCropCutsWarning});
                     if (state.gui_state.contains("reviewed_crops"))
                         state.gui_state["reviewed_crops"].erase(key);
                 }
                 const std::vector<PreviewKey> spread_pages{{warned_spread_.first, 0, 0},
                                                            {warned_spread_.first, 0, 1}};
                 frame_->setPagesEnabled(spread_pages, false);
                 frame_->clearWarnings();
                 checkCountedWarnings("cleared");
                 check("Clear Warnings takes the warnings that count",
                       frame_->shown_warnings_.empty() && !frame_->warnings_button_->IsShown());
                 check("Clear Warnings leaves a disabled image's warnings",
                       frame_->warnings_.size() >= 3 &&
                           std::all_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                       [this](const ShownWarning &warning) {
                                           return warning.image &&
                                                  warning.image->source == warned_spread_;
                                       }));
                 check("Clear Warnings dismisses only the enabled pages' crop warnings",
                       engine::cropReviewed(state, single_crop) &&
                           !engine::cropReviewed(state, spread_crop));
                 frame_->setPagesEnabled(spread_pages, true);
                 checkCountedWarnings("the image enabled again");
                 check("a disabled image's warnings left by Clear Warnings count again",
                       countedChecksWarnings() == 3);
                 frame_->clearWarnings();
                 check("Clear Warnings takes them once they count",
                       frame_->warnings_.empty() && engine::cropReviewed(state, spread_crop));
                 checkCountedWarnings("cleared again");
                 for (const auto &key : {spread_crop, single_crop}) {
                     state.gui_state["processing_warnings"].erase(key);
                     if (state.gui_state.contains("reviewed_crops"))
                         state.gui_state["reviewed_crops"].erase(key);
                 }
                 frame_->updateCropReviewBar();
             }});
        steps_.push_back(
            {"an export's warning about a waiting image", [] {}, [this] { return idle(); },
             [this] {
                 auto &state = frame_->document_->state;
                 warned_export_despite_ = state.gui_state.value("export_despite_warnings", false);
                 state.gui_state["export_despite_warnings"] = false;
                 exportTo("exports-warned");
                 auto batch = std::make_shared<ExportBatch>();
                 batch->image = warned_waiting_;
                 frame_->planExportBatch(batch);
             }});
        steps_.push_back(
            {"an export's warning counts while its image is enabled", [] {},
             [this] { return idle(); },
             [this] {
                 const auto planned = [this] {
                     return std::find_if(
                         frame_->warnings_.begin(), frame_->warnings_.end(),
                         [this](const ShownWarning &warning) {
                             return warning.image == WarnedImage{warned_waiting_, std::nullopt} &&
                                    warning.english.rfind("Skipped export: not corrected yet", 0) ==
                                        0;
                         });
                 };
                 check("an export's warning about a waiting image concerns it",
                       planned() != frame_->warnings_.end() && counts(*planned()));
                 checkCountedWarnings("an export planned");
                 const PreviewKey waiting_image{warned_waiting_.first, 0, 0};
                 frame_->setPagesEnabled({waiting_image}, false);
                 check("an export's warning about a disabled image does not count",
                       planned() != frame_->warnings_.end() && !counts(*planned()));
                 checkCountedWarnings("the waiting image disabled");
                 frame_->removeSources({warned_waiting_});
                 check("a removed image's warnings go with it, those that did not count too",
                       std::none_of(frame_->warnings_.begin(), frame_->warnings_.end(),
                                    [this](const ShownWarning &warning) {
                                        return warning.image &&
                                               warning.image->source == warned_waiting_;
                                    }));
                 checkCountedWarnings("the waiting image removed");
                 auto &state = frame_->document_->state;
                 state.gui_state["export_despite_warnings"] = warned_export_despite_;
                 frame_->unchecked_sources_.clear();
                 frame_->warnings_window_->Close();
                 check("the Warnings window closes", !frame_->warnings_window_);
             }});
        steps_.push_back(
            {"queue window: columns under headers that resize them",
             [this] { frame_->showTasks(); },
             [this] { return frame_->task_window_ && frame_->task_window_->IsShown(); },
             [this] {
                 auto *list = queueList();
                 check("the Queue lists its tasks under column headers",
                       list && list->GetColumnCount() == 3 && !list->HasFlag(wxDV_NO_HEADER));
                 if (!list || list->GetColumnCount() != 3)
                     return;
                 bool resizable = true;
                 for (unsigned int column = 0; column < list->GetColumnCount(); ++column)
                     resizable = resizable && list->GetColumn(column)->IsResizeable();
                 check("each of its columns can be resized", resizable);
                 queue_image_width_ = list->GetColumn(1)->GetWidth() + 40;
                 list->GetColumn(1)->SetWidth(queue_image_width_);
             }});
        steps_.push_back({"queue window: a column widened, the window closed", [] {},
                          [this] {
                              const auto *list = queueList();
                              return list && list->GetColumn(1)->GetWidth() == queue_image_width_;
                          },
                          [this] { frame_->task_window_->Close(); }});
        steps_.push_back({"queue window: opened again, its column as wide", [] {},
                          [this] { return !frame_->task_window_; },
                          [this] {
                              frame_->showTasks();
                              const auto *list = queueList();
                              check("the Queue opens again", list != nullptr);
                          }});
        steps_.push_back({"queue window: the widened column restored", [] {},
                          [this] {
                              const auto *list = queueList();
                              return list && list->GetColumnCount() == 3 &&
                                     list->GetColumn(1)->GetWidth() > 0;
                          },
                          [this] {
#if wxCHECK_VERSION(3, 1, 1)
                              check("the image column has the width it was given",
                                    queueList()->GetColumn(1)->GetWidth() == queue_image_width_);
#endif
                              frame_->task_window_->Close();
                          }});
        steps_.push_back(
            {"import queue: undo while a waiting image is corrected",
             [this] {
                 const auto file = folder_ / "iq-undone.png";
                 cv::imwrite(file.string(), cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                 beginProject({});
                 frame_->document_->state.pending_images.push_back({file, 0, 1, true});
                 frame_->refreshSidebar();
                 iq_image_ = {file, 0};
                 dewarper::gui::BackgroundJobs::self_test_hold_tasks = true;
                 choose(0);
             },
             [this] { return frame_->source_preview_seen_.count(iq_image_) != 0; },
             [this] {
                 iq_choice_ = frame_->crinkle_setting_->GetSelection();
                 chooseItem(frame_->crinkle_setting_, iq_choice_ == 1 ? 2 : 1);
                 const auto *task = frame_->tasks_.findWork(dewarper::gui::TaskKind::Correction,
                                                            iq_image_.first, iq_image_.second);
                 check("a waiting image given another setting is corrected with it at once",
                       task && task->requested && task->state == dewarper::gui::TaskState::Running);
                 frame_->stepHistory(false);
                 check("the setting is undone at once",
                       !frame_->busy_ && frame_->pendingImage(iq_image_) &&
                           !frame_->pendingImage(iq_image_)->applied_settings);
             }});
        steps_.push_back(
            {"import queue: undo while a waiting image is corrected, undone", [] {},
             [this] { return !frame_->busy_; },
             [this] {
                 const auto *image = frame_->pendingImage(iq_image_);
                 const auto *task = frame_->tasks_.findWork(dewarper::gui::TaskKind::Correction,
                                                            iq_image_.first, iq_image_.second);
                 check("the undo leaves the image waiting, its correction with the setting undone "
                       "under way",
                       image && !image->applied_settings && task &&
                           task->state == dewarper::gui::TaskState::Running);
                 dewarper::gui::BackgroundJobs::self_test_hold_tasks = false;
             }});
        steps_.push_back(
            {"import queue: undo while a waiting image is corrected, corrected", [] {},
             [this] { return idle() && !frame_->tasks_.active(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 std::printf("SELF-TEST NOTE: %zu corrected, %zu waiting, its correction %s\n",
                             state.images.size(), state.pending_images.size(),
                             frame_->tasks_.findWork(dewarper::gui::TaskKind::Correction,
                                                     iq_image_.first, iq_image_.second)
                                 ? "queued"
                                 : "not queued");
                 check("a waiting image whose setting was undone while it was corrected is "
                       "corrected with the settings it has",
                       state.pending_images.empty() && state.images.size() == 1 &&
                           automaticChoice(state.images[0].analysisOptions(0).crinkled) ==
                               iq_choice_);
             }});
        steps_.push_back(
            {"import queue: a correction that ends during a job",
             [this] {
                 const auto waiting = folder_ / "iq-during-job.png",
                            other = folder_ / "iq-not-queued.png";
                 beginProject({});
                 auto &state = frame_->document_->state;
                 for (const auto &file : {waiting, other}) {
                     cv::imwrite(file.string(),
                                 cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                     state.pending_images.push_back({file, 0, 1, true});
                 }
                 frame_->unchecked_sources_.insert(other);
                 frame_->refreshSidebar();
                 iq_image_ = {waiting, 0};
                 iq_job_held_ = true;
                 frame_->run(
                     [](const JobCallbacks &callbacks) {
                         while (iq_job_held_ && !callbacks.cancelled())
                             std::this_thread::sleep_for(std::chrono::milliseconds(2));
                         return WorkerResult{};
                     },
                     false);
                 frame_->queueImports();
             },
             [this] { return frame_->deferred_imports_.size() == 1 && !frame_->tasks_.active(); },
             [this] {
                 check("a correction that ends during a job waits for it",
                       frame_->busy_ && frame_->pendingImage(iq_image_));
                 frame_->queueImports();
                 check("a correction that ended during a job is not queued again",
                       !frame_->tasks_.findWork(dewarper::gui::TaskKind::Correction,
                                                iq_image_.first, iq_image_.second));
                 check("Queue Corrections has nothing to queue for it",
                       !frame_->canRequeueCorrections());
                 check("its image is listed as being corrected",
                       frame_->pendingSidebarCaption(*frame_->pendingImage(iq_image_)) ==
                           _(L"Correcting…"));
                 choose(0);
                 check("its image does not ask to be corrected",
                       !frame_->correct_panel_->IsShown());
                 choose(1);
                 check("Correct and Preview waits for the job",
                       frame_->correct_panel_->IsShown() && !frame_->correct_button_->IsEnabled());
                 iq_job_held_ = false;
             }});
        steps_.push_back(
            {"import queue: a correction that ends during a job, joined", [] {},
             [this] { return idle() && !frame_->tasks_.active(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 check("a correction that ended during a job joins the project as the job ends",
                       state.images.size() == 1 && state.pending_images.size() == 1 &&
                           !frame_->pendingImage(iq_image_));
                 frame_->unchecked_sources_.clear();
             }});
        steps_.push_back(
            {"import queue: undo of Add Images while they wait",
             [this] {
                 beginProject({photograph("iq-held-page.png")});
                 choose(0);
                 frame_->tasks_.setPaused(true);
                 wxArrayString paths;
                 for (const auto *name : {"iq-added-1.png", "iq-added-2.png", "iq-added-3.png"}) {
                     const auto file = folder_ / name;
                     cv::imwrite(file.string(),
                                 cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                     paths.Add(displayPath(file));
                 }
                 frame_->addImages(paths);
                 check("the images added wait, their work queued",
                       frame_->document_->state.pending_images.size() == 3 &&
                           frame_->tasks_.active());
                 frame_->stepHistory(false);
             },
             [this] { return !frame_->busy_; },
             [this] {
                 const auto &state = frame_->document_->state;
                 const auto &tasks = frame_->tasks_.tasks();
                 std::printf("SELF-TEST NOTE: %zu waiting, %zu tasks\n",
                             state.pending_images.size(), tasks.size());
                 check("the undo takes the images added out, and their work",
                       state.pending_images.empty() && state.images.size() == 1 &&
                           std::all_of(tasks.begin(), tasks.end(), [&](const auto &task) {
                               const SourceKey image{task.source, task.frame};
                               return task.kind == dewarper::gui::TaskKind::Export ||
                                      state.imageOf(image) || frame_->pendingImage(image);
                           }));
                 frame_->tasks_.clear();
                 frame_->tasks_.setPaused(false);
             }});
        steps_.push_back(
            {"import queue: the list refreshed while many images wait",
             [this] {
                 beginProject({});
                 auto &state = frame_->document_->state;
                 for (int index = 0; index < 60; ++index) {
                     char name[32];
                     std::snprintf(name, sizeof name, "iq-row-%02d.png", index);
                     state.pending_images.push_back({folder_ / name, 0, 1, true});
                 }
                 frame_->refreshSidebar();
                 frame_->tasks_.setPaused(true);
                 frame_->queueImports();
                 for (const auto &task : frame_->tasks_.tasks())
                     frame_->tasks_.setPriority(task.id, kUnrankedTask);
                 state.pending_images.push_back({folder_ / "iq-a-row.png", 0, 1, true});
                 frame_->refreshSidebar();
                 iq_refreshed_ = std::chrono::steady_clock::now();
             },
             [this] {
                 return std::chrono::steady_clock::now() - iq_refreshed_ >
                        std::chrono::milliseconds(300);
             },
             [this] {
                 const auto [first, last] = frame_->image_list_->visibleRows();
                 std::size_t distant = 0;
                 bool far_kept = true, in_view = true;
                 for (const auto &task : frame_->tasks_.tasks()) {
                     const auto row = frame_->sidebar_order_.find({task.source, task.frame, 0});
                     if (row == frame_->sidebar_order_.end())
                         continue;
                     if (row->second > last + (last - first)) {
                         ++distant;
                         far_kept = far_kept && task.priority == kUnrankedTask;
                     } else if (row->second >= first && row->second < last)
                         in_view = in_view && task.priority == 2;
                 }
                 std::printf("SELF-TEST NOTE: rows %zu to %zu in view, %zu tasks of rows far "
                             "from it\n",
                             first, last, distant);
                 check("a refresh of the list leaves the work of rows far from view as it was",
                       distant > 0 && far_kept);
                 check("the work of the rows in view takes their rows' priority", in_view);
                 iq_view_ = {first, last};
                 frame_->image_list_->selfTestScrollToRow(frame_->sidebar_pages_.size() - 1);
                 frame_->image_list_->selfTestViewportMoved();
                 iq_refreshed_ = std::chrono::steady_clock::now();
             }});
        steps_.push_back(
            {"import queue: the list refreshed while many images wait, scrolled", [] {},
             [this] {
                 return std::chrono::steady_clock::now() - iq_refreshed_ >
                        std::chrono::milliseconds(300);
             },
             [this] {
                 const auto [first, last] = frame_->image_list_->visibleRows();
                 if (last > first) {
                     const auto [before, before_last] = iq_view_;
                     const auto near_before = before_last + (before_last - before);
                     bool in_view = true, left = true;
                     for (const auto &task : frame_->tasks_.tasks()) {
                         const auto row = frame_->sidebar_order_.find({task.source, task.frame, 0});
                         if (row == frame_->sidebar_order_.end())
                             continue;
                         if (row->second >= first && row->second < last)
                             in_view = in_view && task.priority == 2;
                         else if (row->second < near_before && row->second + (last - first) < first)
                             left = left && task.priority == 0;
                     }
                     check("the work of rows scrolled into view takes their rows' priority",
                           in_view);
                     check("the work of rows that left the view takes theirs", left);
                 }
                 frame_->tasks_.clear();
                 frame_->tasks_.setPaused(false);
                 beginProject({});
             }});
        steps_.push_back(
            {"import queue: rows added above the page on display", [] {}, [this] { return idle(); },
             [this] {
                 beginProject({});
                 auto &state = frame_->document_->state;
                 const auto add = [&](const std::string &name) {
                     const auto file = folder_ / name;
                     if (!fs::exists(file))
                         cv::imwrite(file.string(),
                                     cv::Mat(320, 240, CV_8UC3, cv::Scalar(240, 241, 242)));
                     state.pending_images.push_back({file, 0, 1, true});
                     frame_->unchecked_sources_.insert(file);
                 };
                 for (int index = 0; index < 60; ++index) {
                     char name[32];
                     std::snprintf(name, sizeof name, "iq-row-%02d.png", index);
                     add(name);
                 }
                 frame_->refreshSidebar();
                 choose(40);
                 const auto shown = frame_->displayed_page_;
                 for (const bool selected : {true, false}) {
                     const std::string how = selected ? ", the page selected" : ", none selected";
                     if (!selected)
                         frame_->image_list_->DeselectAll();
                     frame_->image_list_->selfTestScrollToRow(0);
                     const auto view = frame_->image_list_->visibleRows();
                     add(selected ? "iq-a-row.png" : "iq-b-row.png");
                     frame_->refreshSidebar();
                     const auto after = frame_->image_list_->visibleRows();
                     std::printf("SELF-TEST NOTE: rows %zu to %zu in view, then %zu to %zu%s\n",
                                 view.first, view.second, after.first, after.second, how.c_str());
                     check("the page on display stays the current row" + how,
                           frame_->displayed_page_ == shown &&
                               frame_->image_list_->GetCurrent() ==
                                   static_cast<int>(frame_->sidebar_order_.at(*shown)));
                     check("rows added above the page on display leave the list where it was "
                           "scrolled" +
                               how,
                           after == view);
                 }
                 auto *list = frame_->image_list_;
                 list->selfTestScrollToRow(static_cast<std::size_t>(list->GetCurrent()));
                 add("iq-c-row.png");
                 frame_->refreshSidebar();
                 const auto [first, last] = list->visibleRows();
                 const auto current = static_cast<std::size_t>(list->GetCurrent());
                 check("the page on display in view stays in view as rows come above it",
                       last == first || (current >= first && current < last));
                 frame_->unchecked_sources_.clear();
                 beginProject({photograph("iq-after.png")});
             }});
        steps_.push_back({"reduced preview: a page of hairlines",
                          [this] {
                              beginProject({hairlinePage()});
                              choose(0);
                          },
                          [this] { return idle(); }, [] {}});
        steps_.push_back(
            {"reduced preview: the page shown", [] {},
             [this] { return idle() && !hairlinesShown().empty(); },
             [this] {
                 const auto shown = hairlinesShown();
                 cv::imwrite((folder_ / "reduced-preview.png").string(), shown);
#ifdef __WXOSX__
                 frame_->canvas_->fitToWindow();
                 frame_->Update();
                 check("reduced preview: the window pictured",
                       dewarper::gui::selfTestSnapshot(
                           frame_, false, (folder_ / "reduced-preview-window.png").string()));
#endif
                 check("reduced preview: the page's preview is smaller than its output",
                       shown.rows * 1.3 < kHairlinePhotograph.height);
                 check("reduced preview: its hairlines stay whole", hairlineContrast(shown) >= .1);
             }});
        steps_.push_back(
            {"kept plans: pages with content crops, shown",
             [this] {
                 beginProject({printedPage(0), printedPage(1), printedPage(2)});
                 auto &state = frame_->document_->state;
                 state.gui_state["export_despite_warnings"] = true;
                 const char *backgrounds[] = {"photographed", "paper", "transparent"};
                 for (std::size_t i = 0; i < state.images.size(); ++i) {
                     auto &rendering = state.images[i].renderOptions(0);
                     rendering.crop = "content";
                     rendering.extra_crop_margin = 12;
                     rendering.crop_background = backgrounds[i];
                 }
                 frame_->refreshSidebar();
                 choose(0);
             },
             [this] { return idle() && keptPlan(frame_->document_->state.images[0], 0); }, [] {}});
        for (int image = 1; image < 3; ++image)
            steps_.push_back(
                {"kept plans: pages with content crops, shown", [this, image] { choose(image); },
                 [this, image] {
                     return idle() && keptPlan(frame_->document_->state.images[image], 0);
                 },
                 [this, image] {
                     check("a page shown is planned and keeps its plan, compactly",
                           keptPlan(frame_->document_->state.images[image], 0)->kept != nullptr);
                 }});
        steps_.push_back({"kept plans: the pages' measurements evicted, their plans kept",
                          [] {
                              engine::setPixelMemoryBudget(1);
                              engine::setPixelMemoryBudget(dewarper::gui::pixelMemoryBudget());
                          },
                          [this] { return idle(); },
                          [this] {
                              bool evicted = true, kept = true;
                              for (const auto &image : frame_->document_->state.images) {
                                  const auto plan = keptPlan(image, 0);
                                  evicted = evicted && !measured(image, 0);
                                  kept = kept && plan && plan->kept;
                              }
                              check("an eviction drops the pages' measurements", evicted);
                              check("an eviction keeps the pages' plans", kept);
                          }});
        steps_.push_back(
            {"kept plans: an export after the eviction plans no page again",
             [this] {
                 exportTo("exports-plans");
                 frame_->exportAllImages();
             },
             [this] { return idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 bool once = true, unmeasured = true, fresh = true;
                 kept_exports_.clear();
                 for (const auto &image : state.images) {
                     const auto files =
                         exportsOf(folder_ / "exports-plans", sourceKey(*image.document));
                     once = once && files.size() == 1;
                     unmeasured = unmeasured && !measured(image, 0);
                     if (files.size() != 1)
                         continue;
                     kept_exports_.push_back(fileBytes(files.front()));
                     auto planned_again = std::make_shared<engine::Document>(*image.document);
                     planned_again->render_cache = engine::detail::makeDocumentRenderCache();
                     auto rendering = image.renderOptions(0);
                     rendering.gpu = gpu_exports;
                     rendering.synthesize_paper = synthesize_paper_preference;
                     const auto output = folder_ / "exports-plans" / "planned-again.tif";
                     engine::exportDocument(*planned_again, output, rendering);
                     fresh = fresh && fileBytes(output) == kept_exports_.back();
                     fs::remove(output);
                 }
                 const auto gpu = engine::gpuStatus();
                 std::cerr << "SELF-TEST NOTE: kept plans: exported "
                           << (gpu_exports && gpu.available ? "on the GPU, " : "on the CPU, ")
                           << gpu.description.english() << '\n';
                 check("the export wrote each image once", once);
                 check("the export planned no page again: their measurements stay evicted",
                       unmeasured);
                 check("the export's files are those of pages planned afresh", fresh);
             }});
        steps_.push_back(
            {"kept plans: a project opened again exports with the plans kept on disk",
             [this] {
                 for (auto &image : frame_->document_->state.images) {
                     image.document = std::make_shared<engine::Document>(*image.document);
                     image.document->render_cache = engine::detail::makeDocumentRenderCache();
                 }
                 exportTo("exports-plans-again");
                 frame_->exportAllImages();
             },
             [this] { return idle(); },
             [this] {
                 const auto &state = frame_->document_->state;
                 bool same = kept_exports_.size() == state.images.size(), unmeasured = true,
                      restored = true;
                 for (std::size_t i = 0; i < state.images.size(); ++i) {
                     const auto &image = state.images[i];
                     const auto files =
                         exportsOf(folder_ / "exports-plans-again", sourceKey(*image.document));
                     same = same && files.size() == 1 && i < kept_exports_.size() &&
                            fileBytes(files.front()) == kept_exports_[i];
                     unmeasured = unmeasured && !measured(image, 0);
                     restored = restored && keptPlan(image, 0);
                 }
                 check("the plans kept on disk are taken back", restored);
                 check("the export planned no page again", unmeasured);
                 check("the export's files are the same as before", same);
                 beginProject({photograph("kept-after.png")});
             }});
#ifdef __WXMSW__
        steps_.push_back(
            {"icons drawn at the display's scale", []{}, [this] { return idle(); },
             [this] {
                 const auto icon = dewarper::gui::taskIcon(dewarper::gui::TaskIcon::Pause, frame_);
                 const auto base = icon.GetDefaultSize();
                 bool exact = icon.IsOk();
                 for (const double scale : {1., 1.5, 2.}) {
                     const auto size = icon.GetPreferredBitmapSizeAtScale(scale);
                     exact = exact &&
                             size == wxSize(wxRound(base.x * scale), wxRound(base.y * scale)) &&
                             icon.GetBitmap(size).GetSize() == size;
                 }
                 check("a toolbar icon is drawn at each scale's own size", exact);
                 const auto glyph = dewarper::gui::drawFontGlyph(
                     "Tahoma", L'W', 36, wxSystemSettings::GetColour(wxSYS_COLOUR_BTNTEXT));
                 check("a font's glyph is drawn at the size asked",
                       glyph.IsOk() && glyph.GetSize() == wxSize(36, 36));
                 bool text = true;
                 for (auto *button : {frame_->zoom_out_button_, frame_->zoom_in_button_})
                     text = text && !button->GetBitmap().IsOk() && !button->GetLabel().empty();
                 check("the zoom buttons show their icons as text", text);
             }});
#endif
    }
    EditorFrame *frame_;
    fs::path folder_;
    wxTimer timer_;
    std::vector<Step> steps_;
    nlohmann::json checks_ = nlohmann::json::array();
    std::size_t index_ = 0;
    bool ticking_ = false;
    std::optional<std::chrono::steady_clock::time_point> started_;
    cv::Mat expected_pixels_;
    wxImage quality_before_;
    CacheImageFormat quality_original_format_ = CacheImageFormat::Jpeg80;
    std::shared_ptr<TaskPreview> quality_result_;
    std::shared_ptr<dewarper::gui::WorkerChannel> quality_channel_;
    std::chrono::steady_clock::time_point quality_posted_;
    std::size_t thumbnail_updates_before_ = 0;
    std::chrono::steady_clock::time_point thumbnail_posted_;
    std::shared_ptr<ExportBatch> failed_export_;
    std::string reviewed_crop_key_;
    bool export_despite_warnings_ = false;
    std::uint64_t failed_task_ = 0;
    std::shared_ptr<ExportBatch> waited_export_;
    std::shared_ptr<ExportBatch> reserving_export_;
    int queue_image_width_ = 0;
    SourceKey warned_spread_, warned_single_, warned_waiting_, revealed_spread_, revealed_single_;
    std::shared_ptr<ExportBatch> many_export_;
    SourceKey many_rotated_, many_cropped_, many_disabled_, many_recorrected_;
    std::vector<SourceKey> many_removed_;
    std::size_t many_progress_ = 0;
    std::chrono::steady_clock::time_point progress_noted_{};
    std::size_t many_expected_ = 0;
    std::vector<std::string> kept_exports_;
    bool warned_export_despite_ = false;
    wxPoint dropped_at_, dropped_to_;
    std::uint64_t dropped_guide_point_ = 0;
    double side_drop_along_ = 0.;
    std::function<wxPoint()> dropped_shown_;
    std::optional<wxPoint> dropped_first_;
    bool dropped_unchanged_ = false;
    std::optional<std::pair<std::uint64_t, wxPoint>> distant_;
    std::uint64_t kept_corner_ = 0, kept_other_corner_ = 0, kept_point_ = 0, kept_guide_point_ = 0;
    wxPoint kept_point_before_, kept_point_after_, kept_other_before_, kept_other_after_;
    cv::Point2d kept_deleted_, guide_place_;
    struct SideDrop {
        int side;
        wxPoint at;
    };
    std::vector<SideDrop> side_drops_;
    std::set<std::uint64_t> kept_ids_;
    std::shared_ptr<engine::Document> dropped_on_;
    std::optional<std::chrono::steady_clock::time_point> redrawn_since_;
    SourceKey iq_image_;
    int iq_choice_ = 0;
    inline static std::atomic<bool> iq_job_held_{false};
    std::chrono::steady_clock::time_point iq_refreshed_;
    std::pair<std::size_t, std::size_t> iq_view_;
    static constexpr int kUnrankedTask = 7;
    std::uint64_t gone_task_ = 0;
    std::uint64_t unreadable_task_ = 0;
    std::shared_ptr<engine::Document> async_before_, uo_original_, music_spread_;
    std::uint64_t async_corner_ = 0;
    std::vector<std::uint64_t> ms_points_;
    std::map<std::uint64_t, cv::Point2d> ms_before_;
    std::size_t ms_count_ = 0;
    std::shared_ptr<engine::Document> da_before_;
    std::uint64_t sl_on_side_ = 0, sl_free_ = 0;
    std::shared_ptr<const engine::Document> held_picture_, held_document_;
    wxImage held_pixels_;
    wxPoint held_drop_;
    std::uint64_t held_id_ = 0;
    ImageCanvas::NewGuide held_guide_;
    cv::Point2d held_fold_;
    std::size_t held_folds_ = 0;
    wxSize bar_window_;
    fs::path pending_project_;
    int pc_crinkles_ = 0, pc_music_ = 0;
    std::shared_ptr<SettingsCopy> copy_settings_;
    std::vector<wxWeakRef<EditorFrame>> restoring_;
    std::vector<fs::path> restored_files_;
    fs::path restored_original_;
    wxWeakRef<EditorFrame> unopened_;
    std::size_t documents_before_ = 0;
    fs::path returned_source_, gone_source_;
    std::size_t returned_warnings_ = 0;
    bool returned_modified_ = false;
    std::optional<PreviewKey> returned_page_;
    std::shared_ptr<engine::Document> returned_document_;
    int folds_answered_ = 0;
    wxWeakRef<EditorFrame> changed_photos_;
    wxWeakRef<EditorFrame> relative_;
    wxWeakRef<EditorFrame> twin_, restored_twin_;
    wxWeakRef<EditorFrame> closed_exports_;
};
