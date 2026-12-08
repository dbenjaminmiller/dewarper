struct MemoryReading {
    double system = 0;
    double in_use = 0, held = 0;
    std::string figures;
};
static double mebibytes(double bytes) { return bytes / (1024. * 1024.); }
#ifdef __linux__
static std::map<std::string, double> procMebibytes(const char *file) {
    std::map<std::string, double> figures;
    std::ifstream input(file);
    std::string line;
    while (std::getline(input, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos)
            continue;
        std::istringstream rest(line.substr(colon + 1));
        double value = 0;
        std::string unit;
        if (rest >> value >> unit && unit == "kB")
            figures[line.substr(0, colon)] = value / 1024;
    }
    return figures;
}
#endif
MemoryReading readMemory(const std::string &label) {
    MemoryReading reading;
    std::ostringstream figures;
    figures << std::fixed << std::setprecision(1);
#if defined(__linux__)
    auto status = procMebibytes("/proc/self/status");
    auto rollup = procMebibytes("/proc/self/smaps_rollup");
    reading.system = status["RssAnon"];
    figures << "RssAnon " << status["RssAnon"] << " (VmRSS " << status["VmRSS"] << ", files "
            << status["RssFile"] << "), Pss " << rollup["Pss"] << ", anonymous mappings "
            << rollup["Anonymous"];
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 33)
    const auto info = mallinfo2();
    reading.in_use = mebibytes(double(info.uordblks) + double(info.hblkhd));
    reading.held = mebibytes(double(info.arena) + double(info.hblkhd));
    std::size_t arenas = 0;
    const auto file = folder_ / ("malloc-info-" + label + ".xml");
    if (FILE *output = std::fopen(file.string().c_str(), "w")) {
        malloc_info(0, output);
        std::fclose(output);
        std::ifstream input(file);
        const std::string xml{std::istreambuf_iterator<char>(input),
                              std::istreambuf_iterator<char>()};
        for (auto at = xml.find("<heap nr="); at != std::string::npos;
             at = xml.find("<heap nr=", at + 1))
            ++arenas;
    }
    figures << "; glibc malloc: in use " << reading.in_use << " (of it mapped alone "
            << mebibytes(double(info.hblkhd)) << "), free in its arenas "
            << mebibytes(double(info.fordblks)) << ", arenas' memory "
            << mebibytes(double(info.arena)) << " in " << arenas
            << " arenas, releasable at the top " << mebibytes(double(info.keepcost));
#endif
#elif defined(__APPLE__)
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) ==
        KERN_SUCCESS) {
        reading.system = mebibytes(double(vm.phys_footprint));
        figures << "footprint " << reading.system << " (resident "
                << mebibytes(double(vm.resident_size)) << ", internal "
                << mebibytes(double(vm.internal)) << ", compressed "
                << mebibytes(double(vm.compressed)) << ")";
    }
    malloc_statistics_t zones{};
    malloc_zone_statistics(nullptr, &zones);
    reading.in_use = mebibytes(double(zones.size_in_use));
    reading.held = mebibytes(double(zones.size_allocated));
    figures << "; malloc zones: in use " << reading.in_use << " in " << zones.blocks_in_use
            << " blocks, held " << reading.held << ", most in use "
            << mebibytes(double(zones.max_size_in_use));
    if (std::getenv("DEWARPER_SELF_TEST_MEMORY_TOOLS")) {
        const auto pid = std::to_string(getpid());
        const auto run = [&](const std::string &command, const std::string &name) {
            const auto file = folder_ / (name + "-" + label + ".txt");
            std::system((command + " > '" + file.string() + "' 2>&1").c_str());
        };
        run("/usr/bin/vmmap --summary " + pid, "vmmap");
        if (std::getenv("MallocStackLogging") && label.rfind("open", 0) != 0) {
            run("/usr/bin/malloc_history " + pid + " -q -allBySize", "malloc-history");
            run("/usr/bin/malloc_history " + pid + " -q -callTree -invert -ignoreThreads",
                "malloc-tree");
        }
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof counters;
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
                             sizeof counters)) {
        reading.system = mebibytes(
            double(counters.PrivateUsage ? counters.PrivateUsage : counters.WorkingSetSize));
        figures << "private " << mebibytes(double(counters.PrivateUsage)) << ", working set "
                << mebibytes(double(counters.WorkingSetSize));
    }
    std::vector<HANDLE> heaps(GetProcessHeaps(0, nullptr) + 16);
    heaps.resize(GetProcessHeaps(static_cast<DWORD>(heaps.size()), heaps.data()));
    double busy = 0, unused = 0;
    for (const auto heap : heaps) {
        if (!HeapLock(heap))
            continue;
        PROCESS_HEAP_ENTRY entry{};
        while (HeapWalk(heap, &entry))
            if (entry.wFlags & PROCESS_HEAP_ENTRY_BUSY)
                busy += double(entry.cbData) + entry.cbOverhead;
            else if (!(entry.wFlags & (PROCESS_HEAP_REGION | PROCESS_HEAP_UNCOMMITTED_RANGE)))
                unused += double(entry.cbData) + entry.cbOverhead;
        HeapUnlock(heap);
    }
    reading.in_use = mebibytes(busy);
    reading.held = mebibytes(busy + unused);
    figures << "; " << heaps.size() << " heaps: in use " << reading.in_use << ", free in them "
            << mebibytes(unused);
#endif
    reading.figures = figures.str();
    return reading;
}
void noteMemory(const std::string &when, const MemoryReading &reading) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::steady_clock::now() - memory_began_)
                             .count();
    std::printf("SELF-TEST NOTE: project memory: %s (%llds): %.1f MiB (allocator: in use %.1f, "
                "held %.1f); %s\n",
                when.c_str(), static_cast<long long>(seconds), reading.system, reading.in_use,
                reading.held, reading.figures.c_str());
    std::fflush(stdout);
}
static std::size_t memoryImages() { return manyCount(); }
static int memoryProjects() {
    const char *asked = std::getenv("DEWARPER_SELF_TEST_MEMORY_PROJECTS");
    return asked && std::atoi(asked) > 0 ? std::atoi(asked) : 3;
}
EditorFrame *openMemoryProject() {
    auto *manager = application().manager();
    std::set<const wxObject *> before;
    for (const auto *document : manager->GetDocuments())
        before.insert(document);
    application().newProject();
    for (auto *document : manager->GetDocuments())
        if (!before.count(document))
            return static_cast<DewarperDocument *>(document)->editor();
    return nullptr;
}
bool memoryProjectDone() const {
    const auto *frame = memory_frame_.get();
    if (!frame)
        return false;
    const auto &state = frame->document_->state;
    return !state.images.empty() && state.pending_images.empty() && !frame->tasks_.active() &&
           !frame->busy_ && !frame->sidebar_timer_.IsRunning() && idle();
}
std::size_t memoryProgress() const {
    const auto *frame = memory_frame_.get();
    if (!frame)
        return 0;
    const auto &state = frame->document_->state;
    std::size_t inspected = 0;
    for (const auto &image : state.pending_images)
        inspected += image.inspected;
    return 2 * state.images.size() + inspected + frame->source_preview_seen_.size() +
           frame->tasks_.completedCount();
}
bool memorySettled() {
    const auto now = std::chrono::steady_clock::now();
    if (memory_closing_ || !idle() || (memory_frame_ && memory_frame_->busy_) ||
        dewarper::gui::self_test_releases < memory_releases_ + memory_closed_) {
        memory_settled_since_ = now;
        return false;
    }
    return now - memory_settled_since_ > std::chrono::seconds(2);
}
void buildMemorySteps() {
    if (underWine() && !std::getenv("DEWARPER_SELF_TEST_STEPS"))
        return;
    steps_.push_back({"project memory: before the first project",
                      [this] {
                          beginProject({});
                          memory_began_ = std::chrono::steady_clock::now();
                          memory_frame_ = openMemoryProject();
                          memory_settled_since_ = std::chrono::steady_clock::now();
                          memory_readings_.clear();
                          memory_kept_.clear();
                          memory_kept_counts_.clear();
                          memory_releases_ = dewarper::gui::self_test_releases;
                          memory_closed_ = 0;
                      },
                      [this] { return memorySettled(); },
                      [this] {
                          check("a new project opens", memory_frame_ != nullptr);
                          memory_readings_.push_back(readMemory("before"));
                          noteMemory("before the first project", memory_readings_.back());
                      }});
    for (int project = 1; project <= memoryProjects(); ++project) {
        const auto number = std::to_string(project);
        steps_.push_back({"project memory: project " + number + ": many images added",
                          [this] {
                              memory_frame_->addImages(manyPages(0, int(memoryImages())));
                              memory_progress_ = memoryProgress();
                              memory_round_ = std::chrono::steady_clock::now();
                          },
                          [this] { return memoryProgress() > memory_progress_; }, [] {}});
        for (int round = 0; round < 40; ++round)
            steps_.push_back({"project memory: project " + number + ": correcting",
                              [this] {
                                  memory_progress_ = memoryProgress();
                                  memory_round_ = std::chrono::steady_clock::now();
                              },
                              [this] {
                                  return memoryProjectDone() ||
                                         (memoryProgress() >= memory_progress_ + 3 &&
                                          std::chrono::steady_clock::now() - memory_round_ >
                                              std::chrono::seconds(45));
                              },
                              [] {}});
        steps_.push_back(
            {"project memory: project " + number + ": corrected", [] {},
             [this] { return memoryProjectDone(); },
             [this, number] {
                 const auto &state = memory_frame_->document_->state;
                 check("project memory: project " + number + "'s images are all corrected",
                       state.images.size() == memoryImages() && state.pending_images.empty());
                 noteMemory("project " + number + " corrected", readMemory("open-" + number));
             }});
        steps_.push_back(
            {"project memory: project " + number + ": a new project opened, it closed",
             [this] {
                 auto *closing = memory_frame_.get();
                 memory_kept_.clear();
                 memory_kept_caches_.clear();
                 memory_kept_pixels_.clear();
                 for (const auto &image : closing->document_->state.images) {
                     memory_kept_.push_back(image.document);
                     memory_kept_caches_.push_back(image.document->render_cache);
                     if (image.document->pixel_store)
                         memory_kept_pixels_.push_back(image.document->pixel_store);
                 }
                 memory_kept_previews_ = closing->document_->state.previews;
                 memory_frame_ = openMemoryProject();
                 memory_closing_ = closing;
                 ++memory_closed_;
                 closing->document_->discard_changes = true;
                 closing->Close();
                 memory_settled_since_ = std::chrono::steady_clock::now();
             },
             [this] { return memorySettled(); },
             [this, number] {
                 check("project memory: a new project opens", memory_frame_ != nullptr);
                 const auto alive = [](const auto &pointers) {
                     return static_cast<std::size_t>(
                         std::count_if(pointers.begin(), pointers.end(),
                                       [](const auto &pointer) { return !pointer.expired(); }));
                 };
                 const auto documents = alive(memory_kept_), caches = alive(memory_kept_caches_),
                            pixels = alive(memory_kept_pixels_);
                 const bool previews = !memory_kept_previews_.expired();
                 const auto shared = previewCache().selfTestEntries();
                 memory_kept_counts_.push_back(documents + caches + pixels + previews +
                                               shared.gone);
                 std::printf(
                     "SELF-TEST NOTE: project memory: project %s closed: kept of it: %zu of "
                     "%zu documents, %zu of %zu render caches, %zu of %zu pixel stores, "
                     "previews' context %s; shared preview cache: %zu entries (%.1f MiB), "
                     "%zu of documents gone (%.1f MiB); retained caches %.1f MiB\n",
                     number.c_str(), documents, memory_kept_.size(), caches,
                     memory_kept_caches_.size(), pixels, memory_kept_pixels_.size(),
                     previews ? "kept" : "gone", shared.entries, mebibytes(double(shared.bytes)),
                     shared.gone, mebibytes(double(shared.gone_bytes)),
                     mebibytes(double(dewarper::detail::CacheMemory::instance().retainedBytes())));
                 const auto released = std::chrono::steady_clock::now().time_since_epoch().count() -
                                       dewarper::gui::self_test_released_at.load();
                 std::printf(
                     "SELF-TEST NOTE: project memory: project %s closed: its memory "
                     "given back %.1f s before (macOS's malloc: %.1f MiB)\n",
                     number.c_str(),
                     std::chrono::duration<double>(std::chrono::steady_clock::duration(released))
                         .count(),
                     mebibytes(double(dewarper::gui::self_test_relieved.load())));
                 memory_readings_.push_back(readMemory("closed-" + number));
                 noteMemory("project " + number + " closed", memory_readings_.back());
             }});
    }
    steps_.push_back(
        {"project memory: each closed project's memory released", [] {}, [] { return true; },
         [this] {
             const auto &before = memory_readings_.front();
             constexpr double kInUse = 64, kSystem = 128;
             bool in_use = true, system = true;
             for (std::size_t project = 1; project < memory_readings_.size(); ++project) {
                 const auto &after = memory_readings_[project];
                 std::printf("SELF-TEST NOTE: project memory: after project %zu closed: %+.1f MiB "
                             "against before the first (allocator in use %+.1f, held %+.1f)\n",
                             project, after.system - before.system, after.in_use - before.in_use,
                             after.held - before.held);
                 in_use = in_use && after.in_use <= before.in_use + kInUse;
                 system = system && after.system <= before.system + kSystem;
             }
             std::fflush(stdout);
             check("project memory: nothing of a closed project is kept",
                   memory_readings_.size() == std::size_t(memoryProjects()) + 1 &&
                       std::all_of(memory_kept_counts_.begin(), memory_kept_counts_.end(),
                                   [](std::size_t kept) { return kept == 0; }));
             check("project memory: the allocator's blocks in use come back after each closed "
                   "project (within 64 MiB)",
                   in_use);
#ifdef __linux__
             check("project memory: the process's memory comes back after each closed "
                   "project (within 128 MiB)",
                   system);
#else
             (void)system;
#endif
         }});
}
wxWeakRef<EditorFrame> memory_frame_, memory_closing_;
std::vector<std::weak_ptr<engine::Document>> memory_kept_;
std::vector<std::weak_ptr<engine::detail::DocumentRenderCache>> memory_kept_caches_;
std::vector<std::weak_ptr<engine::detail::PixelStore>> memory_kept_pixels_;
std::weak_ptr<dewarper::gui::PreviewContext> memory_kept_previews_;
std::vector<MemoryReading> memory_readings_;
std::vector<std::size_t> memory_kept_counts_;
std::size_t memory_progress_ = 0;
int memory_releases_ = 0, memory_closed_ = 0;
std::chrono::steady_clock::time_point memory_round_, memory_settled_since_, memory_began_;
