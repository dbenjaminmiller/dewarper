#pragma once
#include "dewarper/project_batch.hpp"
#include "history_memory.hpp"
#include "preview_context.hpp"
#include "project_tasks.hpp"
#include "../cache_memory.hpp"
#include <wx/string.h>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace dewarper::gui {
struct EditorState : dewarper::BatchProject {
    std::shared_ptr<PreviewContext> previews = std::make_shared<PreviewContext>();
    using DraftKey = std::tuple<SourceKey, std::size_t, std::size_t>;
    std::map<DraftKey, SettingsDraft> drafts;
    std::vector<PendingCorrection> corrections;

    EditorState() = default;
    EditorState(dewarper::Project project, const dewarper::SettingDefaults &defaults = {})
        : dewarper::BatchProject(std::move(project), defaults) {
        readCorrections();
        if (!gui_state.contains("settings_drafts") || !gui_state.at("settings_drafts").is_array())
            return;
        const auto draft_defaults =
            dewarper::settingsDraftOf(defaults.analysis, defaults.rendering);
        const auto sources = sourceIndices();
        for (const auto &entry : gui_state.at("settings_drafts")) {
            try {
                const auto mode = entry.at("mode").get<std::size_t>();
                const auto page = entry.at("page").get<std::size_t>();
                const auto image =
                    entry.contains("source")
                        ? imageIndex(sources, {std::filesystem::u8path(
                                                   entry.at("source").get<std::string>()),
                                               entry.value("frame", std::size_t{0})})
                        : std::optional<std::size_t>(entry.at("image").get<std::size_t>());
                if (!image || *image >= images.size() || mode < 1 || mode > kManualPages ||
                    page >= std::min<std::size_t>(mode, 2))
                    continue;
                auto &draft = drafts[{dewarper::sourceKey(*images[*image].document), mode, page}];
                draft = settingsFromJson(entry, draft_defaults);
                if (!entry.contains("pages"))
                    draft.pages = pagesChoice(images[*image].document->options);
            } catch (const std::exception &) {
            }
        }
    }

    using SourceIndices = std::map<SourceKey, std::size_t>;
    SourceIndices sourceIndices() const {
        SourceIndices indices;
        for (std::size_t index = 0; index < images.size(); ++index)
            indices.emplace(dewarper::sourceKey(*images[index].document), index);
        return indices;
    }
    static std::optional<std::size_t> imageIndex(const SourceIndices &indices,
                                                 const SourceKey &source) {
        const auto found = indices.find(source);
        return found == indices.end() ? std::nullopt : std::optional<std::size_t>(found->second);
    }

    std::optional<std::size_t> imageOf(const SourceKey &source) const {
        for (std::size_t index = 0; index < images.size(); ++index)
            if (dewarper::sourceKey(*images[index].document) == source)
                return index;
        return std::nullopt;
    }

    void storeDrafts() {
        storePendingImages();
        gui_state.erase("pending_corrections");
        if (!corrections.empty()) {
            auto entries = nlohmann::json::array();
            for (const auto &correction : corrections)
                entries.push_back(pendingCorrectionJson(correction));
            gui_state["pending_corrections"] = std::move(entries);
        }
        auto entries = nlohmann::json::array();
        const auto sources = sourceIndices();
        for (const auto &[key, draft] : drafts) {
            const auto image = imageIndex(sources, std::get<0>(key));
            if (!image)
                continue;
            auto entry = settingsJson(draft);
            entry["source"] = std::get<0>(key).first.generic_u8string();
            entry["frame"] = std::get<0>(key).second;
            entry["image"] = *image;
            entry["mode"] = std::get<1>(key);
            entry["page"] = std::get<2>(key);
            entries.push_back(std::move(entry));
        }
        gui_state["settings_drafts"] = std::move(entries);
    }

    DraftKey draftKey() const {
        return {dewarper::sourceKey(*current().document), pageMode(*current().document),
                current().page};
    }

  private:
    void readCorrections() {
        const auto saved = gui_state.find("pending_corrections");
        if (saved == gui_state.end() || !saved->is_array())
            return;
        const auto sources = sourceIndices();
        for (const auto &entry : *saved)
            if (auto correction = pendingCorrectionFromJson(entry)) {
                const auto image = imageIndex(sources, correction->image);
                if (image && (correction->page == kWholeImage ||
                              correction->page < images[*image].document->pages.size()))
                    corrections.push_back(std::move(*correction));
            }
    }
};

class EditorHistory {
  public:
    struct Entry {
        EditorState snapshot;
        std::uint64_t marker;
        wxString action;
        HistoryMemory::Footprint memory;
    };
    bool canUndo() const { return !undo_.empty(); }
    bool canRedo() const { return !redo_.empty(); }
    wxString undoAction() const { return canUndo() ? undo_.back().action : wxString(); }
    wxString redoAction() const { return canRedo() ? redo_.back().action : wxString(); }
    const EditorState &undoSnapshot() const { return undo_.back().snapshot; }
    const EditorState &redoSnapshot() const { return redo_.back().snapshot; }
    std::uint64_t marker() const { return current_; }
    bool modified() const { return saved_ != current_; }
    void markSaved() { saved_ = current_; }
    void markSaved(std::optional<std::uint64_t> marker) { saved_ = marker; }
    void changedOutsideHistory() {
        if (saved_ == current_)
            saved_.reset();
    }
    void record(const EditorState &state, const wxString &action) {
        append(undo_, state, current_, action);
        current_ = ++next_;
        if (undo_.size() > 100) {
            release(undo_.front());
            undo_.erase(undo_.begin());
        }
        discard(redo_);
        account();
    }
    void clear() {
        discard(undo_);
        discard(redo_);
        current_ = ++next_;
        account();
    }
    void acceptUndo(const EditorState &replaced) {
        append(redo_, replaced, current_, undo_.back().action);
        current_ = undo_.back().marker;
        release(undo_.back());
        undo_.pop_back();
        account();
    }
    void acceptRedo(const EditorState &replaced) {
        append(undo_, replaced, current_, redo_.back().action);
        current_ = redo_.back().marker;
        release(redo_.back());
        redo_.pop_back();
        account();
    }
    template <class Change> void forEachSnapshot(Change change) {
        HistoryMemory::Documents documents;
        const auto update = [&](Entry &entry) {
            change(entry.snapshot);
            entry.memory = measure(entry, &documents).footprint();
        };
        for (auto &entry : undo_)
            update(entry);
        for (auto &entry : redo_)
            update(entry);
        shared_.clear();
        owned_bytes_ = shared_bytes_ = 0;
        for (const auto &entry : undo_)
            retain(entry);
        for (const auto &entry : redo_)
            retain(entry);
        account();
    }
    std::size_t retainedBytes() const { return residency_->bytes(); }
    std::size_t reconciledBytes() const {
        HistoryMemory memory;
        const auto add = [&](const Entry &entry) {
            measureInto(memory, entry);
            memory.add(entry.memory.shared.capacity() * sizeof(entry.memory.shared.front()));
        };
        for (const auto &entry : undo_)
            add(entry);
        for (const auto &entry : redo_)
            add(entry);
        return memory.bytes() + containersBytes();
    }

  private:
    static void measureInto(HistoryMemory &memory, const Entry &entry) {
        memory.project(entry.snapshot);
        memory.add(entry.action.length() * sizeof(wxChar));
        memory.add(entry.snapshot.drafts.size() *
                   (sizeof(decltype(entry.snapshot.drafts)::value_type) + 3 * sizeof(void *)));
        for (const auto &[key, draft] : entry.snapshot.drafts) {
            memory.path(std::get<0>(key).first);
            memory.draft(draft);
        }
    }
    static HistoryMemory measure(const Entry &entry,
                                 HistoryMemory::Documents *documents = nullptr) {
        HistoryMemory memory(documents);
        measureInto(memory, entry);
        return memory;
    }
    void append(std::vector<Entry> &entries, const EditorState &state, std::uint64_t marker,
                const wxString &action) {
        entries.push_back({state, marker, action, {}});
        auto &entry = entries.back();
        entry.memory = measure(entry).footprint();
        retain(entry);
    }
    void retain(const Entry &entry) {
        owned_bytes_ += entry.memory.owned +
                        entry.memory.shared.capacity() * sizeof(entry.memory.shared.front());
        for (const auto &[key, bytes] : entry.memory.shared) {
            auto &allocation = shared_[key];
            ++allocation.references;
            if (bytes > allocation.bytes) {
                shared_bytes_ += bytes - allocation.bytes;
                allocation.bytes = bytes;
            }
        }
    }
    void release(const Entry &entry) {
        owned_bytes_ -= entry.memory.owned +
                        entry.memory.shared.capacity() * sizeof(entry.memory.shared.front());
        for (const auto &[key, bytes] : entry.memory.shared) {
            const auto found = shared_.find(key);
            if (--found->second.references == 0) {
                shared_bytes_ -= found->second.bytes;
                shared_.erase(found);
            }
        }
    }
    void discard(std::vector<Entry> &entries) {
        for (const auto &entry : entries)
            release(entry);
        entries.clear();
    }
    std::size_t containersBytes() const {
        return (undo_.capacity() + redo_.capacity()) * sizeof(Entry) +
               shared_.size() * (sizeof(decltype(shared_)::value_type) + 3 * sizeof(void *));
    }
    void account() {
        residency_->setBytes(owned_bytes_ + shared_bytes_ + containersBytes());
        detail::CacheMemory::instance().trim();
    }
    struct SharedAllocation {
        std::size_t references = 0, bytes = 0;
    };
    std::map<HistoryMemory::SharedKey, SharedAllocation> shared_;
    std::size_t owned_bytes_ = 0, shared_bytes_ = 0;
    std::shared_ptr<detail::CacheResidency> residency_ =
        detail::CacheResidency::track([] { return false; });
    std::vector<Entry> undo_, redo_;
    std::uint64_t next_ = 0, current_ = 0;
    std::optional<std::uint64_t> saved_;
};
} // namespace dewarper::gui
