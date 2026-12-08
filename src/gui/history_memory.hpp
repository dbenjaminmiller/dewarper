#pragma once
#include "dewarper/project_batch.hpp"
#include <set>
#include <map>
#include <type_traits>

namespace dewarper::gui {
class HistoryMemory {
  public:
    struct SharedKey {
        const void *address;
        bool pixels;
        bool operator<(const SharedKey &other) const {
            return pixels != other.pixels ? pixels < other.pixels
                                          : std::less<const void *>{}(address, other.address);
        }
    };
    struct Footprint {
        std::size_t owned = 0;
        std::vector<std::pair<SharedKey, std::size_t>> shared;
    };
    struct DocumentMemory {
        std::size_t metadata = 0;
        std::map<const void *, std::size_t> matrices;
    };
    using Documents = std::map<const Document *, DocumentMemory>;
    explicit HistoryMemory(Documents *documents = nullptr) : known_documents_(documents) {}
    Footprint footprint() const {
        auto owned = bytes_;
        for (const auto &[key, bytes] : shared_)
            owned -= bytes;
        return {owned, {shared_.begin(), shared_.end()}};
    }
    std::size_t bytes() const { return bytes_; }
    template <class T> void allocation(const std::vector<T> &value) {
        bytes_ += value.capacity() * sizeof(T);
    }
    void string(const std::string &value) { bytes_ += value.capacity(); }
    void path(const std::filesystem::path &value) {
        bytes_ += value.native().capacity() * sizeof(std::filesystem::path::value_type);
    }
    void json(const nlohmann::json &value) {
        if (value.is_object()) {
            bytes_ +=
                value.size() * (sizeof(nlohmann::json::object_t::value_type) + 3 * sizeof(void *));
            for (auto it = value.begin(); it != value.end(); ++it) {
                string(it.key());
                json(it.value());
            }
        } else if (value.is_array()) {
            const auto &array = value.get_ref<const nlohmann::json::array_t &>();
            allocation(array);
            for (const auto &item : array)
                json(item);
        } else if (value.is_string())
            string(value.get_ref<const std::string &>());
        else if (value.is_binary())
            bytes_ += value.get_binary().capacity();
    }
    void draft(const SettingsDraft &value) {
        string(value.analysis_size);
        string(value.height);
        string(value.scale);
        string(value.width);
    }
    void rendering(const RenderOptions &value) {
        string(value.crop);
        string(value.crop_background);
    }
    void image(const ProjectImage &value) {
        mode(value);
        for (const auto *kept : {&value.one_page, &value.two_page, &value.manual_pages})
            if (*kept)
                mode(**kept);
    }
    void project(const BatchProject &value) {
        allocation(value.images);
        for (const auto &entry : value.images)
            image(entry);
        json(value.gui_state);
        string(value.created_with);
        path(value.output_directory);
        path(value.diagnostics_directory);
        allocation(value.pending_images);
        for (const auto &pending : value.pending_images) {
            path(pending.source);
            if (pending.draft)
                draft(*pending.draft);
            if (pending.applied_settings)
                draft(*pending.applied_settings);
            if (pending.crop_background)
                string(*pending.crop_background);
        }
    }
    void document(const std::shared_ptr<Document> &value) {
        if (!value || !documents_.insert(value.get()).second)
            return;
        if (known_documents_) {
            const auto known = known_documents_->find(value.get());
            if (known != known_documents_->end()) {
                shared({value.get(), false}, known->second.metadata);
                for (const auto &[address, bytes] : known->second.matrices)
                    shared({address, true}, bytes);
                return;
            }
        }
        const auto before = bytes_;
        const auto pixels_before = matrix_bytes_;
        auto *const previous_matrices = document_matrices_;
        std::map<const void *, std::size_t> document_matrices;
        document_matrices_ = &document_matrices;
        bytes_ += sizeof(Document);
        path(value->source_path);
        json(value->assessment);
        allocation(value->pages);
        for (const auto &page : value->pages) {
            allocation(page.staves);
            for (const auto &staff : page.staves) {
                allocation(staff.x);
                allocation(staff.y);
            }
            allocation(page.controls);
            model(page.model);
            if (page.automatic_model)
                model(*page.automatic_model);
            if (page.evidence) {
                const auto &evidence = *page.evidence;
                points(evidence.text_baselines);
                string(evidence.reference_boundary);
                const auto edges = [&](const auto &map) {
                    bytes_ +=
                        map.size() * (sizeof(typename std::decay_t<decltype(map)>::value_type) +
                                      3 * sizeof(void *));
                    for (const auto &[key, line] : map) {
                        string(key);
                        allocation(line);
                    }
                };
                edges(evidence.page_edges);
                edges(evidence.physical_page_edges);
                allocation(evidence.reference_lines);
                for (const auto &line : evidence.reference_lines) {
                    string(line.name);
                    allocation(line.points);
                }
            }
            if (page.folds) {
                allocation(*page.folds);
                for (const auto &fold : *page.folds) {
                    allocation(fold.fold.points);
                    allocation(fold.fold.editable_points);
                    json(fold.fold.diagnostics);
                    json(fold.diagnostics);
                }
            }
        }
        const auto metadata = bytes_ - before - (matrix_bytes_ - pixels_before);
        shared_.emplace(SharedKey{value.get(), false}, metadata);
        document_matrices_ = previous_matrices;
        if (known_documents_)
            known_documents_->emplace(value.get(),
                                      DocumentMemory{metadata, std::move(document_matrices)});
    }
    void add(std::size_t bytes) { bytes_ += bytes; }

  private:
    template <class T> void points(const std::vector<std::vector<T>> &value) {
        allocation(value);
        for (const auto &line : value)
            allocation(line);
    }
    void shared(SharedKey key, std::size_t bytes) {
        if (shared_.emplace(key, bytes).second) {
            bytes_ += bytes;
            if (key.pixels)
                matrix_bytes_ += bytes;
        }
    }
    void matrix(const cv::Mat &value) {
        if (value.empty())
            return;
        const auto bytes = static_cast<std::size_t>(value.dataend - value.datastart);
        if (document_matrices_)
            document_matrices_->emplace(value.datastart, bytes);
        shared({value.datastart, true}, bytes);
    }
    void model(const PageModel &value) {
        json(value.diagnostics);
        matrix(value.height_grid);
        matrix(value.offset_grid);
    }
    void mode(const PageModeState &value) {
        document(value.document);
        rendering(value.rendering);
        allocation(value.page_rendering);
        for (const auto &options : value.page_rendering)
            rendering(options);
        allocation(value.page_analysis);
        bytes_ += (value.page_enabled.capacity() + 7) / 8;
    }
    std::size_t bytes_ = 0;
    std::set<const Document *> documents_;
    std::map<SharedKey, std::size_t> shared_;
    Documents *known_documents_ = nullptr;
    std::map<const void *, std::size_t> *document_matrices_ = nullptr;
    std::size_t matrix_bytes_ = 0;
};
} // namespace dewarper::gui
