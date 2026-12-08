#pragma once

#include "dewarper/project_batch.hpp"
#include <algorithm>
#include <filesystem>
#include <set>
#include <string_view>
#include <vector>

namespace dewarper::gui {
class SourceAccessHintReader final : public nlohmann::json_sax<nlohmann::json> {
  public:
    explicit SourceAccessHintReader(std::size_t length) : length_(length) {}

    bool null() override { return scalar(); }
    bool boolean(bool) override { return scalar(); }
    bool number_integer(number_integer_t) override { return scalar(); }
    bool number_unsigned(number_unsigned_t) override { return scalar(); }
    bool number_float(number_float_t, const string_t &) override { return scalar(); }
    bool binary(binary_t &) override { return scalar(); }
    bool string(string_t &text) override {
        if (frames_.empty())
            return true;
        const auto &frame = frames_.back();
        if (frame.role == Role::Root && frame.key == "format") {
            if (format_seen_)
                invalid_ = true;
            format_seen_ = true;
            format_ = text;
        } else if (!text.empty() && text.find('\0') == std::string::npos) {
            if ((frame.role == Role::ActiveSource && frame.key == "path") ||
                ((frame.role == Role::SelectedPending || frame.role == Role::PendingImage) &&
                 frame.key == "source"))
                append(project_, text);
            else if (frame.role == Role::SessionSource && frame.key == "absolute_path")
                append(session_, text);
        }
        return true;
    }
    bool key(string_t &name) override {
        if (!frames_.empty())
            frames_.back().key = name;
        return true;
    }
    bool start_object(std::size_t) override { return open(false); }
    bool start_array(std::size_t) override { return open(true); }
    bool end_object() override { return close(); }
    bool end_array() override { return close(); }
    bool parse_error(std::size_t position, const std::string &,
                     const nlohmann::detail::exception &) override {
        invalid_ = invalid_ || position != length_ + 1;
        return false;
    }
    std::vector<std::filesystem::path> takeHints() {
        if (!invalid_ && format_ == "dewarper-project")
            return std::move(project_);
        if (!invalid_ && format_ == "dewarper-session")
            return std::move(session_);
        return {};
    }

  private:
    enum class Role {
        Root,
        ActiveSource,
        GuiState,
        PendingImages,
        PendingImage,
        SelectedPending,
        SessionSource,
        Other
    };
    struct Frame {
        Role role;
        std::string key;
    };
    static void append(std::vector<std::filesystem::path> &hints, const std::string &text) {
        const auto path = std::filesystem::u8path(text);
        if (hints.size() < 8 && std::none_of(hints.begin(), hints.end(), [&](const auto &previous) {
                return previous.parent_path() == path.parent_path();
            }))
            hints.push_back(path);
    }
    bool scalar() {
        if (!frames_.empty() && frames_.back().role == Role::Root && frames_.back().key == "format")
            invalid_ = true;
        return true;
    }
    bool open(bool array) {
        scalar();
        if (frames_.size() >= 64) {
            invalid_ = true;
            return false;
        }
        Role role = Role::Other;
        if (frames_.empty())
            role = array ? Role::Other : Role::Root;
        else {
            const auto &parent = frames_.back();
            if (!array && parent.role == Role::Root) {
                if (parent.key == "active_source")
                    role = Role::ActiveSource;
                else if (parent.key == "gui_state")
                    role = Role::GuiState;
                else if (parent.key == "source")
                    role = Role::SessionSource;
            } else if (parent.role == Role::GuiState) {
                if (array && parent.key == "pending_images")
                    role = Role::PendingImages;
                else if (!array && parent.key == "selected_pending_image")
                    role = Role::SelectedPending;
            } else if (!array && parent.role == Role::PendingImages)
                role = Role::PendingImage;
        }
        frames_.push_back({role, {}});
        return true;
    }
    bool close() {
        frames_.pop_back();
        return true;
    }

    std::size_t length_;
    std::vector<Frame> frames_;
    std::string format_;
    bool format_seen_ = false, invalid_ = false;
    std::vector<std::filesystem::path> project_, session_;
};

inline std::vector<std::filesystem::path> sourceAccessHints(std::string_view prefix) {
    prefix = prefix.substr(0, std::size_t(1) << 16);
    try {
        SourceAccessHintReader reader(prefix.size());
        nlohmann::json::sax_parse(prefix.begin(), prefix.end(), &reader);
        return reader.takeHints();
    } catch (const std::exception &) {
        return {};
    }
}

inline std::filesystem::path
sourceAccessRoot(const std::filesystem::path &source,
                 const std::vector<std::filesystem::path> &protected_roots) {
    const auto path = source.lexically_normal();
    for (const auto &root : protected_roots) {
        const auto match = std::mismatch(root.begin(), root.end(), path.begin(), path.end());
        if (match.first == root.end())
            return root;
    }
    auto part = path.begin();
    if (part != path.end() && *part++ == "/" && part != path.end() && *part++ == "Volumes" &&
        part != path.end())
        return std::filesystem::path("/Volumes") / *part;
    return {};
}

template <typename ReadSource>
void preflightSourceAccess(const BatchProject &project, std::filesystem::path selected,
                           const std::vector<std::filesystem::path> &protected_roots,
                           ReadSource &&read_source, const PipelineCallbacks &callbacks = {}) {
    const auto stop_if_cancelled = [&] {
        if (callbacks.cancelled && callbacks.cancelled())
            throw OperationCancelled();
    };
    if (selected.empty()) {
        if (!project.images.empty())
            selected = project.current().document->source_path;
        else if (!project.pending_images.empty())
            selected = project.pending_images.front().source;
    }
    std::set<std::filesystem::path> checked, attempted;
    const auto check = [&](const std::filesystem::path &source, bool active = false) {
        stop_if_cancelled();
        if (source.empty())
            return;
        const auto root = sourceAccessRoot(source, protected_roots);
        if (!active && (root.empty() || checked.count(root)))
            return;
        if (attempted.insert(source).second) {
            bool read = false;
            try {
                read = read_source(source);
            } catch (const std::filesystem::filesystem_error &) {
            }
            if (read)
                checked.insert(root);
        }
        stop_if_cancelled();
    };
    check(selected, true);
    for (const auto &image : project.images)
        check(image.document->source_path);
    for (const auto &pending : project.pending_images)
        check(pending.source);
}
} // namespace dewarper::gui
