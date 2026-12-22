#pragma once

#include <wx/checkbox.h>
#include <wx/window.h>

#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace dewarper::gui {
class CheckGroups {
  public:
    struct Row {
        wxString label;
        bool ticked = false;
    };
    struct Group {
        wxString label;
        std::vector<Row> rows;
    };
    struct Position {
        std::size_t group = 0;
        std::optional<std::size_t> row;
    };

    explicit CheckGroups(std::vector<Group> groups) : groups_(std::move(groups)) {}
    const std::vector<Group> &groups() const { return groups_; }
    wxCheckBoxState state(const Position &position) const;
    bool anyTicked() const;
    void press(const Position &position);
    void tickAll(bool ticked);

    std::function<void()> shown, changed;

  private:
    void report() const;

    std::vector<Group> groups_;
};

wxWindow *createCheckTree(wxWindow *parent, const wxSize &size,
                          const std::shared_ptr<CheckGroups> &groups);
} // namespace dewarper::gui
