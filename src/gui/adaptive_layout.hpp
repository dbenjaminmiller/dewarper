#pragma once

#include "wx_compat.hpp"
#include <algorithm>
#include <array>
#include <wx/control.h>
#include <wx/dcclient.h>
#include <wx/sizer.h>
#include <wx/textwrapper.h>

namespace dewarper::gui {
class WrappedLabel {
  public:
    explicit WrappedLabel(wxWindow *window) : window_(window) {}

    bool setLabel(const wxString &text) {
        if (original_ == text && window_->GetLabel() == rendered_)
            return false;
        window_->SetLabel(text);
        original_ = rendered_ = text;
        const int width = width_;
        width_ = -1;
        fit(width);
        return true;
    }

    void fit(int available) {
        if (available <= 0)
            return;
        const auto current = window_->GetLabel();
        if (current == rendered_ && available == width_ && font_ == window_->GetFont())
            return;
        if (current != rendered_)
            original_ = current;
        width_ = available;
        font_ = window_->GetFont();
        window_->SetLabel(original_);
        wxClientDC dc(window_);
        dc.SetFont(font_);
        wxCoord text_width = 0;
        dc.GetMultiLineTextExtent(wxControl::GetLabelText(window_->GetLabel()), &text_width,
                                  nullptr);
        const int decoration = std::max(0, window_->GetBestSize().x - text_width);
        if (available > decoration && text_width > available - decoration) {
            Lines lines;
            lines.Wrap(window_, original_, available - decoration);
            window_->SetLabel(lines.text);
        }
        rendered_ = window_->GetLabel();
    }

  private:
    class Lines final : public wxTextWrapper {
      public:
        wxString text;

      private:
        void OnOutputLine(const wxString &line) override { text += line; }
        void OnNewLine() override { text += '\n'; }
    };
    wxWindow *window_;
    wxString original_, rendered_;
    wxFont font_;
    int width_ = -1;
};

class AdaptiveFieldRow {
  public:
    AdaptiveFieldRow(wxBoxSizer *row, wxWindow *field, wxWindow *button, int gap)
        : row_(row), field_(field), button_(button), gap_(gap) {}

    void fit(int available) {
        const int minimum = field_->GetTextExtent("000000").x + dipPixels(field_, 12);
        field_->SetMinSize({minimum, -1});
        const bool stacked = minimum + gap_ + button_->GetBestSize().x > available;
        row_->SetOrientation(stacked ? wxVERTICAL : wxHORIZONTAL);
        auto *field_item = row_->GetItem(field_);
        field_item->SetProportion(stacked ? 0 : 1);
        field_item->SetFlag(stacked ? wxEXPAND | wxBOTTOM : wxALIGN_CENTER_VERTICAL | wxRIGHT);
        field_item->SetBorder(gap_);
        auto *button_item = row_->GetItem(button_);
        button_item->SetFlag(stacked ? wxALIGN_RIGHT : wxALIGN_CENTER_VERTICAL);
    }

  private:
    wxBoxSizer *row_;
    wxWindow *field_, *button_;
    int gap_;
};

class AdaptiveFieldGrid {
  public:
    explicit AdaptiveFieldGrid(wxFlexGridSizer *grid) : grid_(grid) {}

    void fit(int available) {
        std::array<int, 4> widths{};
        const auto &items = grid_->GetChildren();
        std::size_t index = 0;
        for (auto *item : items) {
            auto *window = item->GetWindow();
            if (index % 2)
                window->SetMinSize({window->GetTextExtent("000000").x + dipPixels(window, 12), -1});
            widths[index % 4] = std::max(widths[index % 4], window->GetEffectiveMinSize().x);
            ++index;
        }
        const int width = widths[0] + widths[1] + widths[2] + widths[3] + 3 * grid_->GetHGap();
        const int columns = width > available ? 2 : 4;
        if (columns == grid_->GetCols())
            return;
        if (grid_->GetCols() == 4)
            grid_->RemoveGrowableCol(3);
        grid_->SetCols(columns);
        if (columns == 4)
            grid_->AddGrowableCol(3, 1);
    }

  private:
    wxFlexGridSizer *grid_;
};
} // namespace dewarper::gui
