#pragma once

#include "macos_window.hpp"
#include "adaptive_layout.hpp"
#include <vector>
#include <wx/panel.h>
#include <wx/scrolwin.h>
#include <wx/sizer.h>
#ifdef __WXOSX__
#include <memory>
#endif

namespace dewarper::gui {
class ScrollingPage : public wxEvtHandler {
  public:
    explicit ScrollingPage(wxWindow *parent) {
#ifdef __WXOSX__
        page_ = new wxPanel(parent);
        content_ = new wxPanel(page_);
        scroll_view_ = std::make_unique<NativeScrollView>(page_, content_, [this](int width) {
            reflow(width);
            return content_->GetSizer() ? content_->GetSizer()->GetMinSize().y : 0;
        });
#else
        auto *scrolled =
            new wxScrolledWindow(parent, wxID_ANY, wxDefaultPosition, wxDefaultSize, wxVSCROLL);
        scrolled->SetScrollRate(0, 12);
        page_ = content_ = scrolled;
#endif
        content_->Bind(wxEVT_SIZE, &ScrollingPage::resized, this);
    }

    wxWindow *page() const { return page_; }
    wxWindow *content() const { return content_; }

    void wrap(wxWindow *label, int inset) {
        labels_.push_back({WrappedLabel(label), inset});
        labels_.back().first.fit(dipPixels(label, 210));
    }

    void adaptiveRow(wxBoxSizer *row, wxWindow *field, wxWindow *button, int gap, int inset) {
        rows_.push_back({AdaptiveFieldRow(row, field, button, gap), inset});
    }

    void adaptiveGrid(wxFlexGridSizer *grid, int inset) {
        grids_.push_back({AdaptiveFieldGrid(grid), inset});
    }

    void refit() {
        if (refitting_)
            return;
        refitting_ = true;
        reflow(content_->GetClientSize().x);
        content_->Layout();
#ifdef __WXOSX__
        scroll_view_->refit();
#else
        static_cast<wxScrolledWindow *>(content_)->FitInside();
#endif
        refitting_ = false;
    }

  private:
    void resized(wxSizeEvent &event) {
        event.Skip();
        if (event.GetSize().x != width_)
            refit();
    }

    void reflow(int width) {
        width_ = width;
        for (auto &[label, inset] : labels_)
            if (width > inset)
                label.fit(width - inset);
        for (auto &[row, inset] : rows_)
            if (width > inset)
                row.fit(width - inset);
        for (auto &[grid, inset] : grids_)
            if (width > inset)
                grid.fit(width - inset);
    }

    wxWindow *page_;
    wxWindow *content_;
    std::vector<std::pair<WrappedLabel, int>> labels_;
    std::vector<std::pair<AdaptiveFieldRow, int>> rows_;
    std::vector<std::pair<AdaptiveFieldGrid, int>> grids_;
    int width_ = -1;
    bool refitting_ = false;
#ifdef __WXOSX__
    std::unique_ptr<NativeScrollView> scroll_view_;
#endif
};
} // namespace dewarper::gui
