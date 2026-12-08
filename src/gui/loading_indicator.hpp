#pragma once

#include "wx_compat.hpp"

#if defined(wxUSE_ACTIVITYINDICATOR) && wxUSE_ACTIVITYINDICATOR
#include <wx/activityindicator.h>

namespace dewarper::gui {
using LoadingIndicator = wxActivityIndicator;
}
#else
#include <wx/gauge.h>
#include <wx/timer.h>

namespace dewarper::gui {
class LoadingIndicator final : public wxGauge {
  public:
    LoadingIndicator(wxWindow *parent, wxWindowID id) : timer_(this) {
        Create(parent, id, 100, wxDefaultPosition, dipSize(parent, 96, -1));
        Bind(wxEVT_TIMER, [this](wxTimerEvent &) { Pulse(); }, timer_.GetId());
    }

    bool AcceptsFocus() const override { return false; }

    void Start() {
        Pulse();
        timer_.Start(100);
    }
    void Stop() {
        timer_.Stop();
        SetValue(0);
    }
    bool IsRunning() const { return timer_.IsRunning(); }

  private:
    wxTimer timer_;
};
} // namespace dewarper::gui
#endif
