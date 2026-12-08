#pragma once

#include <wx/config.h>
#include <wx/timer.h>
#include <memory>

namespace dewarper::gui {
class SettingsFlush final : public wxTimer {
  public:
    void schedule() {
        pending_ = true;
        StartOnce(500);
    }
    void flush() {
        Stop();
        if (!pending_)
            return;
        if (auto *config = wxConfigBase::Get(false))
            config->Flush();
        pending_ = false;
    }
    void Notify() override { flush(); }

  private:
    bool pending_ = false;
};

inline std::unique_ptr<SettingsFlush> pending_settings_flush;
inline void scheduleSettingsFlush() {
    if (!pending_settings_flush)
        pending_settings_flush = std::make_unique<SettingsFlush>();
    pending_settings_flush->schedule();
}
inline void flushSettings() {
    if (pending_settings_flush)
        pending_settings_flush->flush();
}
inline void closeSettingsFlush() {
    flushSettings();
    pending_settings_flush.reset();
}
} // namespace dewarper::gui
