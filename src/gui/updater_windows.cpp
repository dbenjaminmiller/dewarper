#include "updater.hpp"
#include "application.hpp"
#include "update_feeds.hpp"

#include <wx/wx.h>
#include <wx/config.h>
#include <wx/msw/wrapwin.h>
#include <winsparkle.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>

namespace dewarper::gui::updates {
namespace {
bool started = false;
std::atomic<bool> stopping{false};

int __cdecl canShutDown() {
    auto closed = std::make_shared<std::promise<bool>>();
    auto answer = closed->get_future();
    wxTheApp->CallAfter([closed] {
        app::application().closeForUpdate([closed](bool all) { closed->set_value(all); });
    });
    while (answer.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready)
        if (stopping && answer.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return 0;
    return answer.get() ? 1 : 0;
}

void __cdecl shutDown() {
    wxTheApp->CallAfter([] { app::application().requestQuit(); });
}

bool hasResource(const wchar_t *name, const wchar_t *type) {
    return FindResourceW(nullptr, name, type) != nullptr;
}
} // namespace

Availability availability() {
    static const bool ready = [] {
        if (feed(false).empty() || feed(true).empty() || !hasResource(L"EdDSAPub", L"EDDSA"))
            return false;
        win_sparkle_set_app_details(L"Dewarper", L"Dewarper", L"" DEWARPER_UPDATE_VERSION);
        return true;
    }();
    return ready ? Availability::Ready : Availability::NotSetUp;
}

void start() {
    if (started || !configured())
        return;
    win_sparkle_set_appcast_url(feed(prereleases()).c_str());
    win_sparkle_set_can_shutdown_callback(canShutDown);
    win_sparkle_set_shutdown_request_callback(shutDown);
    win_sparkle_init();
    started = true;
}

void stop() {
    stopping = true;
    if (started)
        win_sparkle_cleanup();
    started = false;
}

bool canCheck() { return started; }

void checkNow() {
    if (started)
        win_sparkle_check_update_with_ui();
}

bool automaticChecks() {
    return configured() && win_sparkle_get_automatic_check_for_updates() == 1;
}

void setAutomaticChecks(bool enabled) {
    if (configured())
        win_sparkle_set_automatic_check_for_updates(enabled ? 1 : 0);
}

Interval checkInterval() {
    return nearestInterval(configured() ? win_sparkle_get_update_check_interval()
                                        : kIntervalSeconds[1]);
}

void setCheckInterval(Interval interval) {
    if (configured())
        win_sparkle_set_update_check_interval(
            static_cast<int>(kIntervalSeconds[static_cast<int>(interval)]));
}

bool prereleases() { return wxConfigBase::Get()->ReadBool(kPrereleasesKey, false); }

void setPrereleases(bool included) {
    wxConfigBase::Get()->Write(kPrereleasesKey, included);
    wxConfigBase::Get()->Flush();
    if (configured())
        win_sparkle_set_appcast_url(feed(included).c_str());
}

std::optional<std::time_t> lastCheck() {
    if (!configured())
        return std::nullopt;
    const std::time_t checked = win_sparkle_get_last_check_time();
    return checked == -1 ? std::nullopt : std::optional<std::time_t>(checked);
}
} // namespace dewarper::gui::updates
