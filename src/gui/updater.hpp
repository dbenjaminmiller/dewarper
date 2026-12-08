#pragma once

#include <ctime>
#include <optional>

namespace dewarper::gui::updates {
enum class Interval { Hourly, Daily, Weekly, Monthly };
enum class Availability { Ready, NotSetUp, NeedsNewerSystem };

inline constexpr char kPrereleasesKey[] = "UpdatesIncludePrereleases";

Availability availability();
inline bool configured() { return availability() == Availability::Ready; }
void start();
void stop();
bool canCheck();
void checkNow();
bool automaticChecks();
void setAutomaticChecks(bool enabled);
Interval checkInterval();
void setCheckInterval(Interval interval);
bool automaticDownloads();
void setAutomaticDownloads(bool enabled);
bool prereleases();
void setPrereleases(bool included);
std::optional<std::time_t> lastCheck();

constexpr long kIntervalSeconds[] = {3600, 86400, 604800, 2629800};
inline Interval nearestInterval(double seconds) {
    int nearest = 0;
    for (int index = 1; index < 4; ++index)
        if (seconds >= (kIntervalSeconds[index - 1] + kIntervalSeconds[index]) / 2.0)
            nearest = index;
    return static_cast<Interval>(nearest);
}
} // namespace dewarper::gui::updates
