#include "updater.hpp"

#include <wx/config.h>
#import <Cocoa/Cocoa.h>
#if DEWARPER_SPARKLE
#import <Sparkle/Sparkle.h>

@interface DewarperUpdaterDelegate : NSObject <SPUUpdaterDelegate>
@end

@implementation DewarperUpdaterDelegate
- (NSSet<NSString *> *)allowedChannelsForUpdater:(SPUUpdater *)updater {
    return wxConfigBase::Get()->ReadBool(dewarper::gui::updates::kPrereleasesKey, false)
               ? [NSSet setWithObject:@"beta"]
               : [NSSet set];
}
@end
#endif

namespace dewarper::gui::updates {
#if DEWARPER_SPARKLE
namespace {
SPUStandardUpdaterController *controller = nil;
DewarperUpdaterDelegate *delegate = nil;

bool hasInfo(NSString *key) {
    id value = [NSBundle.mainBundle objectForInfoDictionaryKey:key];
    return [value isKindOfClass:NSString.class] && [value length] > 0;
}

bool sparkleLoaded() {
    static const bool loaded = [] {
        if (@available(macOS 12.0, *)) {
            NSString *path = [NSBundle.mainBundle.privateFrameworksPath
                stringByAppendingPathComponent:@"Sparkle.framework"];
            return [[NSBundle bundleWithPath:path] loadAndReturnError:nil] &&
                   NSClassFromString(@"SPUStandardUpdaterController") != nil;
        }
        return false;
    }();
    return loaded;
}

SPUUpdater *updater() { return controller.updater; }
} // namespace

Availability availability() {
    if (!hasInfo(@"SUFeedURL") || !hasInfo(@"SUPublicEDKey"))
        return Availability::NotSetUp;
    if (@available(macOS 12.0, *))
        return sparkleLoaded() ? Availability::Ready : Availability::NotSetUp;
    return Availability::NeedsNewerSystem;
}

void start() {
    if (controller || !configured())
        return;
    delegate = [[DewarperUpdaterDelegate alloc] init];
    controller =
        [[NSClassFromString(@"SPUStandardUpdaterController") alloc] initWithStartingUpdater:YES
                                                                            updaterDelegate:delegate
                                                                         userDriverDelegate:nil];
}

void stop() {
    [controller release];
    controller = nil;
    [delegate release];
    delegate = nil;
}

bool canCheck() { return updater().canCheckForUpdates; }

void checkNow() {
    if (canCheck())
        [controller checkForUpdates:nil];
}

bool automaticChecks() { return updater().automaticallyChecksForUpdates; }

void setAutomaticChecks(bool enabled) { updater().automaticallyChecksForUpdates = enabled; }

Interval checkInterval() {
    auto *current = updater();
    return nearestInterval(current ? current.updateCheckInterval : kIntervalSeconds[1]);
}

void setCheckInterval(Interval interval) {
    updater().updateCheckInterval = kIntervalSeconds[static_cast<int>(interval)];
}

bool automaticDownloads() { return updater().automaticallyDownloadsUpdates; }

void setAutomaticDownloads(bool enabled) { updater().automaticallyDownloadsUpdates = enabled; }

bool prereleases() { return wxConfigBase::Get()->ReadBool(kPrereleasesKey, false); }

void setPrereleases(bool included) {
    wxConfigBase::Get()->Write(kPrereleasesKey, included);
    wxConfigBase::Get()->Flush();
    [updater() resetUpdateCycleAfterShortDelay];
}

std::optional<std::time_t> lastCheck() {
    NSDate *date = updater().lastUpdateCheckDate;
    if (!date)
        return std::nullopt;
    return static_cast<std::time_t>(date.timeIntervalSince1970);
}
#else
Availability availability() { return Availability::NotSetUp; }
void start() {}
void stop() {}
bool canCheck() { return false; }
void checkNow() {}
bool automaticChecks() { return false; }
void setAutomaticChecks(bool) {}
Interval checkInterval() { return Interval::Daily; }
void setCheckInterval(Interval) {}
bool automaticDownloads() { return false; }
void setAutomaticDownloads(bool) {}
bool prereleases() { return false; }
void setPrereleases(bool) {}
std::optional<std::time_t> lastCheck() { return std::nullopt; }
#endif
} // namespace dewarper::gui::updates
