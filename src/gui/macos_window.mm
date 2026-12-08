#include <wx/wx.h>
#include "macos_window.hpp"
#include "macos_text.hpp"
#include "editor_commands.hpp"
#include "desktop_integration.hpp"
#include "notification_queue.hpp"
#include "source_access.hpp"
#import <AppKit/AppKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <UserNotifications/UserNotifications.h>
#import <objc/runtime.h>
#include <wx/evtloop.h>
#include <wx/nativewin.h>
#include <wx/weakref.h>
#include <wx/osx/core/private.h>
#include <wx/slider.h>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <optional>
#include <set>
#include <string>
#include <utility>

@interface DewarperTabsTarget : NSObject
- (instancetype)initWithSelected:(std::function<void(int)>)selected;
- (void)tabClicked:(NSSegmentedControl *)sender;
- (void)itemChosen:(NSMenuItem *)sender;
@end
@implementation DewarperTabsTarget {
    std::function<void(int)> selected_;
}
- (instancetype)initWithSelected:(std::function<void(int)>)selected {
    if ((self = [super init]))
        selected_ = std::move(selected);
    return self;
}
- (void)tabClicked:(NSSegmentedControl *)sender {
    if (selected_)
        selected_(static_cast<int>(sender.selectedSegment));
}
- (void)itemChosen:(NSMenuItem *)sender {
    if (selected_)
        selected_(static_cast<int>(sender.tag));
}
@end

wxBitmapBundle wxOSXMakeBundleFromImage(NSImage *image);

@interface DewarperMenuBarObserver : NSObject
@end
@implementation DewarperMenuBarObserver
- (void)observeValueForKeyPath:(NSString *)keyPath
                      ofObject:(id)object
                        change:(NSDictionary<NSKeyValueChangeKey, id> *)change
                       context:(void *)context {
    dispatch_async(dispatch_get_main_queue(), ^{
      dewarper::gui::useWindowMenuOf(wxMenuBar::MacGetInstalledMenuBar());
    });
}
@end

namespace dewarper::gui {
namespace {
std::vector<std::filesystem::path> protectedSourceRoots() {
    std::vector<std::filesystem::path> roots;
    for (const auto directory : {NSDesktopDirectory, NSDocumentDirectory, NSDownloadsDirectory})
        for (NSString *path in NSSearchPathForDirectoriesInDomains(directory, NSUserDomainMask,
                                                                   YES))
            roots.emplace_back(path.fileSystemRepresentation);
    const std::filesystem::path home(NSHomeDirectory().fileSystemRepresentation);
    const auto cloud = home / "Library/Mobile Documents";
    roots.push_back(cloud / "com~apple~CloudDocs/Desktop");
    roots.push_back(cloud / "com~apple~CloudDocs/Documents");
    roots.push_back(cloud);
    roots.push_back(home / "Library/CloudStorage");
    return roots;
}

void readFolderForAccess(const std::filesystem::path &folder) {
    DIR *directory = ::opendir(folder.c_str());
    if (!directory) {
        if (errno == ENOENT || errno == ENOTDIR)
            return;
        throw std::filesystem::filesystem_error(translate("Cannot access project folder"), folder,
                                                std::error_code(errno, std::generic_category()));
    }
    errno = 0;
    ::readdir(directory);
    const int error = errno;
    ::closedir(directory);
    if (error)
        throw std::filesystem::filesystem_error(translate("Cannot read project folder"), folder,
                                                std::error_code(error, std::generic_category()));
}

bool readSourceForAccess(const std::filesystem::path &source) {
    const int file = ::open(source.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (file < 0) {
        if (errno == ENOENT || errno == ENOTDIR)
            return false;
        throw std::filesystem::filesystem_error(translate("Cannot access source image"), source,
                                                std::error_code(errno, std::generic_category()));
    }
    char byte;
    ssize_t count;
    do {
        count = ::read(file, &byte, 1);
    } while (count < 0 && errno == EINTR);
    const int error = errno;
    ::close(file);
    if (count < 0)
        throw std::filesystem::filesystem_error(translate("Cannot read source image"), source,
                                                std::error_code(error, std::generic_category()));
    return true;
}
} // namespace

void preflightProjectOpenAccess(const std::filesystem::path &path,
                                const std::filesystem::path &cache_project,
                                const PipelineCallbacks &callbacks) {
    @autoreleasepool {
        const auto cancelled = [&] {
            if (callbacks.cancelled && callbacks.cancelled())
                throw OperationCancelled();
        };
        cancelled();
        if (callbacks.progress)
            callbacks.progress(Message("Checking access to project files…"));
        const auto roots = protectedSourceRoots();
        std::set<std::filesystem::path> checked;
        const auto check_folder = [&](const std::filesystem::path &file) {
            cancelled();
            if (file.empty())
                return;
            auto root = sourceAccessRoot(std::filesystem::absolute(file), roots);
            if (root.empty()) {
                std::error_code error;
                const auto resolved = std::filesystem::weakly_canonical(file, error);
                if (!error)
                    root = sourceAccessRoot(resolved, roots);
            }
            if (!root.empty() && checked.insert(root).second)
                readFolderForAccess(root);
            cancelled();
        };
        check_folder(path);
        check_folder(cache_project);
        const auto hints = sourceAccessHints(readProjectText(path, std::size_t{1} << 16));
        cancelled();
        for (auto source : hints) {
            if (source.is_relative())
                source = path.parent_path() / source;
            cancelled();
            try {
                std::error_code error;
                if (!std::filesystem::is_regular_file(source, error) &&
                    (!error || error == std::errc::no_such_file_or_directory ||
                     error == std::errc::not_a_directory))
                    continue;
                check_folder(source);
                readSourceForAccess(source);
            } catch (const std::filesystem::filesystem_error &) {
            }
            cancelled();
        }
        cancelled();
    }
}

void preflightProjectSourceAccess(const BatchProject &project,
                                  const std::filesystem::path &selected,
                                  const PipelineCallbacks &callbacks) {
    @autoreleasepool {
        const auto roots = protectedSourceRoots();
        if (callbacks.progress)
            callbacks.progress(Message("Checking access to source images…"));
        preflightSourceAccess(project, selected, roots, readSourceForAccess, callbacks);
    }
}

void disableNativeTabbing(wxTopLevelWindow *window) {
    NSWindow *native_window = static_cast<NSWindow *>(window->GetWXWindow());
    native_window.tabbingMode = NSWindowTabbingModeDisallowed;
}

void useSeamlessTitleBar(wxTopLevelWindow *window) {
    NSWindow *native_window = static_cast<NSWindow *>(window->GetWXWindow());
    native_window.titlebarAppearsTransparent = YES;
    native_window.titleVisibility = NSWindowTitleHidden;
    if (@available(macOS 11.0, *))
        native_window.titlebarSeparatorStyle = NSTitlebarSeparatorStyleNone;
}

bool usesSettingsLabel() {
    if (@available(macOS 13.0, *))
        return true;
    return false;
}

wxBitmap applicationIconBitmap(int points) {
    NSImage *source = [NSApp applicationIconImage];
    NSImage *icon = [NSImage imageWithSize:NSMakeSize(points, points)
                                   flipped:NO
                            drawingHandler:^BOOL(NSRect rect) {
                              [source drawInRect:rect];
                              return YES;
                            }];
    return wxBitmap(icon);
}

static NSImage *systemSymbol(const char *name, const wxString &description)
    API_AVAILABLE(macos(11.0)) {
    return [NSImage imageWithSystemSymbolName:[NSString stringWithUTF8String:name]
                     accessibilityDescription:nativeText(description)];
}

wxBitmap systemSymbolBitmap(const char *name, const wxString &description, int points) {
    if (@available(macOS 11.0, *)) {
        NSImage *symbol = systemSymbol(name, description);
        if (!symbol)
            return wxBitmap();
        NSImageSymbolConfiguration *size =
            [NSImageSymbolConfiguration configurationWithPointSize:points
                                                            weight:NSFontWeightRegular];
        NSImage *image = [symbol imageWithSymbolConfiguration:size];
        [image setTemplate:YES];
        return wxBitmap(image);
    }
    return wxBitmap();
}

wxBitmapBundle systemSymbolIcon(const char *name, const wxString &description) {
    if (@available(macOS 11.0, *)) {
        if (NSImage *symbol = systemSymbol(name, description))
            return wxOSXMakeBundleFromImage(symbol);
    }
    return wxBitmapBundle();
}

wxBitmapBundle systemSymbolIcon(const char *name, const wxString &description,
                                SymbolColour colour) {
    if (@available(macOS 12.0, *)) {
        NSImage *symbol = systemSymbol(name, description);
        if (!symbol)
            return wxBitmapBundle();
        NSColor *tint = colour == SymbolColour::Accent ? NSColor.controlAccentColor
                                                       : NSColor.secondaryLabelColor;
        NSImageSymbolConfiguration *configuration =
            colour == SymbolColour::Multicolour
                ? [NSImageSymbolConfiguration configurationPreferringMulticolor]
                : [NSImageSymbolConfiguration configurationWithHierarchicalColor:tint];
        NSImage *image = [symbol imageWithSymbolConfiguration:configuration];
        [image setTemplate:NO];
        return wxOSXMakeBundleFromImage(image);
    }
    return systemSymbolIcon(name, description);
}

void useInsetListStyle(wxWindow *list) {
    NSView *view = static_cast<NSView *>(list->GetHandle());
    NSScrollView *scroll_view = [view isKindOfClass:[NSScrollView class]]
                                    ? static_cast<NSScrollView *>(view)
                                    : view.enclosingScrollView;
    NSTableView *table = [scroll_view.documentView isKindOfClass:[NSTableView class]]
                             ? static_cast<NSTableView *>(scroll_view.documentView)
                             : nil;
    if (!table)
        return;
    scroll_view.borderType = NSNoBorder;
    if (@available(macOS 11.0, *))
        table.style = NSTableViewStyleInset;
    table.usesAlternatingRowBackgroundColors = YES;
    table.gridStyleMask = NSTableViewGridNone;
}

void showImageOnly(wxWindow *button) {
    NSView *view = static_cast<NSView *>(button->GetHandle());
    if ([view isKindOfClass:[NSButton class]])
        static_cast<NSButton *>(view).imagePosition = NSImageOnly;
}

void setAccessibilityLabel(wxWindow *window, const wxString &label) {
    [static_cast<NSView *>(window->GetHandle()) setAccessibilityLabel:nativeText(label)];
}

void setAccessibilityValueDescription(wxWindow *window, const wxString &description) {
    [static_cast<NSView *>(window->GetHandle())
        setAccessibilityValueDescription:nativeText(description)];
}

wxBitmap fileIconBitmap(const wxString &path, int points) {
    NSImage *icon = [[NSWorkspace sharedWorkspace] iconForFile:nativeText(path)];
    if (!icon)
        return wxBitmap();
    NSImage *sized = [[icon copy] autorelease];
    sized.size = NSMakeSize(points, points);
    return wxBitmap(sized);
}

void useWelcomeWindowStyle(wxTopLevelWindow *window) {
    NSWindow *native = static_cast<NSWindow *>(window->GetWXWindow());
    native.titleVisibility = NSWindowTitleHidden;
    native.titlebarAppearsTransparent = YES;
    native.styleMask |= NSWindowStyleMaskFullSizeContentView;
    [native standardWindowButton:NSWindowMiniaturizeButton].hidden = YES;
    [native standardWindowButton:NSWindowZoomButton].hidden = YES;
}

static void useMaterial(wxWindow *panel, NSVisualEffectMaterial kind,
                        NSVisualEffectBlendingMode blending) {
    NSView *view = static_cast<NSView *>(panel->GetHandle());
    NSVisualEffectView *material = [[NSVisualEffectView alloc] initWithFrame:view.bounds];
    material.material = kind;
    material.blendingMode = blending;
    material.state = NSVisualEffectStateFollowsWindowActiveState;
    material.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [view addSubview:material positioned:NSWindowBelow relativeTo:nil];
    [material release];
}

API_AVAILABLE(macos(26.0)) static void useSystemSidebar(wxWindow *panel) {
    NSView *view = static_cast<NSView *>(panel->GetHandle());
    NSViewController *empty = [[NSViewController new] autorelease];
    empty.view = [[NSView new] autorelease];
    NSSplitViewItem *sidebar = [NSSplitViewItem sidebarWithViewController:empty];
    sidebar.canCollapse = NO;
    sidebar.minimumThickness = 0;
    sidebar.maximumThickness = NSSplitViewItemUnspecifiedDimension;
    NSSplitViewController *split = [[NSSplitViewController new] autorelease];
    [split addSplitViewItem:sidebar];
    split.splitView.accessibilityElement = NO;
    split.view.frame = view.bounds;
    split.view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [view addSubview:split.view positioned:NSWindowBelow relativeTo:nil];
    static char owned;
    objc_setAssociatedObject(view, &owned, split, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

void useSidebarMaterial(wxWindow *panel) {
    if (@available(macOS 26.0, *))
        useSystemSidebar(panel);
    else
        useMaterial(panel, NSVisualEffectMaterialSidebar, NSVisualEffectBlendingModeBehindWindow);
}

void useBarMaterial(wxWindow *panel) {
    useMaterial(panel, NSVisualEffectMaterialTitlebar, NSVisualEffectBlendingModeWithinWindow);
}

void backFloatingButton(wxWindow *button) {
    NSView *view = static_cast<NSView *>(button->GetHandle());
    NSBox *plate = [[NSBox alloc] initWithFrame:[view alignmentRectForFrame:view.frame]];
    plate.boxType = NSBoxCustom;
    plate.titlePosition = NSNoTitle;
    plate.borderColor = NSColor.separatorColor;
    plate.cornerRadius = 6;
    plate.fillColor = NSColor.windowBackgroundColor;
    plate.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [view.superview addSubview:plate positioned:NSWindowBelow relativeTo:view];
    [plate release];
}

static wxColour resolvedColour(NSColor *colour) {
    NSColor *rgb = [colour colorUsingColorSpace:NSColorSpace.sRGBColorSpace];
    if (!rgb)
        return wxColour();
    const auto channel = [](CGFloat value) {
        return static_cast<unsigned char>(std::lround(std::clamp<CGFloat>(value, 0, 1) * 255));
    };
    return wxColour(channel(rgb.redComponent), channel(rgb.greenComponent),
                    channel(rgb.blueComponent), channel(rgb.alphaComponent));
}

std::pair<wxColour, wxColour> sidebarSelectionColours(bool emphasized) {
    NSColor *unfocused = [NSColor.unemphasizedSelectedContentBackgroundColor
        colorWithSystemEffect:NSColorSystemEffectPressed];
    return {resolvedColour(emphasized ? NSColor.selectedContentBackgroundColor : unfocused),
            resolvedColour(emphasized ? NSColor.alternateSelectedControlTextColor
                                      : NSColor.labelColor)};
}

wxColour secondaryLabelColour() { return wxColour(NSColor.secondaryLabelColor); }

wxColour documentBackgroundColour() { return wxColour(NSColor.underPageBackgroundColor); }

static void keepOwnItems(wxMenu *menu) {
    NSMenu *native = static_cast<NSMenu *>(menu->GetHMenu());
    NSMutableSet<NSMenuItem *> *own = [NSMutableSet set];
    for (auto *item : menu->GetMenuItems())
        if (item->GetPeer())
            [own addObject:static_cast<NSMenuItem *>(item->GetPeer()->GetHMenuItem())];
    for (NSMenuItem *item in [[native.itemArray copy] autorelease])
        if (![own containsObject:item])
            [native removeItem:item];
}

void useWindowMenuOf(wxMenuBar *bar) {
    wxMenu *window = nullptr;
    if (!bar || !bar->FindItem(command::kBringToFront, &window) || !window)
        return;
    static wxWeakRef<wxMenu> given;
    NSMenu *menu = static_cast<NSMenu *>(window->GetHMenu());
    if (NSApp.windowsMenu == menu)
        return;
    for (NSWindow *open in NSApp.windows)
        [NSApp removeWindowsItem:open];
    if (given && given->GetHMenu() == NSApp.windowsMenu)
        keepOwnItems(given);
    keepOwnItems(window);
    NSApp.windowsMenu = menu;
    given = window;
    for (NSWindow *open in NSApp.windows)
        if (!open.excludedFromWindowsMenu && open.canBecomeMainWindow &&
            (open.visible || open.miniaturized) && open.title.length)
            [NSApp addWindowsItem:open title:open.title filename:NO];
}

void followMenuBarWindowMenu() {
    static DewarperMenuBarObserver *const observer = [] {
        auto *made = [[DewarperMenuBarObserver alloc] init];
        [NSApp addObserver:made
                forKeyPath:@"mainMenu"
                   options:NSKeyValueObservingOptionInitial
                   context:nullptr];
        return made;
    }();
    (void)observer;
}

void useSystemFullScreenCommand(wxMenu *menu, wxMenuItem *item) {
    const int position = menu->GetMenuItems().IndexOf(item);
    NSMenu *native = static_cast<NSMenu *>(menu->GetHMenu());
    if (position == wxNOT_FOUND || position >= native.numberOfItems)
        return;
    NSMenuItem *command = [native itemAtIndex:position];
    command.target = nil;
    command.action = @selector(toggleFullScreen:);
}

void useBorderlessToolbarItems(wxTopLevelWindow *window) {
    NSToolbar *toolbar = static_cast<NSWindow *>(window->GetWXWindow()).toolbar;
    for (NSToolbarItem *item in toolbar.items)
        item.bordered = NO;
}

static wxSize frameSize(NSView *view) {
    return wxSize(static_cast<int>(std::ceil(NSWidth(view.frame))),
                  static_cast<int>(std::ceil(NSHeight(view.frame))));
}

static char kTabsTargetKey;

wxWindow *createInspectorTabs(wxWindow *parent, const std::vector<wxString> &labels,
                              std::function<void(int)> selected) {
    NSMutableArray<NSString *> *titles = [NSMutableArray array];
    for (const auto &label : labels)
        [titles addObject:nativeText(label)];
    NSSegmentedControl *control =
        [NSSegmentedControl segmentedControlWithLabels:titles
                                          trackingMode:NSSegmentSwitchTrackingSelectOne
                                                target:nil
                                                action:nil];
    control.selectedSegment = 0;
    [control sizeToFit];
    auto *window = new wxNativeWindow(parent, wxID_ANY, control);
    DewarperTabsTarget *target = [[DewarperTabsTarget alloc] initWithSelected:std::move(selected)];
    control.target = target;
    control.action = @selector(tabClicked:);
    objc_setAssociatedObject(control, &kTabsTargetKey, target, OBJC_ASSOCIATION_RETAIN);
    [target release];
    window->SetMinSize(frameSize(control));
    return window;
}

void selectTab(wxWindow *tabs, int index) {
    static_cast<NSSegmentedControl *>(tabs->GetHandle()).selectedSegment = index;
}

static char kControlTargetKey;

static void targetControl(NSControl *control, NSMenu *menu, std::function<void(int)> chosen) {
    DewarperTabsTarget *target = [[DewarperTabsTarget alloc] initWithSelected:std::move(chosen)];
    if (menu) {
        for (NSMenuItem *item in menu.itemArray)
            if (!item.isSeparatorItem) {
                item.target = target;
                item.action = @selector(itemChosen:);
            }
    } else {
        control.target = target;
        control.action = @selector(tabClicked:);
    }
    objc_setAssociatedObject(control, &kControlTargetKey, target, OBJC_ASSOCIATION_RETAIN);
    [target release];
}

void configureZoomSlider(wxSlider *slider) {
    NSView *view = static_cast<NSView *>(slider->GetHandle());
    if (![view isKindOfClass:[NSSlider class]])
        return;
    auto *native = static_cast<NSSlider *>(view);
    native.controlSize = NSControlSizeSmall;
    native.numberOfTickMarks = 1;
    native.tickMarkPosition = NSTickMarkPositionBelow;
    native.allowsTickMarkValuesOnly = NO;
    native.continuous = YES;
}

wxWindow *createZoomSegments(wxWindow *parent, std::function<void(bool)> zoom) {
    NSImage *out = nil, *in = nil;
    if (@available(macOS 11.0, *)) {
        out = systemSymbol("minus.magnifyingglass", _("Zoom Out"));
        in = systemSymbol("plus.magnifyingglass", _("Zoom In"));
    }
    NSSegmentedControl *control =
        out && in ? [NSSegmentedControl segmentedControlWithImages:@[ out, in ]
                                                      trackingMode:NSSegmentSwitchTrackingMomentary
                                                            target:nil
                                                            action:nil]
                  : [NSSegmentedControl segmentedControlWithLabels:@[ @"−", @"+" ]
                                                      trackingMode:NSSegmentSwitchTrackingMomentary
                                                            target:nil
                                                            action:nil];
    [control setToolTip:nativeText(_("Zoom Out")) forSegment:0];
    [control setToolTip:nativeText(_("Zoom In")) forSegment:1];
    control.accessibilityLabel = nativeText(_("Zoom"));
    [control sizeToFit];
    auto *window = new wxNativeWindow(parent, wxID_ANY, control);
    targetControl(control, nil, [zoom = std::move(zoom)](int segment) {
        if (zoom)
            zoom(segment == 1);
    });
    window->SetMinSize(frameSize(control));
    return window;
}

void enableZoomSegments(wxWindow *segments, bool zoom_out, bool zoom_in) {
    auto *control = static_cast<NSSegmentedControl *>(segments->GetHandle());
    [control setEnabled:zoom_out forSegment:0];
    [control setEnabled:zoom_in forSegment:1];
}

wxWindow *createPullDownButton(wxWindow *parent, const std::vector<wxString> &items,
                               const wxString &widest_title, std::function<void(int)> chosen) {
    NSPopUpButton *button = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:YES];
    [button addItemWithTitle:nativeText(widest_title)];
    [button sizeToFit];
    NSMenu *menu = button.menu;
    NSInteger index = 0;
    for (const auto &item : items) {
        NSMenuItem *entry = item.empty() ? [NSMenuItem separatorItem]
                                         : [[[NSMenuItem alloc] initWithTitle:nativeText(item)
                                                                       action:nil
                                                                keyEquivalent:@""] autorelease];
        entry.tag = index++;
        [menu addItem:entry];
    }
    auto *window = new wxNativeWindow(parent, wxID_ANY, button);
    targetControl(button, menu, std::move(chosen));
    window->SetMinSize(frameSize(button));
    [button release];
    return window;
}

void setPullDownTitle(wxWindow *button, const wxString &title) {
    auto *native = static_cast<NSPopUpButton *>(button->GetHandle());
    [native itemAtIndex:0].title = nativeText(title);
    [native synchronizeTitleAndSelectedItem];
}

SmartZoomMonitor::SmartZoomMonitor(wxWindow *view, std::function<void(wxPoint)> zoom)
    : monitor_(nullptr) {
    NSView *native = static_cast<NSView *>(view->GetHandle());
    const std::function<void(wxPoint)> handler = std::move(zoom);
    id monitor = [NSEvent
        addLocalMonitorForEventsMatchingMask:NSEventMaskSmartMagnify
                                     handler:^NSEvent *(NSEvent *event) {
                                       if (event.window != native.window ||
                                           native.isHiddenOrHasHiddenAncestor)
                                           return event;
                                       const NSPoint point =
                                           [native convertPoint:event.locationInWindow
                                                       fromView:nil];
                                       if (!NSPointInRect(point, native.visibleRect))
                                           return event;
                                       handler(wxPoint(static_cast<int>(std::floor(point.x)),
                                                       static_cast<int>(std::floor(point.y))));
                                       return nil;
                                     }];
    monitor_ = [monitor retain];
}

SmartZoomMonitor::~SmartZoomMonitor() {
    [NSEvent removeMonitor:static_cast<id>(monitor_)];
    [static_cast<id>(monitor_) release];
}

bool setFrameResizeCursor(int position, int directions) {
    NSCursor *cursor = nil;
    if (@available(macOS 15.0, *))
        cursor = [NSCursor
            frameResizeCursorFromPosition:static_cast<NSCursorFrameResizePosition>(position)
                             inDirections:static_cast<NSCursorFrameResizeDirections>(
                                              directions ? directions : 3)];
    if (!cursor && (position == 2 || position == 8))
        cursor = NSCursor.resizeLeftRightCursor;
    else if (!cursor && (position == 1 || position == 4))
        cursor = NSCursor.resizeUpDownCursor;
    [cursor set];
    return cursor != nil;
}

void useProjectIcon(wxTopLevelWindow *window) {
    UTType *type = [UTType typeWithIdentifier:@"org.dbmiller.dewarper.project-binary"];
    NSButton *icon = [static_cast<NSWindow *>(window->GetWXWindow())
        standardWindowButton:NSWindowDocumentIconButton];
    if (type && icon)
        icon.image = [NSWorkspace.sharedWorkspace iconForContentType:type];
}

void revealInFinder(const wxArrayString &paths) {
    NSMutableArray<NSURL *> *urls = [NSMutableArray array];
    for (const auto &path : paths)
        [urls addObject:[NSURL fileURLWithPath:nativeText(path)]];
    [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:urls];
}

static NSURL *fileURL(const std::filesystem::path &file) {
    return [NSURL fileURLWithFileSystemRepresentation:file.c_str()
                                          isDirectory:NO
                                        relativeToURL:nil];
}

wxString systemFileName(const std::filesystem::path &file) {
    if (!file.is_absolute())
        return {};
    @autoreleasepool {
        NSString *name = nil;
        if (![fileURL(file) getResourceValue:&name forKey:NSURLLocalizedNameKey error:nil] ||
            !name.length)
            return {};
        return wxText(name);
    }
}

std::optional<bool> fileExtensionHidden(const std::filesystem::path &file) {
    @autoreleasepool {
        NSNumber *hidden = nil;
        if (![fileURL(file) getResourceValue:&hidden forKey:NSURLHasHiddenExtensionKey error:nil] ||
            !hidden)
            return std::nullopt;
        return static_cast<bool>(hidden.boolValue);
    }
}

bool setFileExtensionHidden(const std::filesystem::path &file, bool hidden) {
    @autoreleasepool {
        return [fileURL(file) setResourceValue:@(hidden)
                                        forKey:NSURLHasHiddenExtensionKey
                                         error:nil];
    }
}

static NSModalResponse runSheet(id sheet, wxTopLevelWindow *owner) {
    if (owner && owner->IsIconized()) {
        owner->Iconize(false);
        owner->Raise();
    }
    if (!owner || !owner->IsShown())
        return [sheet runModal];
    __block NSModalResponse response = NSModalResponseCancel;
    wxEventLoop loop;
    wxEventLoop *running = &loop;
    __block bool ended = false;
    [sheet beginSheetModalForWindow:static_cast<NSWindow *>(owner->GetWXWindow())
                  completionHandler:^(NSModalResponse result) {
                    response = result;
                    ended = true;
                    running->ScheduleExit();
                  }];
    if (!ended)
        loop.Run();
    return response;
}

bool confirmDestructive(wxWindow *owner, const wxString &message, const wxString &detail,
                        const wxString &action) {
    NSAlert *alert = [[[NSAlert alloc] init] autorelease];
    alert.messageText = nativeText(message);
    alert.informativeText = nativeText(detail);
    NSButton *confirm = [alert addButtonWithTitle:nativeText(action)];
    if (@available(macOS 11.0, *))
        confirm.hasDestructiveAction = YES;
    [alert addButtonWithTitle:nativeText(_("Cancel"))];
    return runSheet(alert, dynamic_cast<wxTopLevelWindow *>(wxGetTopLevelParent(owner))) ==
           NSAlertFirstButtonReturn;
}

static wxString panelPath(NSURL *url) {
    NSString *path = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:url.fileSystemRepresentation
                                    length:std::strlen(url.fileSystemRepresentation)];
    return wxText(path.precomposedStringWithCanonicalMapping);
}

std::optional<SaveChoice> chooseSaveFile(wxTopLevelWindow *owner, bool &presenting,
                                         const wxString &message, const wxString &folder,
                                         const wxString &name, const wxString &extension,
                                         std::optional<bool> hide_extension) {
    if (presenting)
        return std::nullopt;
    presenting = true;
    struct Reset {
        bool &flag;
        ~Reset() { flag = false; }
    } reset{presenting};
    NSSavePanel *panel = [NSSavePanel savePanel];
    panel.message = nativeText(message);
    panel.canCreateDirectories = YES;
    panel.treatsFilePackagesAsDirectories = NO;
    panel.showsHiddenFiles = NO;
    panel.canSelectHiddenExtension = YES;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    panel.allowedFileTypes = @[ nativeText(extension) ];
#pragma clang diagnostic pop
    panel.allowsOtherFileTypes = NO;
    if (!folder.empty())
        panel.directoryURL = [NSURL fileURLWithPath:nativeText(folder) isDirectory:YES];
    panel.nameFieldStringValue = nativeText(name);
    if (hide_extension)
        panel.extensionHidden = *hide_extension;
    if (runSheet(panel, owner) != NSModalResponseOK || !panel.URL.fileURL)
        return std::nullopt;
    return SaveChoice{panelPath(panel.URL), static_cast<bool>(panel.extensionHidden)};
}

std::optional<wxArrayString> chooseOpenFiles(wxTopLevelWindow *owner, bool &presenting,
                                             const wxString &message, const wxString &patterns) {
    if (presenting)
        return std::nullopt;
    presenting = true;
    struct Reset {
        bool &flag;
        ~Reset() { flag = false; }
    } reset{presenting};
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.message = nativeText(message);
    panel.treatsFilePackagesAsDirectories = NO;
    panel.canChooseDirectories = NO;
    panel.canChooseFiles = YES;
    panel.resolvesAliases = YES;
    panel.allowsMultipleSelection = YES;
    panel.showsHiddenFiles = NO;
    NSMutableArray<NSString *> *extensions = nil;
    if (!patterns.empty()) {
        extensions = [NSMutableArray array];
        for (const auto &pattern : wxSplit(patterns, ';'))
            [extensions addObject:nativeText(pattern.AfterFirst('.'))];
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    panel.allowedFileTypes = extensions;
#pragma clang diagnostic pop
    panel.allowsOtherFileTypes = NO;
    if (runSheet(panel, owner) != NSModalResponseOK)
        return std::nullopt;
    wxArrayString paths;
    for (NSURL *url in panel.URLs)
        if (url.fileURL)
            paths.Add(panelPath(url));
    return paths;
}

UserActivity::UserActivity(const wxString &reason)
    : activity_([[[NSProcessInfo processInfo]
          beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep |
                                   NSActivityLatencyCritical
                            reason:nativeText(reason)] retain]) {}

UserActivity::~UserActivity() {
    id<NSObject> activity = static_cast<id<NSObject>>(activity_);
    [[NSProcessInfo processInfo] endActivity:activity];
    [activity release];
}

namespace {
NotificationActions &notificationActions() {
    static NotificationActions actions;
    return actions;
}
} // namespace
} // namespace dewarper::gui

@interface DewarperDockProgress : NSView
- (void)showFraction:(double)fraction;
@end
@implementation DewarperDockProgress {
    double fraction_;
}
- (void)showFraction:(double)fraction {
    fraction_ = fraction;
    self.needsDisplay = YES;
}
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    const NSRect bounds = self.bounds;
    [NSApp.applicationIconImage drawInRect:bounds];
    const CGFloat width = NSWidth(bounds), height = NSHeight(bounds);
    const NSRect track = NSMakeRect(width * .18, height * .15, width * .64, height * .1);
    CGFloat radius = NSHeight(track) / 2;
    [[NSColor colorWithWhite:0 alpha:.6] setFill];
    [[NSBezierPath bezierPathWithRoundedRect:track xRadius:radius yRadius:radius] fill];
    if (fraction_ <= 0)
        return;
    NSRect bar = NSInsetRect(track, NSHeight(track) / 5, NSHeight(track) / 5);
    bar.size.width = std::max(NSHeight(bar), NSWidth(bar) * fraction_);
    radius = NSHeight(bar) / 2;
    [NSColor.whiteColor setFill];
    [[NSBezierPath bezierPathWithRoundedRect:bar xRadius:radius yRadius:radius] fill];
}
@end

@interface DewarperNotificationDelegate : NSObject <UNUserNotificationCenterDelegate>
@end
@implementation DewarperNotificationDelegate
- (void)userNotificationCenter:(UNUserNotificationCenter *)center
    didReceiveNotificationResponse:(UNNotificationResponse *)response
             withCompletionHandler:(void (^)(void))completionHandler {
    (void)center;
    if ([response.actionIdentifier isEqualToString:UNNotificationDefaultActionIdentifier]) {
        const std::string identifier = response.notification.request.identifier.UTF8String;
        dispatch_async(dispatch_get_main_queue(), ^{
          if (const auto action = dewarper::gui::notificationActions().take(identifier))
              action();
        });
    }
    completionHandler();
}
@end

namespace dewarper::gui {
void showHelp() { [NSApp showHelp:nil]; }

void showApplicationProgress(std::optional<double> fraction) {
    NSDockTile *tile = NSApp.dockTile;
    if (!fraction) {
        if (tile.contentView) {
            tile.contentView = nil;
            [tile display];
        }
        return;
    }
    auto *progress = [tile.contentView isKindOfClass:[DewarperDockProgress class]]
                         ? static_cast<DewarperDockProgress *>(tile.contentView)
                         : nil;
    if (!progress) {
        progress = [[[DewarperDockProgress alloc]
            initWithFrame:NSMakeRect(0, 0, tile.size.width, tile.size.height)] autorelease];
        tile.contentView = progress;
    }
    [progress showFraction:std::clamp(*fraction, 0., 1.)];
    [tile display];
}

static bool canNotify() { return NSBundle.mainBundle.bundleIdentifier != nil; }

void prepareNotifications() {
    static bool prepared = false;
    if (prepared || !canNotify())
        return;
    prepared = true;
    static DewarperNotificationDelegate *delegate = [[DewarperNotificationDelegate alloc] init];
    UNUserNotificationCenter *center = UNUserNotificationCenter.currentNotificationCenter;
    center.delegate = delegate;
    [center requestAuthorizationWithOptions:UNAuthorizationOptionAlert
                          completionHandler:^(BOOL granted, NSError *error) {
                            (void)granted;
                            (void)error;
                          }];
}

void postNotification(const wxString &title, const wxString &subtitle, const wxString &body,
                      std::function<void()> activated) {
    if (!canNotify())
        return;
    prepareNotifications();
    UNMutableNotificationContent *content =
        [[[UNMutableNotificationContent alloc] init] autorelease];
    content.title = nativeText(title);
    content.subtitle = nativeText(subtitle);
    content.body = nativeText(body);
    NSString *identifier = NSUUID.UUID.UUIDString;
    if (activated)
        notificationActions().add(identifier.UTF8String, std::move(activated));
    [UNUserNotificationCenter.currentNotificationCenter
        addNotificationRequest:[UNNotificationRequest requestWithIdentifier:identifier
                                                                    content:content
                                                                    trigger:nil]
         withCompletionHandler:nil];
}
} // namespace dewarper::gui

@interface DewarperScrollView : NSScrollView
@end
@implementation DewarperScrollView
@end

namespace dewarper::gui {
static NSScrollView *scrollViewUnderDisabledControl(NSEvent *event) {
    NSView *content = event.window.contentView;
    NSView *hit = [content hitTest:[content.superview convertPoint:event.locationInWindow
                                                          fromView:nil]];
    bool disabled = false;
    for (NSView *view = hit; view; view = view.superview) {
        if ([view isKindOfClass:[DewarperScrollView class]])
            return disabled ? static_cast<NSScrollView *>(view) : nil;
        if ([view isKindOfClass:[NSControl class]] && !static_cast<NSControl *>(view).enabled)
            disabled = true;
    }
    return nil;
}

static void passWheelOverDisabledControls() {
    static id monitor = nil;
    if (monitor)
        return;
    NSEvent * (^handler)(NSEvent *) = ^NSEvent *(NSEvent *event) {
      NSScrollView *scroll_view = scrollViewUnderDisabledControl(event);
      if (!scroll_view)
          return event;
      [scroll_view scrollWheel:event];
      return nil;
    };
    monitor = [[NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskScrollWheel
                                                     handler:handler] retain];
}

NativeScrollView::NativeScrollView(wxWindow *container, wxWindow *content,
                                   std::function<int(int)> height)
    : container_(container), content_(content), height_(std::move(height)) {
    passWheelOverDisabledControls();
    if (!container->GetSizer())
        container->SetSizer(new wxBoxSizer(wxVERTICAL));
    NSView *host = static_cast<NSView *>(container->GetHandle());
    NSScrollView *scroll_view = [[DewarperScrollView alloc] initWithFrame:host.bounds];
    scroll_view.hasVerticalScroller = YES;
    scroll_view.hasHorizontalScroller = NO;
    scroll_view.autohidesScrollers = YES;
    scroll_view.horizontalScrollElasticity = NSScrollElasticityNone;
    scroll_view.borderType = NSNoBorder;
    scroll_view.drawsBackground = NO;
    [host addSubview:scroll_view];
    scroll_view.documentView = static_cast<NSView *>(content->GetHandle());
    scroll_view_ = scroll_view;
    container->Bind(wxEVT_SIZE, &NativeScrollView::containerResized, this);
    content->Bind(wxEVT_CHILD_FOCUS, &NativeScrollView::childFocused, this);
    refit();
}

NativeScrollView::~NativeScrollView() { [static_cast<NSScrollView *>(scroll_view_) release]; }

void NativeScrollView::containerResized(wxSizeEvent &event) {
    refit();
    event.Skip();
}

void NativeScrollView::childFocused(wxChildFocusEvent &event) {
    if (auto *child = event.GetWindow(); child && child != content_) {
        wxRect bounds = child->GetScreenRect();
        bounds.SetPosition(content_->ScreenToClient(bounds.GetPosition()));
        scrollToVisible(bounds);
    }
    event.Skip();
}

void NativeScrollView::refit() {
    auto *scroll_view = static_cast<NSScrollView *>(scroll_view_);
    scroll_view.frame = static_cast<NSView *>(container_->GetHandle()).bounds;
    const NSSize visible = scroll_view.contentSize;
    const int width = std::max(1, static_cast<int>(std::floor(visible.width)));
    const int height = std::max(height_(width), static_cast<int>(std::ceil(visible.height)));
    content_->SetSize(0, 0, width, height);
}

void NativeScrollView::scrollToVisible(const wxRect &rect) {
    [static_cast<NSView *>(content_->GetHandle())
        scrollRectToVisible:NSMakeRect(rect.x, rect.y, rect.width, rect.height)];
}

NativeDocumentScroller::NativeDocumentScroller(wxWindow *container, wxWindow *content,
                                               const wxColour &background)
    : container_(container), content_(content) {
    if (!container->GetSizer())
        container->SetSizer(new wxBoxSizer(wxVERTICAL));
    NSView *host = static_cast<NSView *>(container->GetHandle());
    NSScrollView *scroll_view = [[DewarperScrollView alloc] initWithFrame:host.bounds];
    scroll_view.hasVerticalScroller = YES;
    scroll_view.hasHorizontalScroller = YES;
    scroll_view.autohidesScrollers = YES;
    scroll_view.usesPredominantAxisScrolling = NO;
    scroll_view.borderType = NSNoBorder;
    scroll_view.drawsBackground = YES;
    scroll_view.backgroundColor = background.OSXGetNSColor();
    [host addSubview:scroll_view];
    scroll_view.documentView = static_cast<NSView *>(content->GetHandle());
    scroll_view_ = scroll_view;
    container->Bind(wxEVT_SIZE, &NativeDocumentScroller::containerResized, this);
    fit();
}

NativeDocumentScroller::~NativeDocumentScroller() {
    if (scroll_observer_) {
        [NSNotificationCenter.defaultCenter removeObserver:static_cast<id>(scroll_observer_)];
        [static_cast<id>(scroll_observer_) release];
    }
    [static_cast<NSScrollView *>(scroll_view_) release];
}

void NativeDocumentScroller::onScrolled(std::function<void()> callback) {
    scrolled_ = std::move(callback);
    if (scroll_observer_)
        return;
    NSClipView *clip = static_cast<NSScrollView *>(scroll_view_).contentView;
    clip.postsBoundsChangedNotifications = YES;
    scroll_observer_ =
        [[NSNotificationCenter.defaultCenter addObserverForName:NSViewBoundsDidChangeNotification
                                                         object:clip
                                                          queue:nil
                                                     usingBlock:^(NSNotification *) {
                                                       if (scrolled_)
                                                           scrolled_();
                                                     }] retain];
}

void NativeDocumentScroller::containerResized(wxSizeEvent &event) {
    fit();
    if (resized_)
        resized_();
    event.Skip();
}

wxSize NativeDocumentScroller::visibleSize() const {
    const NSSize size = static_cast<NSScrollView *>(scroll_view_).contentView.bounds.size;
    return {static_cast<int>(std::floor(size.width)), static_cast<int>(std::floor(size.height))};
}

wxPoint NativeDocumentScroller::visibleOrigin() const {
    const NSPoint origin = static_cast<NSScrollView *>(scroll_view_).contentView.bounds.origin;
    return {static_cast<int>(std::lround(origin.x)), static_cast<int>(std::lround(origin.y))};
}

wxSize NativeDocumentScroller::availableSize() const {
    const NSSize size = static_cast<NSView *>(container_->GetHandle()).bounds.size;
    return {static_cast<int>(std::floor(size.width)), static_cast<int>(std::floor(size.height))};
}

void NativeDocumentScroller::setDocumentSize(wxSize size) {
    document_ = size;
    fit();
}

void NativeDocumentScroller::fit() {
    auto *scroll_view = static_cast<NSScrollView *>(scroll_view_);
    scroll_view.frame = static_cast<NSView *>(container_->GetHandle()).bounds;
    const wxSize available = availableSize();
    wxSize visible = available;
    if (scroll_view.scrollerStyle == NSScrollerStyleLegacy) {
        const int bar = static_cast<int>(
            std::ceil([NSScroller scrollerWidthForControlSize:NSControlSizeRegular
                                                scrollerStyle:NSScrollerStyleLegacy]));
        bool horizontal = false, vertical = false;
        for (int pass = 0; pass < 2; ++pass) {
            horizontal = document_.x > available.x - (vertical ? bar : 0);
            vertical = document_.y > available.y - (horizontal ? bar : 0);
        }
        visible = {available.x - (vertical ? bar : 0), available.y - (horizontal ? bar : 0)};
    }
    content_->SetSize(0, 0, std::max({1, document_.x, visible.x}),
                      std::max({1, document_.y, visible.y}));
    NSClipView *clip = scroll_view.contentView;
    [clip scrollToPoint:[clip constrainBoundsRect:clip.bounds].origin];
    [scroll_view reflectScrolledClipView:clip];
}

void NativeDocumentScroller::scrollTo(wxPoint origin) {
    auto *scroll_view = static_cast<NSScrollView *>(scroll_view_);
    NSClipView *clip = scroll_view.contentView;
    NSRect bounds = clip.bounds;
    bounds.origin = NSMakePoint(origin.x, origin.y);
    [clip scrollToPoint:[clip constrainBoundsRect:bounds].origin];
    [scroll_view reflectScrolledClipView:clip];
}
} // namespace dewarper::gui
