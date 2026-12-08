#pragma once

class wxTopLevelWindow;
#ifdef __WXOSX__
#include <wx/colour.h>
#include <wx/event.h>
#include <wx/string.h>
#include <filesystem>
#include <functional>
#include <optional>
#include <utility>
#include <vector>
namespace dewarper {
struct BatchProject;
struct PipelineCallbacks;
} // namespace dewarper
class wxWindow;
class wxBitmap;
class wxString;
class wxArrayString;
class wxRect;
class wxColour;
class wxMenuBar;
class wxMenu;
class wxMenuItem;
class wxSlider;
#include <wx/gdicmn.h>
#include <wx/bmpbndl.h>
#endif
namespace dewarper::gui {
#ifdef __WXOSX__
void preflightProjectOpenAccess(const std::filesystem::path &path,
                                const std::filesystem::path &cache_project,
                                const PipelineCallbacks &callbacks);
void preflightProjectSourceAccess(const BatchProject &project,
                                  const std::filesystem::path &selected,
                                  const PipelineCallbacks &callbacks);
void disableNativeTabbing(wxTopLevelWindow *window);
bool confirmDestructive(wxWindow *owner, const wxString &message, const wxString &detail,
                        const wxString &action);
void useSeamlessTitleBar(wxTopLevelWindow *window);
bool usesSettingsLabel();
wxBitmap applicationIconBitmap(int points);
wxBitmap systemSymbolBitmap(const char *name, const wxString &description, int points);
wxBitmapBundle systemSymbolIcon(const char *name, const wxString &description);
enum class SymbolColour { Multicolour, Accent, Secondary };
wxBitmapBundle systemSymbolIcon(const char *name, const wxString &description, SymbolColour colour);
void useInsetListStyle(wxWindow *list);
void showImageOnly(wxWindow *button);
void useSidebarMaterial(wxWindow *panel);
void useBarMaterial(wxWindow *panel);
void backFloatingButton(wxWindow *button);
std::pair<wxColour, wxColour> sidebarSelectionColours(bool emphasized);
wxColour secondaryLabelColour();
wxColour documentBackgroundColour();
void useWindowMenuOf(wxMenuBar *bar);
void followMenuBarWindowMenu();
void useSystemFullScreenCommand(wxMenu *menu, wxMenuItem *item);
void useBorderlessToolbarItems(wxTopLevelWindow *window);
wxWindow *createInspectorTabs(wxWindow *parent, const std::vector<wxString> &labels,
                              std::function<void(int)> selected);
void selectTab(wxWindow *tabs, int index);
bool setFrameResizeCursor(int position, int directions);
void useProjectIcon(wxTopLevelWindow *window);
void revealInFinder(const wxArrayString &paths);
std::optional<bool> fileExtensionHidden(const std::filesystem::path &file);
bool setFileExtensionHidden(const std::filesystem::path &file, bool hidden);
struct SaveChoice {
    wxString path;
    bool hide_extension = false;
};
std::optional<SaveChoice> chooseSaveFile(wxTopLevelWindow *owner, bool &presenting,
                                         const wxString &message, const wxString &folder,
                                         const wxString &name, const wxString &extension,
                                         std::optional<bool> hide_extension);
std::optional<wxArrayString> chooseOpenFiles(wxTopLevelWindow *owner, bool &presenting,
                                             const wxString &message, const wxString &patterns);
void configureZoomSlider(wxSlider *slider);
wxWindow *createZoomSegments(wxWindow *parent, std::function<void(bool)> zoom);
void enableZoomSegments(wxWindow *segments, bool zoom_out, bool zoom_in);
wxWindow *createPullDownButton(wxWindow *parent, const std::vector<wxString> &items,
                               const wxString &widest_title, std::function<void(int)> chosen);
void setPullDownTitle(wxWindow *button, const wxString &title);
class SmartZoomMonitor final {
  public:
    SmartZoomMonitor(wxWindow *view, std::function<void(wxPoint)> zoom);
    ~SmartZoomMonitor();
    SmartZoomMonitor(const SmartZoomMonitor &) = delete;
    SmartZoomMonitor &operator=(const SmartZoomMonitor &) = delete;

  private:
    void *monitor_;
};
class UserActivity final {
  public:
    explicit UserActivity(const wxString &reason);
    ~UserActivity();
    UserActivity(const UserActivity &) = delete;
    UserActivity &operator=(const UserActivity &) = delete;

  private:
    void *activity_;
};
wxBitmap fileIconBitmap(const wxString &path, int points);
void useWelcomeWindowStyle(wxTopLevelWindow *window);
void setAccessibilityLabel(wxWindow *window, const wxString &label);
void setAccessibilityValueDescription(wxWindow *window, const wxString &description);
class NativeScrollView final : public wxEvtHandler {
  public:
    NativeScrollView(wxWindow *container, wxWindow *content, std::function<int(int)> height);
    ~NativeScrollView() override;
    NativeScrollView(const NativeScrollView &) = delete;
    NativeScrollView &operator=(const NativeScrollView &) = delete;

    void refit();
    void scrollToVisible(const wxRect &rect);

  private:
    void containerResized(wxSizeEvent &event);
    void childFocused(wxChildFocusEvent &event);

    wxWindow *container_;
    wxWindow *content_;
    std::function<int(int)> height_;
    void *scroll_view_;
};

class NativeDocumentScroller final : public wxEvtHandler {
  public:
    NativeDocumentScroller(wxWindow *container, wxWindow *content, const wxColour &background);
    ~NativeDocumentScroller() override;
    NativeDocumentScroller(const NativeDocumentScroller &) = delete;
    NativeDocumentScroller &operator=(const NativeDocumentScroller &) = delete;

    void onResized(std::function<void()> callback) { resized_ = std::move(callback); }
    void onScrolled(std::function<void()> callback);
    wxSize visibleSize() const;
    wxPoint visibleOrigin() const;
    wxSize availableSize() const;
    void setDocumentSize(wxSize size);
    void scrollTo(wxPoint origin);

  private:
    void containerResized(wxSizeEvent &event);
    void fit();

    wxWindow *container_;
    wxWindow *content_;
    wxSize document_;
    std::function<void()> resized_;
    std::function<void()> scrolled_;
    void *scroll_view_;
    void *scroll_observer_ = nullptr;
};
#else
inline void disableNativeTabbing(wxTopLevelWindow *) {}
inline bool usesSettingsLabel() { return true; }
#endif
} // namespace dewarper::gui
