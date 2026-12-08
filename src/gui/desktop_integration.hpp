#pragma once

#include <wx/string.h>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

class wxTopLevelWindow;
class wxWindow;

namespace dewarper::gui {
wxString systemFileName(const std::filesystem::path &file);

void showHelp();

#if defined(__WXOSX__) || defined(__WXGTK__)
void showApplicationProgress(std::optional<double> fraction);
#else
inline void showApplicationProgress(std::optional<double>) {}
#endif

#ifdef __WXOSX__
void prepareNotifications();
#else
inline void prepareNotifications() {}
#endif

#ifdef __WXMSW__
void shutdownNotifications();
#else
inline void shutdownNotifications() {}
#endif

void postNotification(const wxString &title, const wxString &subtitle, const wxString &body,
                      std::function<void()> activated);

#ifdef __WXGTK__
void nameAfterDesktopEntry();

void showItemsInFileManager(const std::vector<std::string> &paths,
                            std::function<void()> unanswered);
#endif

#ifdef __WXMSW__
void setShutdownBlockReason(wxWindow *window, const wxString &reason);
#endif

#ifndef __WXOSX__
wxString launchActivation();
void bringToFront(wxTopLevelWindow *window, const wxString &activation);
#endif
} // namespace dewarper::gui
