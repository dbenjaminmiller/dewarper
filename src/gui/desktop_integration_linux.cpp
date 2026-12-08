#include "desktop_integration.hpp"
#include "notification_queue.hpp"

#include <wx/wx.h>
#include <wx/notifmsg.h>

#include <gio/gio.h>
#include <gtk/gtk.h>
#ifdef GDK_WINDOWING_X11
#include <gdk/gdkx.h>
#endif

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>

namespace dewarper::gui {
namespace {
constexpr const char *kDesktopEntry = "org.dbmiller.dewarper";

GDBusConnection *sessionBus() {
    static GDBusConnection *const bus = [] {
        GError *error = nullptr;
        GDBusConnection *connection = g_bus_get_sync(G_BUS_TYPE_SESSION, nullptr, &error);
        if (error)
            g_error_free(error);
        return connection;
    }();
    return bus;
}

void callService(const char *service, const char *path, const char *interface, const char *method,
                 GVariant *parameters, const GVariantType *reply,
                 std::function<void(GVariant *)> answered) {
    using Answer = std::function<void(GVariant *)>;
    g_dbus_connection_call(
        sessionBus(), service, path, interface, method, parameters, reply, G_DBUS_CALL_FLAGS_NONE,
        -1, nullptr,
        [](GObject *source, GAsyncResult *result, gpointer data) {
            const std::unique_ptr<Answer> answered(static_cast<Answer *>(data));
            GError *error = nullptr;
            GVariant *values =
                g_dbus_connection_call_finish(G_DBUS_CONNECTION(source), result, &error);
            if (error)
                g_error_free(error);
            (*answered)(values);
            if (values)
                g_variant_unref(values);
        },
        new Answer(std::move(answered)));
}

void showFallbackNotification(const wxString &title, const wxString &text) {
    static wxNotificationMessage *shown = nullptr;
    delete shown;
    shown = new wxNotificationMessage(title, text);
    shown->Show();
}

std::map<guint32, std::function<void()>> &notificationActions() {
    static std::map<guint32, std::function<void()>> actions;
    return actions;
}

NotificationQueue &notificationQueue() {
    static NotificationQueue queue;
    return queue;
}

void followNotifications() {
    static bool following = false;
    if (following)
        return;
    following = true;
    const auto follow = [](const char *signal, GDBusSignalCallback callback) {
        g_dbus_connection_signal_subscribe(sessionBus(), nullptr, "org.freedesktop.Notifications",
                                           signal, "/org/freedesktop/Notifications", nullptr,
                                           G_DBUS_SIGNAL_FLAGS_NONE, callback, nullptr, nullptr);
    };
    follow("ActionInvoked", [](GDBusConnection *, const gchar *, const gchar *, const gchar *,
                               const gchar *, GVariant *parameters, gpointer) {
        guint32 id = 0;
        const gchar *action = nullptr;
        g_variant_get(parameters, "(u&s)", &id, &action);
        auto &actions = notificationActions();
        const auto found = actions.find(id);
        if (found == actions.end() || std::strcmp(action, "default") != 0)
            return;
        const auto activated = std::move(found->second);
        actions.erase(found);
        if (activated)
            activated();
    });
    follow("NotificationClosed", [](GDBusConnection *, const gchar *, const gchar *, const gchar *,
                                    const gchar *, GVariant *parameters, gpointer) {
        guint32 id = 0, reason = 0;
        g_variant_get(parameters, "(uu)", &id, &reason);
        notificationActions().erase(id);
    });
}

void notify(const wxString &title, const wxString &text, std::function<void()> activated,
            bool markup) {
    GVariantBuilder actions;
    g_variant_builder_init(&actions, G_VARIANT_TYPE("as"));
    if (activated) {
        g_variant_builder_add(&actions, "s", "default");
        g_variant_builder_add(&actions, "s", _("Show").utf8_str().data());
    }
    GVariantBuilder hints;
    g_variant_builder_init(&hints, G_VARIANT_TYPE("a{sv}"));
    g_variant_builder_add(&hints, "{sv}", "desktop-entry", g_variant_new_string(kDesktopEntry));
    g_variant_builder_add(&hints, "{sv}", "category", g_variant_new_string("transfer.complete"));
    const wxScopedCharBuffer utf8 = text.utf8_str();
    gchar *body = markup ? g_markup_escape_text(utf8.data(), -1) : g_strdup(utf8.data());
    GVariant *parameters = g_variant_new("(susssasa{sv}i)", "Dewarper", 0u, kDesktopEntry,
                                         title.utf8_str().data(), body, &actions, &hints, -1);
    g_free(body);
    callService("org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                "org.freedesktop.Notifications", "Notify", parameters, G_VARIANT_TYPE("(u)"),
                [title, text, activated = std::move(activated)](GVariant *reply) mutable {
                    if (!reply) {
                        showFallbackNotification(title, text);
                        return;
                    }
                    guint32 id = 0;
                    g_variant_get(reply, "(u)", &id);
                    if (activated)
                        notificationActions()[id] = std::move(activated);
                });
}
} // namespace

void showApplicationProgress(std::optional<double> fraction) {
    if (!sessionBus())
        return;
    static const std::string application =
        std::string("application://") + kDesktopEntry + ".desktop";
    static const std::string path =
        "/com/canonical/unity/launcherentry/" + std::to_string(g_str_hash(application.c_str()));
    GVariantBuilder properties;
    g_variant_builder_init(&properties, G_VARIANT_TYPE("a{sv}"));
    g_variant_builder_add(&properties, "{sv}", "progress",
                          g_variant_new_double(fraction ? std::clamp(*fraction, 0., 1.) : 0.));
    g_variant_builder_add(&properties, "{sv}", "progress-visible",
                          g_variant_new_boolean(fraction.has_value()));
    g_dbus_connection_emit_signal(
        sessionBus(), nullptr, path.c_str(), "com.canonical.Unity.LauncherEntry", "Update",
        g_variant_new("(sa{sv})", application.c_str(), &properties), nullptr);
}

void postNotification(const wxString &title, const wxString &subtitle, const wxString &body,
                      std::function<void()> activated) {
    const wxString text = subtitle.empty() ? body : subtitle + "\n" + body;
    if (!sessionBus()) {
        showFallbackNotification(title, text);
        return;
    }
    followNotifications();
    const bool query = notificationQueue().submit(
        [title, text, activated = std::move(activated)](std::optional<bool> markup) mutable {
            if (markup)
                notify(title, text, std::move(activated), *markup);
            else
                showFallbackNotification(title, text);
        });
    if (!query)
        return;
    callService("org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                "org.freedesktop.Notifications", "GetCapabilities", nullptr, G_VARIANT_TYPE("(as)"),
                [](GVariant *reply) {
                    std::optional<bool> markup;
                    if (reply) {
                        markup = false;
                        GVariantIter *capabilities = nullptr;
                        g_variant_get(reply, "(as)", &capabilities);
                        const gchar *capability = nullptr;
                        while (g_variant_iter_loop(capabilities, "&s", &capability))
                            if (std::strcmp(capability, "body-markup") == 0)
                                markup = true;
                        g_variant_iter_free(capabilities);
                    }
                    notificationQueue().resolved(markup);
                });
}

void showItemsInFileManager(const std::vector<std::string> &paths,
                            std::function<void()> unanswered) {
    if (!sessionBus() || paths.empty()) {
        unanswered();
        return;
    }
    GVariantBuilder uris;
    g_variant_builder_init(&uris, G_VARIANT_TYPE("as"));
    for (const auto &path : paths)
        if (gchar *uri = g_filename_to_uri(path.c_str(), nullptr, nullptr)) {
            g_variant_builder_add(&uris, "s", uri);
            g_free(uri);
        }
    callService("org.freedesktop.FileManager1", "/org/freedesktop/FileManager1",
                "org.freedesktop.FileManager1", "ShowItems", g_variant_new("(ass)", &uris, ""),
                nullptr, [unanswered = std::move(unanswered)](GVariant *reply) {
                    if (!reply)
                        unanswered();
                });
}

wxString systemFileName(const std::filesystem::path &file) {
    if (file.filename().empty())
        return {};
    gchar *name = g_filename_display_basename(file.c_str());
    const auto shown = wxString::FromUTF8(name);
    g_free(name);
    return shown;
}

void showHelp() { wxExecute("yelp help:dewarper"); }

void nameAfterDesktopEntry() { g_set_prgname(kDesktopEntry); }

wxString launchActivation() {
#ifdef GDK_WINDOWING_X11
    if (auto *display = gdk_display_get_default(); GDK_IS_X11_DISPLAY(display))
        return wxString::FromUTF8(gdk_x11_display_get_startup_notification_id(display));
#endif
    return wxString::FromUTF8(g_getenv("XDG_ACTIVATION_TOKEN"));
}

void bringToFront(wxTopLevelWindow *window, const wxString &activation) {
    window->Iconize(false);
    if (!activation.empty())
        gtk_window_set_startup_id(GTK_WINDOW(window->GetHandle()), activation.utf8_str());
    window->Raise();
}
} // namespace dewarper::gui
