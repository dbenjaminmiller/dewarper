#include "desktop_integration.hpp"
#include "application_icons.hpp"

#include <wx/wx.h>
#include <wx/file.h>
#include <wx/filename.h>
#include <wx/notifmsg.h>
#include <wx/stdpaths.h>
#include <wx/msw/registry.h>
#include <wx/msw/wrapwin.h>
#include <shellapi.h>
#include "windows_toast_abi.hpp"

#include <cwchar>
#include <memory>
#include <type_traits>
#include <utility>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <objidl.h>

namespace dewarper::gui {
namespace {
using namespace windows_toast_abi;

constexpr const wchar_t *kApplicationId = L"org.dbmiller.dewarper";

struct WindowsRuntime {
    HRESULT(WINAPI *initialize)(UINT32) = nullptr;
    void(WINAPI *uninitialize)() = nullptr;
    HRESULT(WINAPI *get_activation_factory)(HSTRING, REFIID, void **) = nullptr;
    HRESULT(WINAPI *activate_instance)(HSTRING, IInspectable **) = nullptr;
    HRESULT(WINAPI *create_string)(LPCWSTR, UINT32, HSTRING *) = nullptr;
    HRESULT(WINAPI *delete_string)(HSTRING) = nullptr;
};

const WindowsRuntime *windowsRuntime() {
    static const WindowsRuntime *const runtime = []() -> const WindowsRuntime * {
        if (!wxCheckOsVersion(10))
            return nullptr;
        const HMODULE combase = ::LoadLibraryW(L"combase.dll");
        if (!combase)
            return nullptr;
        static WindowsRuntime functions;
        const auto find = [combase](auto &function, const char *name) {
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(
                reinterpret_cast<void *>(::GetProcAddress(combase, name)));
            return function != nullptr;
        };
        if (!find(functions.initialize, "RoInitialize") ||
            !find(functions.uninitialize, "RoUninitialize") ||
            !find(functions.get_activation_factory, "RoGetActivationFactory") ||
            !find(functions.activate_instance, "RoActivateInstance") ||
            !find(functions.create_string, "WindowsCreateString") ||
            !find(functions.delete_string, "WindowsDeleteString"))
            return nullptr;
        return &functions;
    }();
    return runtime;
}

class RuntimeString {
  public:
    RuntimeString(const WindowsRuntime &runtime, const wchar_t *text) : runtime_(runtime) {
        if (FAILED(runtime_.create_string(text, static_cast<UINT32>(std::wcslen(text)), &string_)))
            string_ = nullptr;
    }
    ~RuntimeString() {
        if (string_)
            runtime_.delete_string(string_);
    }
    RuntimeString(const RuntimeString &) = delete;
    RuntimeString &operator=(const RuntimeString &) = delete;
    HSTRING get() const { return string_; }

  private:
    const WindowsRuntime &runtime_;
    HSTRING string_ = nullptr;
};

template <class Interface> class Reference {
  public:
    Reference() = default;
    ~Reference() {
        if (pointer_)
            pointer_->Release();
    }
    Reference(const Reference &) = delete;
    Reference &operator=(const Reference &) = delete;
    Interface *operator->() const { return pointer_; }
    Interface *get() const { return pointer_; }
    Interface **out() { return &pointer_; }
    void **outVoid() { return reinterpret_cast<void **>(&pointer_); }

  private:
    Interface *pointer_ = nullptr;
};

class ToastEventHandler final : public IToastEventHandler {
  public:
    ToastEventHandler(const IID &iid, std::function<void(IInspectable *)> invoke)
        : iid_(iid), invoke_(std::move(invoke)) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void **result) override {
        if (!result)
            return E_POINTER;
        *result = nullptr;
        if (iid == __uuidof(IUnknown) || iid == __uuidof(IAgileObject) || iid == iid_) {
            *result = static_cast<IToastEventHandler *>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const auto count = --references_;
        if (!count)
            delete this;
        return count;
    }
    HRESULT STDMETHODCALLTYPE Invoke(IToastNotification *, IInspectable *arguments) override {
        try {
            invoke_(arguments);
        } catch (...) {
            return E_FAIL;
        }
        return S_OK;
    }

  private:
    std::atomic<ULONG> references_{1};
    IID iid_;
    std::function<void(IInspectable *)> invoke_;
};

struct ToastRegistration {
    Reference<IToastNotification> toast;
    ToastEventToken activated{}, dismissed{}, failed{};
    bool has_activated = false, has_dismissed = false, has_failed = false;
    std::function<void()> callback;
    ~ToastRegistration() {
        if (has_activated)
            toast->remove_Activated(activated);
        if (has_dismissed)
            toast->remove_Dismissed(dismissed);
        if (has_failed)
            toast->remove_Failed(failed);
    }
};

class ToastNotifications {
  public:
    static ToastNotifications &instance() {
        static auto *const value = new ToastNotifications;
        return *value;
    }
    bool start(const WindowsRuntime &runtime) {
        if (closed_ || !wxTheApp)
            return false;
        if (!app_) {
            const HRESULT initialized = runtime.initialize(0);
            if (FAILED(initialized) && initialized != RPC_E_CHANGED_MODE)
                return false;
            owns_runtime_ = SUCCEEDED(initialized);
            runtime_ = &runtime;
            std::lock_guard<std::mutex> lock(dispatch_mutex_);
            app_ = wxTheApp;
        }
        return true;
    }
    std::uint64_t nextId() { return ++next_id_; }
    void retain(std::uint64_t id, std::unique_ptr<ToastRegistration> registration) {
        while (registrations_.size() >= 64)
            registrations_.erase(registrations_.begin());
        registrations_.emplace(id, std::move(registration));
    }
    void complete(std::uint64_t id, bool activated) {
        const auto found = registrations_.find(id);
        if (found == registrations_.end())
            return;
        auto callback = activated ? std::move(found->second->callback) : std::function<void()>{};
        registrations_.erase(found);
        if (callback)
            callback();
    }
    void post(std::uint64_t id, bool activated) {
        std::lock_guard<std::mutex> lock(dispatch_mutex_);
        if (app_)
            app_->CallAfter([id, activated] { instance().complete(id, activated); });
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(dispatch_mutex_);
            app_ = nullptr;
            closed_ = true;
        }
        registrations_.clear();
        if (owns_runtime_)
            runtime_->uninitialize();
        owns_runtime_ = false;
    }

  private:
    std::mutex dispatch_mutex_;
    wxApp *app_ = nullptr;
    const WindowsRuntime *runtime_ = nullptr;
    bool owns_runtime_ = false, closed_ = false;
    std::uint64_t next_id_ = 0;
    std::map<std::uint64_t, std::unique_ptr<ToastRegistration>> registrations_;
};

bool subscribeToast(ToastRegistration &registration, std::uint64_t id) {
    auto *activated = new ToastEventHandler(
        kActivatedHandler, [id](IInspectable *) { ToastNotifications::instance().post(id, true); });
    registration.has_activated =
        SUCCEEDED(registration.toast->add_Activated(activated, &registration.activated));
    activated->Release();
    if (!registration.has_activated)
        return false;
    auto *dismissed = new ToastEventHandler(kDismissedHandler, [id](IInspectable *arguments) {
        int reason = 0;
        if (arguments &&
            SUCCEEDED(static_cast<IToastDismissedArguments *>(arguments)->get_Reason(&reason)) &&
            reason == 2)
            return;
        ToastNotifications::instance().post(id, false);
    });
    registration.has_dismissed =
        SUCCEEDED(registration.toast->add_Dismissed(dismissed, &registration.dismissed));
    dismissed->Release();
    if (!registration.has_dismissed)
        return false;
    auto *failed = new ToastEventHandler(
        kFailedHandler, [id](IInspectable *) { ToastNotifications::instance().post(id, false); });
    registration.has_failed =
        SUCCEEDED(registration.toast->add_Failed(failed, &registration.failed));
    failed->Release();
    return registration.has_failed;
}

wxString escapedXml(const wxString &text) {
    wxString escaped;
    for (const auto character : text) {
        if (character == '&')
            escaped += "&amp;";
        else if (character == '<')
            escaped += "&lt;";
        else if (character == '>')
            escaped += "&gt;";
        else if (character == '"')
            escaped += "&quot;";
        else
            escaped += character;
    }
    return escaped;
}

void registerApplicationId() {
    static bool registered = false;
    if (registered)
        return;
    registered = true;
    wxRegKey key(wxRegKey::HKCU, wxString("Software\\Classes\\AppUserModelId\\") + kApplicationId);
    if (!key.Create(false))
        return;
    key.SetValue("DisplayName", "Dewarper");
    const wxFileName icon(wxStandardPaths::Get().GetUserLocalDataDir(), "notification-icon.png");
    if (!icon.Mkdir(wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL))
        return;
    const auto &drawing =
        application_icons[sizeof application_icons / sizeof *application_icons - 1];
    if (!icon.FileExists() || icon.GetSize() != wxULongLong(drawing.size)) {
        wxFile file(icon.GetFullPath(), wxFile::write);
        if (!file.IsOpened() || file.Write(drawing.png, drawing.size) != drawing.size)
            return;
    }
    key.SetValue("IconUri", icon.GetFullPath());
}

bool showToast(const wxString &title, const wxString &subtitle, const wxString &body,
               const std::function<void()> &activated) {
    const auto *runtime = windowsRuntime();
    if (!runtime || !ToastNotifications::instance().start(*runtime))
        return false;
    registerApplicationId();
    const RuntimeString manager_class(*runtime,
                                      L"Windows.UI.Notifications.ToastNotificationManager");
    Reference<IToastNotificationManagerStatics> manager;
    if (!manager_class.get() ||
        FAILED(runtime->get_activation_factory(
            manager_class.get(), kIToastNotificationManagerStatics, manager.outVoid())))
        return false;
    const RuntimeString id(*runtime, kApplicationId);
    Reference<IToastNotifier> notifier;
    if (!id.get() || FAILED(manager->CreateToastNotifierWithId(id.get(), notifier.out())))
        return false;
    wxString content = "<toast><visual><binding template=\"ToastGeneric\">";
    for (const auto *line : {&title, &subtitle, &body})
        if (!line->empty())
            content += "<text>" + escapedXml(*line) + "</text>";
    content += "</binding></visual></toast>";
    const RuntimeString document_class(*runtime, L"Windows.Data.Xml.Dom.XmlDocument");
    const RuntimeString text(*runtime, content.wc_str());
    Reference<IInspectable> instance;
    Reference<IXmlDocumentIO> loader;
    Reference<IXmlDocument> document;
    if (!document_class.get() || !text.get() ||
        FAILED(runtime->activate_instance(document_class.get(), instance.out())) ||
        FAILED(instance->QueryInterface(kIXmlDocumentIO, loader.outVoid())) ||
        FAILED(loader->LoadXml(text.get())) ||
        FAILED(instance->QueryInterface(kIXmlDocument, document.outVoid())))
        return false;
    const RuntimeString toast_class(*runtime, L"Windows.UI.Notifications.ToastNotification");
    Reference<IToastNotificationFactory> factory;
    auto registration = std::make_unique<ToastRegistration>();
    registration->callback = activated;
    if (!toast_class.get() ||
        FAILED(runtime->get_activation_factory(toast_class.get(), kIToastNotificationFactory,
                                               factory.outVoid())) ||
        FAILED(factory->CreateToastNotification(document.get(), registration->toast.out())))
        return false;
    auto &notifications = ToastNotifications::instance();
    const auto notification_id = notifications.nextId();
    if (!subscribeToast(*registration, notification_id))
        return false;
    auto *toast = registration->toast.get();
    notifications.retain(notification_id, std::move(registration));
    if (FAILED(notifier->Show(toast))) {
        notifications.complete(notification_id, false);
        return false;
    }
    return true;
}
} // namespace

void postNotification(const wxString &title, const wxString &subtitle, const wxString &body,
                      std::function<void()> activated) {
    if (showToast(title, subtitle, body, activated))
        return;
    auto *balloon =
        new wxNotificationMessage(title, subtitle.empty() ? body : subtitle + "\n" + body);
    const auto released = std::make_shared<bool>(false);
    const auto release = [balloon, released] {
        if (!std::exchange(*released, true))
            wxTheApp->CallAfter([balloon] { delete balloon; });
    };
    balloon->Bind(wxEVT_NOTIFICATION_MESSAGE_CLICK,
                  [release, activated = std::move(activated)](wxCommandEvent &) {
                      if (activated)
                          activated();
                      release();
                  });
    balloon->Bind(wxEVT_NOTIFICATION_MESSAGE_DISMISSED, [release](wxCommandEvent &) { release(); });
    if (!balloon->Show())
        delete balloon;
}

void shutdownNotifications() { ToastNotifications::instance().shutdown(); }

void setShutdownBlockReason(wxWindow *window, const wxString &reason) {
    const auto handle = static_cast<HWND>(window->GetHandle());
    if (!handle)
        return;
    if (reason.empty())
        ::ShutdownBlockReasonDestroy(handle);
    else
        ::ShutdownBlockReasonCreate(handle, reason.wc_str());
}

void showHelp() {
    const void *data = nullptr;
    std::size_t size = 0;
    const wxFileName file(wxStandardPaths::Get().GetUserLocalDataDir(), "dewarper.chm");
    if (!wxLoadUserResource(&data, &size, "HELP", wxT("CHM")) ||
        !file.Mkdir(wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL))
        return;
    {
        const wxLogNull open_already;
        wxFile written(file.GetFullPath(), wxFile::write);
        if (written.IsOpened())
            written.Write(data, size);
    }
    wxLaunchDefaultApplication(file.GetFullPath());
}

wxString launchActivation() {
    ::AllowSetForegroundWindow(ASFW_ANY);
    return {};
}

void bringToFront(wxTopLevelWindow *window, const wxString &) {
    window->Iconize(false);
    window->Raise();
}

wxString systemFileName(const std::filesystem::path &file) {
    if (!file.is_absolute())
        return {};
    auto path = file;
    path.make_preferred();
    SHFILEINFOW info{};
    if (!::SHGetFileInfoW(path.c_str(), 0, &info, sizeof info, SHGFI_DISPLAYNAME) ||
        !info.szDisplayName[0])
        return {};
    return wxString(info.szDisplayName);
}
} // namespace dewarper::gui
