#include "../src/gui/desktop_integration_windows.cpp"
#include <thread>
#include <iostream>
using namespace dewarper::gui;
class ToastTestApp : public wxApp {
  public:
    bool OnInit() override { return true; }
};
wxIMPLEMENT_APP_NO_MAIN(ToastTestApp);
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
class FakeToast final : public IToastNotification {
  public:
    IToastEventHandler *activated = nullptr, *dismissed = nullptr, *failed = nullptr;
    ULONG references = 1;
    static inline int destroyed = 0;
    ~FakeToast() { ++destroyed; }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void **out) override {
        if (!out)
            return E_POINTER;
        *out = static_cast<IToastNotification *>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
    ULONG STDMETHODCALLTYPE Release() override {
        const auto n = --references;
        if (!n)
            delete this;
        return n;
    }
    HRESULT STDMETHODCALLTYPE GetIids(ULONG *count, IID **ids) override {
        *count = 0;
        *ids = nullptr;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetRuntimeClassName(HSTRING *name) override {
        *name = nullptr;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetTrustLevel(TrustLevel *trust) override {
        *trust = BaseTrust;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Content(IXmlDocument **) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE put_ExpirationTime(IInspectable *) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE get_ExpirationTime(IInspectable **) override { return E_NOTIMPL; }
    HRESULT subscribe(IToastEventHandler *value, IToastEventHandler *&slot,
                      ToastEventToken *token) {
        slot = value;
        slot->AddRef();
        token->value = 1;
        return S_OK;
    }
    HRESULT remove(IToastEventHandler *&slot) {
        if (slot) {
            slot->Release();
            slot = nullptr;
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE add_Activated(IToastEventHandler *value,
                                            ToastEventToken *token) override {
        return subscribe(value, activated, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Activated(ToastEventToken) override {
        return remove(activated);
    }
    HRESULT STDMETHODCALLTYPE add_Dismissed(IToastEventHandler *value,
                                            ToastEventToken *token) override {
        return subscribe(value, dismissed, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Dismissed(ToastEventToken) override {
        return remove(dismissed);
    }
    HRESULT STDMETHODCALLTYPE add_Failed(IToastEventHandler *value,
                                         ToastEventToken *token) override {
        return subscribe(value, failed, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Failed(ToastEventToken) override { return remove(failed); }
};
int uninitialized = 0;
HRESULT WINAPI initialize(UINT32) { return S_OK; }
void WINAPI uninitialize() { ++uninitialized; }
} // namespace
int main(int argc, char **argv) {
    try {
        require(wxEntryStart(argc, argv) && wxTheApp->CallOnInit(),
                "wx test initialization failed");
        WindowsRuntime runtime;
        runtime.initialize = initialize;
        runtime.uninitialize = uninitialize;
        auto &manager = ToastNotifications::instance();
        require(manager.start(runtime), "notification dispatcher did not start");
        const auto ui_thread = std::this_thread::get_id();
        int callbacks = 0;
        auto create = [&] {
            auto registration = std::make_unique<ToastRegistration>();
            auto *fake = new FakeToast;
            *registration->toast.out() = fake;
            registration->callback = [&] {
                require(std::this_thread::get_id() == ui_thread,
                        "activation ran off the UI thread");
                ++callbacks;
            };
            const auto id = manager.nextId();
            require(subscribeToast(*registration, id), "event subscription failed");
            manager.retain(id, std::move(registration));
            return fake;
        };
        auto *toast = create();
        std::thread event([&] {
            require(SUCCEEDED(toast->activated->Invoke(toast, nullptr)),
                    "activation callback failed");
            require(SUCCEEDED(toast->activated->Invoke(toast, nullptr)),
                    "duplicate activation callback failed");
        });
        event.join();
        require(callbacks == 0, "COM event called user callback directly");
        wxTheApp->ProcessPendingEvents();
        require(callbacks == 1 && FakeToast::destroyed == 1,
                "activation was duplicated or retained native objects");
        for (int i = 0; i != 70; ++i)
            create();
        require(FakeToast::destroyed == 7, "toast retention exceeded its bound");
        toast = create();
        toast->activated->Invoke(toast, nullptr);
        shutdownNotifications();
        wxTheApp->ProcessPendingEvents();
        require(callbacks == 1 && FakeToast::destroyed == 72 && uninitialized == 1,
                "shutdown delivered a stale callback or retained native objects");
        require(!manager.start(runtime), "dispatcher reopened after shutdown");
        wxTheApp->OnExit();
        wxEntryCleanup();
        std::cout << "Windows toast UI delivery, single activation, bounded retention and shutdown "
                     "passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
