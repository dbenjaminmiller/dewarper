#pragma once

#include <hstring.h>
#include <inspectable.h>

namespace dewarper::gui::windows_toast_abi {
struct IXmlDocument : IInspectable {};
struct IXmlDocumentIO : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE LoadXml(HSTRING xml) = 0;
};
struct IToastNotification;
struct ToastEventToken {
    INT64 value = 0;
};
struct IToastEventHandler : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Invoke(IToastNotification *, IInspectable *) = 0;
};
struct IToastDismissedArguments : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Reason(int *) = 0;
};
struct IToastNotification : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Content(IXmlDocument **) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_ExpirationTime(IInspectable *) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ExpirationTime(IInspectable **) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_Dismissed(IToastEventHandler *, ToastEventToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_Dismissed(ToastEventToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_Activated(IToastEventHandler *, ToastEventToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_Activated(ToastEventToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_Failed(IToastEventHandler *, ToastEventToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_Failed(ToastEventToken) = 0;
};
constexpr IID kActivatedHandler = {
    0xab54de2d, 0x97d9, 0x5528, {0xb6, 0xad, 0x10, 0x5a, 0xfe, 0x15, 0x65, 0x30}};
constexpr IID kDismissedHandler = {
    0x61c2402f, 0x0ed0, 0x5a18, {0xab, 0x69, 0x59, 0xf4, 0xaa, 0x99, 0xa3, 0x68}};
constexpr IID kFailedHandler = {
    0x95e3e803, 0xc969, 0x5e3a, {0x97, 0x53, 0xea, 0x2a, 0xd2, 0x2a, 0x9a, 0x33}};
struct IToastNotifier : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE Show(IToastNotification *notification) = 0;
};
struct IToastNotificationManagerStatics : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE CreateToastNotifier(IToastNotifier **notifier) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateToastNotifierWithId(HSTRING id,
                                                                IToastNotifier **notifier) = 0;
};
struct IToastNotificationFactory : IInspectable {
    virtual HRESULT STDMETHODCALLTYPE CreateToastNotification(IXmlDocument *content,
                                                              IToastNotification **toast) = 0;
};
constexpr IID kIXmlDocument = {
    0xf7f3a506, 0x1e87, 0x42d6, {0xbc, 0xfb, 0xb8, 0xc8, 0x09, 0xfa, 0x54, 0x94}};
constexpr IID kIXmlDocumentIO = {
    0x6cd0e74e, 0xee65, 0x4489, {0x9e, 0xbf, 0xca, 0x43, 0xe8, 0x7b, 0xa6, 0x37}};
constexpr IID kIToastNotificationManagerStatics = {
    0x50ac103f, 0xd235, 0x4598, {0xbb, 0xef, 0x98, 0xfe, 0x4d, 0x1a, 0x3a, 0xd4}};
constexpr IID kIToastNotificationFactory = {
    0x04124b20, 0x82c6, 0x4229, {0xb1, 0x09, 0xfd, 0x9e, 0xd4, 0x66, 0x2b, 0x53}};

static_assert(sizeof(ToastEventToken) == sizeof(INT64));
} // namespace dewarper::gui::windows_toast_abi
