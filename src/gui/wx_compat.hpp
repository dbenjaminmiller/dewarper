#pragma once

#include <wx/window.h>
#include <wx/bitmap.h>
#include <wx/image.h>
#include <wx/arrstr.h>
#include <wx/utils.h>
#include <wx/dcclient.h>
#include <wx/dcmemory.h>
#include <wx/graphics.h>
#include <cstddef>

#include <wx/translation.h>

#ifndef wxGETTEXT_IN_CONTEXT
#define wxGETTEXT_IN_CONTEXT(context, text) wxGetTranslation(text)
#define wxGETTEXT_IN_CONTEXT_PLURAL(context, singular, plural, count)                              \
    wxGetTranslation((singular), (plural), (count))
#endif
#ifndef wxTRANSLATE_IN_CONTEXT
#define wxTRANSLATE_IN_CONTEXT(context, text) text
#endif

#if wxCHECK_VERSION(3, 1, 6)
#include <wx/bmpbndl.h>
#else
class wxBitmapBundle {
  public:
    wxBitmapBundle() = default;
    wxBitmapBundle(const wxBitmap &bitmap) : bitmap_(bitmap) {}
    wxBitmapBundle(const wxImage &image) : bitmap_(image) {}
    static wxBitmapBundle FromBitmap(const wxBitmap &bitmap) { return bitmap; }
    static wxBitmapBundle FromBitmaps(const wxBitmap &bitmap, const wxBitmap &) { return bitmap; }
    bool IsOk() const { return bitmap_.IsOk(); }
    operator const wxBitmap &() const { return bitmap_; }

  private:
    wxBitmap bitmap_;
};
#endif

namespace dewarper::gui {
inline int dipPixels(const wxWindow *window, int pixels) {
#if wxCHECK_VERSION(3, 1, 0)
    return window->FromDIP(pixels);
#else
    (void)window;
    return pixels;
#endif
}

inline wxSize dipSize(const wxWindow *window, int width, int height) {
    return {width < 0 ? width : dipPixels(window, width),
            height < 0 ? height : dipPixels(window, height)};
}

inline double dipScale(const wxWindow *window) {
#if defined(wxHAS_DPI_INDEPENDENT_PIXELS) || !wxCHECK_VERSION(3, 1, 4)
    (void)window;
    return 1.;
#else
    return window->GetDPIScaleFactor();
#endif
}

inline double contentScale(const wxWindow *window) {
#if wxCHECK_VERSION(3, 2, 0)
    return window->GetContentScaleFactor();
#else
    (void)window;
    return 1.;
#endif
}

inline wxBitmap scaledBitmap(const wxImage &image, double scale) {
#if wxCHECK_VERSION(3, 2, 0)
    return wxBitmap(image, -1, scale);
#else
    (void)scale;
    return wxBitmap(image);
#endif
}

inline wxBitmap greyscaleBitmap(const wxBitmap &bitmap) {
#if wxCHECK_VERSION(3, 2, 0)
    return scaledBitmap(bitmap.ConvertToImage().ConvertToGreyscale(), bitmap.GetScaleFactor());
#else
    return wxBitmap(bitmap.ConvertToImage().ConvertToGreyscale());
#endif
}

inline int bitmapLogicalHeight(const wxBitmap &bitmap) {
#if wxCHECK_VERSION(3, 1, 6)
    return bitmap.GetLogicalHeight();
#else
    return bitmap.GetHeight();
#endif
}

inline wxSize bitmapLogicalSize(const wxBitmap &bitmap) {
#if wxCHECK_VERSION(3, 1, 6)
    return bitmap.GetLogicalSize();
#else
    return bitmap.GetSize();
#endif
}

inline bool createBitmapWithLogicalSize(wxBitmap &bitmap, wxSize size, double scale) {
#if wxCHECK_VERSION(3, 3, 0)
    return bitmap.CreateWithLogicalSize(size, scale);
#elif wxCHECK_VERSION(3, 1, 6)
    return bitmap.CreateWithDIPSize(size, scale);
#else
    return bitmap.CreateScaled(size.x, size.y, wxBITMAP_SCREEN_DEPTH, scale);
#endif
}

inline wxGraphicsContext *graphicsContextFor(wxDC &dc) {
#if wxCHECK_VERSION(3, 1, 1)
    return wxGraphicsContext::CreateFromUnknownDC(dc);
#else
    if (auto *window = dynamic_cast<wxWindowDC *>(&dc))
        return wxGraphicsContext::Create(*window);
    if (auto *memory = dynamic_cast<wxMemoryDC *>(&dc))
        return wxGraphicsContext::Create(*memory);
    return nullptr;
#endif
}
} // namespace dewarper::gui
