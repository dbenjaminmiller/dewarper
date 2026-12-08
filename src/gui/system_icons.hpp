#pragma once

#include "wx_compat.hpp"
#include <wx/artprov.h>
#include <algorithm>
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 3, 0)
#include <wx/button.h>
#include <gtk/gtk.h>
#endif
#ifdef __WXMSW__
#include <wx/bmpbndl.h>
#include <wx/fontenum.h>
#include <wx/graphics.h>
#include <wx/settings.h>
#include <wx/msw/wrapwin.h>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <vector>
#endif

namespace dewarper::gui {
#ifdef __WXMSW__
inline bool windowsFontHasGlyph(const wxFont &font, wchar_t glyph) {
    if (!font.IsOk())
        return false;
    wxMemoryDC dc;
    dc.SetFont(font);
    WORD index = 0xFFFF;
    return ::GetGlyphIndicesW(static_cast<HDC>(dc.GetHDC()), &glyph, 1, &index,
                              GGI_MARK_NONEXISTING_GLYPHS) != GDI_ERROR &&
           index != 0 && index != 0xFFFF;
}

class DrawnIconBundle final : public wxBitmapBundleImpl {
  public:
    DrawnIconBundle(int points, std::function<wxImage(int size)> draw)
        : points_(points), draw_(std::move(draw)) {}
    wxSize GetDefaultSize() const override { return {points_, points_}; }
    wxSize GetPreferredBitmapSizeAtScale(double scale) const override {
        const int size = std::max(1, wxRound(points_ * scale));
        return {size, size};
    }
    wxBitmap GetBitmap(const wxSize &size) override {
        const int pixels = std::max(1, std::min(size.x, size.y));
        auto &drawn = drawn_[pixels];
        if (!drawn.IsOk())
            drawn = wxBitmap(draw_(pixels));
        return drawn;
    }

  private:
    int points_;
    std::function<wxImage(int)> draw_;
    std::map<int, wxBitmap> drawn_;
};

inline wxImage drawFontGlyph(const wxString &face, wchar_t glyph, int size, const wxColour &colour,
                             bool mirrored = false) {
    std::vector<wxGraphicsRenderer *> renderers;
#if wxUSE_GRAPHICS_DIRECT2D
    renderers.push_back(wxGraphicsRenderer::GetDirect2DRenderer());
#endif
#if wxUSE_GRAPHICS_GDIPLUS
    renderers.push_back(wxGraphicsRenderer::GetGDIPlusRenderer());
#endif
    const wxString text(glyph);
    for (auto *renderer : renderers) {
        if (!renderer)
            continue;
        wxImage image(size, size);
        image.InitAlpha();
        std::fill_n(image.GetAlpha(), size * size, static_cast<unsigned char>(0));
        {
            std::unique_ptr<wxGraphicsContext> gc(renderer->CreateContextFromImage(image));
            if (!gc)
                continue;
            gc->SetAntialiasMode(wxANTIALIAS_DEFAULT);
            wxFont font(wxFontInfo(wxSize(0, size)).FaceName(face));
            double width = 0, height = 0;
            gc->SetFont(font, colour);
            gc->GetTextExtent(text, &width, &height);
            if (width > 0 && std::abs(width - size) > .5) {
                font = font.Scaled(static_cast<float>(size / width));
                gc->SetFont(font, colour);
                gc->GetTextExtent(text, &width, &height);
            }
            gc->DrawText(text, (size - width) / 2, (size - height) / 2);
        }
        const auto *alpha = image.GetAlpha();
        if (std::any_of(alpha, alpha + size * size, [](unsigned char value) { return value; }))
            return mirrored ? image.Mirror(true) : image;
    }
    return {};
}

inline wxFont windowsIconFont(wchar_t glyph, int points) {
    for (const char *face : {"Segoe Fluent Icons", "Segoe MDL2 Assets"}) {
        if (!wxFontEnumerator::IsValidFacename(face))
            continue;
        const wxFont font(wxFontInfo(points * .75).FaceName(face));
        if (windowsFontHasGlyph(font, glyph))
            return font;
    }
    return {};
}

inline wxBitmapBundle windowsIconGlyph(wchar_t glyph, int points, bool mirrored = false) {
    const auto colour = wxSystemSettings::GetColour(wxSYS_COLOUR_BTNTEXT);
    for (const char *face : {"Segoe Fluent Icons", "Segoe MDL2 Assets"}) {
        if (!wxFontEnumerator::IsValidFacename(face) ||
            !windowsFontHasGlyph(wxFont(wxFontInfo(12).FaceName(face)), glyph) ||
            !drawFontGlyph(face, glyph, points, colour).IsOk())
            continue;
        return wxBitmapBundle::FromImpl(
            new DrawnIconBundle(points, [face = wxString(face), glyph, colour, mirrored](int size) {
                return drawFontGlyph(face, glyph, size, colour, mirrored);
            }));
    }
    return {};
}
#endif
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 3, 0)
inline void setLegacyGtkButtonIcon(wxButton *button, const wxBitmapBundle &icon,
                                   const wxString &fallback) {
    button->SetBitmap(wxNullBitmap);
    button->SetLabel(icon.IsOk() ? wxString() : fallback);
    auto *native = GTK_BUTTON(button->GetHandle());
    GtkWidget *image = nullptr;
    if (icon.IsOk()) {
#if wxCHECK_VERSION(3, 1, 6)
        const auto bitmap = icon.GetBitmapFor(button);
#else
        const wxBitmap &bitmap = icon;
#endif
#if wxCHECK_VERSION(3, 2, 0)
        auto *surface = gdk_cairo_surface_create_from_pixbuf(
            bitmap.GetPixbuf(), std::max(1, wxRound(bitmap.GetScaleFactor())), nullptr);
        image = gtk_image_new_from_surface(surface);
        cairo_surface_destroy(surface);
#else
        image = gtk_image_new_from_pixbuf(bitmap.GetPixbuf());
#endif
        gtk_widget_show(image);
    }
    gtk_button_set_image(native, image);
    gtk_button_set_always_show_image(native, TRUE);
    button->InvalidateBestSize();
}
#endif
#ifdef __WXGTK__
inline wxBitmapBundle themeIcon(const char *name, const wxArtClient &client,
                                const wxSize &size = wxDefaultSize) {
#if wxCHECK_VERSION(3, 1, 6)
    return wxArtProvider::GetBitmapBundle(name, client, size);
#else
    return wxArtProvider::GetBitmap(name, client, size);
#endif
}
#endif
} // namespace dewarper::gui
