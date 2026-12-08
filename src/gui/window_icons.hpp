#pragma once

#ifndef __WXOSX__
#include "application_icons.hpp"
#include "svg_image.hpp"
#include "wx_compat.hpp"
#include <wx/icon.h>
#include <wx/iconbndl.h>
#include <wx/image.h>
#include <wx/imagpng.h>
#include <wx/mstream.h>
#include <algorithm>
#include <vector>

namespace dewarper::gui {
inline const std::vector<wxImage> &applicationIconImages() {
    static const std::vector<wxImage> images = [] {
        if (!wxImage::FindHandler(wxBITMAP_TYPE_PNG))
            wxImage::AddHandler(new wxPNGHandler);
        std::vector<wxImage> loaded;
        for (const auto &icon : application_icons) {
            wxMemoryInputStream stream(icon.png, icon.size);
            wxImage image;
            if (image.LoadFile(stream, wxBITMAP_TYPE_PNG))
                loaded.push_back(image);
        }
        return loaded;
    }();
    return images;
}

inline wxIconBundle applicationIcons() {
    wxIconBundle icons;
    for (const auto &image : applicationIconImages()) {
        wxIcon icon;
        icon.CopyFromBitmap(wxBitmap(image));
        icons.AddIcon(icon);
    }
    return icons;
}

inline wxBitmap applicationIconPixels(int pixels) {
    const auto &images = applicationIconImages();
    if (images.empty())
        return {};
    const auto larger = std::find_if(images.begin(), images.end(), [pixels](const wxImage &image) {
        return image.GetWidth() >= pixels;
    });
    wxImage image = larger != images.end() ? *larger : images.back();
    if (image.GetWidth() != pixels)
        image = image.Scale(pixels, pixels, wxIMAGE_QUALITY_HIGH);
    return wxBitmap(image);
}

inline wxBitmapBundle applicationIconBundle(int points) {
    return wxBitmapBundle::FromBitmaps(applicationIconPixels(points),
                                       applicationIconPixels(points * 2));
}

inline wxBitmapBundle applicationIconDrawing(int points) {
    const auto *svg = reinterpret_cast<const char *>(application_icon_svg);
#ifdef wxHAS_SVG
    return wxBitmapBundle::FromSVG(svg, wxSize(points, points));
#else
    const wxImage image = svgImage(svg, wxSize(points, points));
    if (!image.IsOk())
        return applicationIconBundle(points);
    return wxBitmapBundle::FromBitmaps(wxBitmap(image),
                                       wxBitmap(svgImage(svg, wxSize(2 * points, 2 * points))));
#endif
}
} // namespace dewarper::gui
#endif
