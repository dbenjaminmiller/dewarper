#include "svg_image.hpp"

#ifndef wxHAS_SVG
#include <algorithm>
#include <string>
#include <vector>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#define NANOSVG_IMPLEMENTATION
#define NANOSVG_ALL_COLOR_KEYWORDS
#include "nanosvg.h"
#define NANOSVGRAST_IMPLEMENTATION
#include "nanosvgrast.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace dewarper::gui {
wxImage svgImage(const char *svg, wxSize size) {
    if (!svg || size.x < 1 || size.y < 1)
        return {};
    std::string text(svg);
    NSVGimage *document = nsvgParse(text.data(), "px", 96.f);
    if (!document)
        return {};
    wxImage image;
    if (document->width > 0.f && document->height > 0.f) {
        if (NSVGrasterizer *rasterizer = nsvgCreateRasterizer()) {
            const float scale = std::min(size.x / document->width, size.y / document->height);
            const float x = (size.x - document->width * scale) / 2.f;
            const float y = (size.y - document->height * scale) / 2.f;
            std::vector<unsigned char> pixels(static_cast<std::size_t>(size.x) * size.y * 4);
            nsvgRasterize(rasterizer, document, x, y, scale, pixels.data(), size.x, size.y,
                          size.x * 4);
            nsvgDeleteRasterizer(rasterizer);
            image.Create(size, false);
            image.InitAlpha();
            unsigned char *rgb = image.GetData();
            unsigned char *alpha = image.GetAlpha();
            for (std::size_t i = 0; i < pixels.size() / 4; ++i) {
                rgb[3 * i] = pixels[4 * i];
                rgb[3 * i + 1] = pixels[4 * i + 1];
                rgb[3 * i + 2] = pixels[4 * i + 2];
                alpha[i] = pixels[4 * i + 3];
            }
        }
    }
    nsvgDelete(document);
    return image;
}
} // namespace dewarper::gui
#endif
