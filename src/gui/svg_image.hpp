#pragma once

#include "wx_compat.hpp"
#include <wx/image.h>

namespace dewarper::gui {
#ifndef wxHAS_SVG
wxImage svgImage(const char *svg, wxSize size);
#endif
} // namespace dewarper::gui
