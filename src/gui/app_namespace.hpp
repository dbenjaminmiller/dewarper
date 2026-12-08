#pragma once

#include "default_settings.hpp"
#include "editor_commands.hpp"
#include "number_field.hpp"
#include "numeric_values.hpp"
#include "translations.hpp"
#include "wx_compat.hpp"
#include "zoom.hpp"
#include "dewarper/project_batch.hpp"

#include <filesystem>

namespace dewarper::app {
namespace fs = std::filesystem;
namespace engine = dewarper;
using ExportDestination = dewarper::gui::ExportDestination;
using dewarper::gui::canonicalNumber;
using dewarper::gui::NumberField;
using dewarper::gui::textChoices;
using dewarper::gui::withShortcut;

using namespace dewarper::gui::command;

using dewarper::gui::dipPixels;
using dewarper::gui::dipSize;
using dewarper::gui::kMaximumZoom;
using dewarper::gui::kMinimumZoom;
using dewarper::gui::kZoomSliderFit;
using dewarper::gui::kZoomSliderPositions;
using dewarper::gui::steppedZoom;
using dewarper::gui::zoomAtSliderPosition;
using dewarper::gui::zoomSliderPosition;

using engine::applyPageCrop;
using engine::cropModeIndex;
using engine::cropModeKey;
using engine::CropSettings;
using engine::draftAnalysis;
using engine::draftRendering;
using engine::ExportGeometry;
using engine::exportGeometry;
using engine::importDefaultsDraft;
using engine::isProjectFile;
using engine::PendingImage;
using engine::projectExportDestination;
using engine::SettingsDraft;
using engine::settingsFromJson;
using engine::SourceKey;
using engine::sourceKey;
} // namespace dewarper::app
