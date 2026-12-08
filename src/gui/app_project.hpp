#pragma once

#include "app_namespace.hpp"
#include "editor_history.hpp"
#include "task_queue.hpp"
#include "dewarper/pipeline.hpp"
#include "dewarper/project_batch.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace dewarper::app {
using dewarper::gui::EditorState;

CropSettings currentCrop(const EditorState &state);

CropSettings pendingCrop(const EditorState &state, const PendingImage &image);

engine::ProjectDefaults applicationDefaults();

void initializeProjectDefaults(EditorState &state);

void relocateEditorState(EditorState &state,
                         const std::vector<engine::SourceRelocation> &relocations);

void sortProjectImages(EditorState &state);

bool applyCropByKey(EditorState &state, const std::string &key, const CropSettings &crop);
bool applyExportGeometryByKey(EditorState &state, const std::string &key,
                              const ExportGeometry &geometry);

void restoreCustomCrop(engine::Document &document, std::size_t page,
                       const std::optional<std::array<double, 4>> &bounds);

std::vector<engine::ProjectImage>::iterator findImage(EditorState &state, const SourceKey &source);

int automaticChoice(const std::optional<bool> &flag);

dewarper::gui::Task urgentImportTask(const PendingImage &image);
} // namespace dewarper::app
