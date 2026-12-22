cmake_minimum_required(VERSION 3.20)
foreach(policy CMP0156 CMP0179)
  if(POLICY ${policy})
    cmake_policy(SET ${policy} NEW)
  endif()
endforeach()
project(autodewarp LANGUAGES C CXX)
include(cmake/ReleaseVersion.cmake)

if(WIN32)
  enable_language(RC)
  configure_file(packaging/windows/application.manifest.in
    generated/windows/application.manifest @ONLY)
endif()

include(GNUInstallDirs)
option(DEWARPER_BUILD_GUI "Build the wxWidgets desktop application" ON)
set(DEWARPER_ACKNOWLEDGMENTS_HEADER "" CACHE FILEPATH "Generated notices header for this exact runtime distribution")
option(DEWARPER_STATIC_RUNTIME "Use the static C/C++ runtime on Windows" ON)
set(DEWARPER_WINDOWS_SUBSYSTEM_VERSION "" CACHE STRING
  "MSVC only: PE subsystem version of the executables, e.g. 10.0 for Windows 10")
set(DEWARPER_SANITIZE "" CACHE STRING
  "Clang/GCC sanitizers for this project's own targets, e.g. address,undefined or thread (empty: none)")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC AND DEWARPER_STATIC_RUNTIME)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
add_compile_options($<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_link_options("LINKER:-z,noexecstack")
endif()

if(WIN32 AND NOT DEWARPER_WINDOWS_INSTALLED)
  find_package(OpenEXR CONFIG REQUIRED)
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
if(OpenCV_VERSION VERSION_GREATER_EQUAL 5)
  set(DEWARPER_CAMERA_LIBRARIES opencv_calib opencv_geometry)
else()
  set(DEWARPER_CAMERA_LIBRARIES opencv_calib3d)
endif()
include(cmake/NumericsDependencies.cmake)
dewarper_use_private_numerics()
get_target_property(ceres_target Ceres::ceres ALIASED_TARGET)
if(ceres_target)
  set_property(TARGET ${ceres_target} APPEND PROPERTY INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
    "$<TARGET_PROPERTY:${ceres_target},INTERFACE_INCLUDE_DIRECTORIES>")
  target_compile_options(${ceres_target} PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)
endif()
find_package(nlohmann_json REQUIRED)
find_package(TIFF 4.3 REQUIRED)
find_package(Threads REQUIRED)
find_package(TBB CONFIG REQUIRED COMPONENTS tbb)
find_package(PkgConfig QUIET)
find_package(zstd CONFIG QUIET)
if(TARGET zstd::libzstd_static AND (WIN32 OR NOT TARGET zstd::libzstd_shared))
  set(DEWARPER_ZSTD_TARGET zstd::libzstd_static)
elseif(TARGET zstd::libzstd_shared)
  set(DEWARPER_ZSTD_TARGET zstd::libzstd_shared)
elseif(TARGET zstd::libzstd)
  set(DEWARPER_ZSTD_TARGET zstd::libzstd)
elseif(PkgConfig_FOUND)
  pkg_check_modules(ZSTD REQUIRED IMPORTED_TARGET libzstd)
  set(DEWARPER_ZSTD_TARGET PkgConfig::ZSTD)
else()
  message(FATAL_ERROR "zstd (libzstd) is required")
endif()
if(PkgConfig_FOUND)
  pkg_check_modules(MagickWand QUIET IMPORTED_TARGET MagickWand)
endif()
if(TARGET PkgConfig::MagickWand)
  set(DEWARPER_MAGICK_TARGET PkgConfig::MagickWand)
  if("-fopenmp" IN_LIST MagickWand_CFLAGS_OTHER AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
     AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(REMOVE_ITEM MagickWand_CFLAGS_OTHER -fopenmp)
    get_target_property(magick_options PkgConfig::MagickWand INTERFACE_COMPILE_OPTIONS)
    list(REMOVE_ITEM magick_options -fopenmp)
    set_target_properties(PkgConfig::MagickWand PROPERTIES INTERFACE_COMPILE_OPTIONS "${magick_options}")
  elseif("-fopenmp" IN_LIST MagickWand_CFLAGS_OTHER)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    set(DEWARPER_MAGICK_OPENMP_TARGET OpenMP::OpenMP_CXX)
  endif()
else()
  find_package(ImageMagick REQUIRED COMPONENTS MagickWand MagickCore)
  add_library(dewarper_magick INTERFACE)
  target_include_directories(dewarper_magick INTERFACE ${ImageMagick_INCLUDE_DIRS})
  target_link_libraries(dewarper_magick INTERFACE ${ImageMagick_LIBRARIES})
  set(DEWARPER_MAGICK_TARGET dewarper_magick)
endif()

if(PkgConfig_FOUND)
  pkg_check_modules(Tesseract QUIET IMPORTED_TARGET tesseract)
endif()
if(TARGET PkgConfig::Tesseract)
  set(DEWARPER_TESSERACT_TARGET PkgConfig::Tesseract)
  if(WIN32)
    add_library(dewarper_tesseract_static INTERFACE)
    target_include_directories(dewarper_tesseract_static INTERFACE ${Tesseract_INCLUDE_DIRS})
    target_link_directories(dewarper_tesseract_static INTERFACE ${Tesseract_STATIC_LIBRARY_DIRS})
    target_link_libraries(dewarper_tesseract_static INTERFACE ${Tesseract_STATIC_LIBRARIES})
    set(DEWARPER_TESSERACT_TARGET dewarper_tesseract_static)
  endif()
else()
  find_package(Tesseract CONFIG REQUIRED)
  set(DEWARPER_TESSERACT_TARGET Tesseract::libtesseract)
endif()
set(DEWARPER_ORIENTATION_MODELS)
set(DEWARPER_ORIENTATION_MODEL_SOURCES)
foreach(language eng heb ara chi_tra jpn kor ell rus)
  set(model "${CMAKE_CURRENT_SOURCE_DIR}/resources/ocr/${language}.traineddata")
  set(embedded "${CMAKE_CURRENT_BINARY_DIR}/orientation_model_${language}.cpp")
  add_custom_command(OUTPUT "${embedded}"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${model} -DOUTPUT=${embedded} -DNAME=${language}.traineddata
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedOrientationModel.cmake"
    DEPENDS "${model}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedOrientationModel.cmake"
    VERBATIM)
  list(APPEND DEWARPER_ORIENTATION_MODELS "${model}")
  list(APPEND DEWARPER_ORIENTATION_MODEL_SOURCES "${embedded}")
endforeach()

include(cmake/DawnOnnxRuntime.cmake)
include(cmake/Models.cmake)
include(cmake/Updater.cmake)
option(DEWARPER_GPU "Accelerate rendering on the GPU through WebGPU (requires Dawn)" ON)
option(DEWARPER_ML "Run the automatic crops' models (requires DEWARPER_ML_RUNTIME)" OFF)
set(DEWARPER_ML_RUNTIME "onnxruntime" CACHE STRING
  "The models' runtime: onnxruntime (the programs'), or opencv (OpenCV 5's dnn, for development)")
set_property(CACHE DEWARPER_ML_RUNTIME PROPERTY STRINGS onnxruntime opencv)
set(DEWARPER_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/models")
option(DEWARPER_EMBED_MODELS
  "Compile the models into the programs (the macOS application carries them in its bundle)" ON)
set(DEWARPER_ML_ONNXRUNTIME OFF)
set(DEWARPER_ML_LIBRARIES)
if(DEWARPER_ML AND DEWARPER_ML_RUNTIME STREQUAL "onnxruntime")
  set(DEWARPER_ML_ONNXRUNTIME ON)
elseif(DEWARPER_ML AND DEWARPER_ML_RUNTIME STREQUAL "opencv")
  if(NOT OpenCV_VERSION VERSION_GREATER_EQUAL 5 OR NOT "opencv_dnn" IN_LIST OpenCV_LIB_COMPONENTS)
    message(FATAL_ERROR "DEWARPER_ML_RUNTIME opencv needs OpenCV 5 with its dnn module")
  endif()
  set(DEWARPER_ML_LIBRARIES opencv_dnn)
elseif(DEWARPER_ML)
  message(FATAL_ERROR "DEWARPER_ML_RUNTIME must be onnxruntime or opencv")
endif()
if(DEWARPER_GPU)
  dewarper_find_dawn_onnxruntime("DEWARPER_GPU is on (configure with -DDEWARPER_GPU=OFF to render on the CPU alone)")
elseif(DEWARPER_ML_ONNXRUNTIME)
  dewarper_find_dawn_onnxruntime("DEWARPER_ML is on (configure with -DDEWARPER_ML=OFF to crop without the models)")
endif()
if(DEWARPER_DAWN_ONNXRUNTIME_LAST_LIBRARIES)
  string(APPEND CMAKE_C_STANDARD_LIBRARIES " ${DEWARPER_DAWN_ONNXRUNTIME_LAST_LIBRARIES}")
  string(APPEND CMAKE_CXX_STANDARD_LIBRARIES " ${DEWARPER_DAWN_ONNXRUNTIME_LAST_LIBRARIES}")
endif()
if(DEWARPER_GPU)
  if(DEWARPER_DAWN_ONNXRUNTIME_SHARED)
    message(STATUS "GPU acceleration: Dawn in ${DEWARPER_DAWN_ONNXRUNTIME_PREFIX} (dylibs)")
  else()
    message(STATUS "GPU acceleration: Dawn in ${DEWARPER_DAWN_ONNXRUNTIME_PREFIX}")
  endif()
else()
  message(STATUS "GPU acceleration: off (DEWARPER_GPU); the programs render on the CPU alone")
endif()
set(DEWARPER_MODEL_FILES)
if(DEWARPER_ML_ONNXRUNTIME)
  dewarper_check_models("${DEWARPER_MODELS_DIR}")
  dewarper_write_embedded_models("${CMAKE_CURRENT_BINARY_DIR}/models_embedded.cpp")
  message(STATUS "Models: ONNX Runtime ${DEWARPER_DAWN_ONNXRUNTIME_ISOLATION} "
    "(embedded: ${DEWARPER_EMBED_MODELS})")
elseif(DEWARPER_ML)
  message(STATUS "Models: OpenCV's dnn, for development")
else()
  message(STATUS "Models: off (DEWARPER_ML); the crops are the engines' alone")
endif()

set(DEWARPER_CORE_LIBRARY_TYPE "")
if(APPLE OR WIN32)
  set(DEWARPER_CORE_LIBRARY_TYPE STATIC)
endif()
add_library(dewarper_core ${DEWARPER_CORE_LIBRARY_TYPE}
  src/staff_detection.cpp
  src/document_detection.cpp
  src/document_fit.cpp
  src/document_alignment.cpp
  src/staff_alignment.cpp
  src/document_rules.cpp
  src/document_stems.cpp
  src/document_margins.cpp
  src/document_ornaments.cpp
  src/page_regions.cpp
  src/page_folds.cpp
  src/page_fold_edits.cpp
  src/page_boundary.cpp
  src/paper_detection.cpp
  src/paper_marks.cpp
  src/layer_separation.cpp
  src/layer_sides.cpp
  src/leaf_outline.cpp
  src/page_geometry.cpp
  src/flat_page.cpp
  src/numerics.cpp
  src/parallel.cpp
  src/parallel_morphology.cpp
  src/image_io.cpp
  src/orientation.cpp
  src/model_data.cpp
  src/pipeline.cpp
  src/pipeline_output.cpp
  src/pipeline_layer_crop.cpp
  src/document_pixels.cpp
  src/render_cache.cpp src/cache_digest.cpp src/layer_crop.cpp src/layer_marks.cpp
  src/staff_redraw.cpp src/layer_stamps.cpp
  src/model_tensors.cpp src/crop_models.cpp src/crop_evidence.cpp src/crop_arbiter.cpp
  src/content_occlusion.cpp
  src/project_batch.cpp
  src/rendering.cpp
  src/gpu_choice.cpp
  src/gpu_render.cpp
  src/gpu_analysis.cpp
  src/paper_synthesis.cpp
  src/manual_edits.cpp
  src/session.cpp
  src/messages.cpp
  src/message_catalog.cpp)
target_include_directories(dewarper_core PUBLIC include ${OpenCV_INCLUDE_DIRS})
add_library(dewarper_core_math OBJECT third_party/core-math/exp.c third_party/core-math/tanh.c)
set_target_properties(dewarper_core_math PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_compile_options(dewarper_core_math PRIVATE
  $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
target_sources(dewarper_core PRIVATE $<TARGET_OBJECTS:dewarper_core_math>)
include(cmake/Translations.cmake)
if(APPLE)
  target_link_libraries(dewarper_core PUBLIC "-framework CoreFoundation")
endif()
include(cmake/PreviewCacheVersion.cmake)
file(GLOB cache_version_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.wgsl"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/dewarper/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/core-math/*.c")
list(APPEND cache_version_sources "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NumericsDependencies.cmake")
list(SORT cache_version_sources)
set(cache_version_inputs "OpenCV=${OpenCV_VERSION};Ceres=${Ceres_VERSION};Eigen=${Eigen3_VERSION}")
foreach(source IN LISTS cache_version_sources)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(SHA256 "${source}" source_hash)
  file(RELATIVE_PATH source_name "${CMAKE_CURRENT_SOURCE_DIR}" "${source}")
  string(APPEND cache_version_inputs "\n${source_name}:${source_hash}")
endforeach()
string(SHA256 backend_validation_version "${cache_version_inputs}")
string(SHA256 cache_version
  "dewarper-preview-raster-${DEWARPER_PREVIEW_RASTER_EPOCH}-${DEWARPER_RELEASE_VERSION}")
set(preview_legacy_compatible 0)
if(DEWARPER_PREVIEW_RASTER_EPOCH EQUAL 1)
  set(preview_legacy_compatible 1)
endif()
set_property(SOURCE src/render_cache.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  DEWARPER_RENDER_CACHE_VERSION="${cache_version}"
  DEWARPER_BACKEND_VALIDATION_VERSION="${backend_validation_version}"
  DEWARPER_PREVIEW_LEGACY_COMPATIBLE=${preview_legacy_compatible})
if(DEWARPER_GPU)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gpu_shader.cpp"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_render.wgsl
      -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/gpu_shader.cpp
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_render.wgsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake"
    VERBATIM)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gpu_analysis_shader.cpp"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_analysis.wgsl
      -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/gpu_analysis_shader.cpp
      -DFUNCTION=gpuAnalysisShaderSource
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_analysis.wgsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake"
    VERBATIM)
  target_sources(dewarper_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gpu_shader.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/gpu_analysis_shader.cpp")
  target_compile_definitions(dewarper_core PRIVATE DEWARPER_GPU=1)
  add_library(dewarper_dawn OBJECT src/gpu_dawn.cpp)
  set_target_properties(dewarper_dawn PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_include_directories(dewarper_dawn SYSTEM PRIVATE ${DEWARPER_DAWN_ONNXRUNTIME_INCLUDE_DIRS})
  if(DEWARPER_DAWN_ONNXRUNTIME_SHARED)
    target_compile_definitions(dewarper_dawn PRIVATE DEWARPER_DAWN_SHARED=1)
  endif()
  target_sources(dewarper_core PRIVATE $<TARGET_OBJECTS:dewarper_dawn>)
endif()
if(DEWARPER_ML_ONNXRUNTIME)
  target_sources(dewarper_core PRIVATE src/model_runtime_ort.cpp)
  set_property(SOURCE src/model_runtime_ort.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    DEWARPER_ML=1 DEWARPER_MODELS_DIR="${DEWARPER_MODELS_DIR}")
elseif(DEWARPER_ML)
  target_sources(dewarper_core PRIVATE src/model_runtime_opencv.cpp)
  set_property(SOURCE src/model_runtime_opencv.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    DEWARPER_ML=1 DEWARPER_MODELS_DIR="${DEWARPER_MODELS_DIR}")
else()
  target_sources(dewarper_core PRIVATE src/model_runtime_none.cpp)
endif()
if(DEWARPER_GPU OR DEWARPER_ML_ONNXRUNTIME)
  target_include_directories(dewarper_core SYSTEM PRIVATE ${DEWARPER_DAWN_ONNXRUNTIME_INCLUDE_DIRS})
  target_link_libraries(dewarper_core PUBLIC ${DEWARPER_DAWN_ONNXRUNTIME_LIBRARIES})
endif()
if(WIN32)
  target_compile_definitions(dewarper_core PUBLIC UNICODE _UNICODE)
endif()
target_link_libraries(dewarper_core PUBLIC
  ${OpenCV_LIBS} ${DEWARPER_CAMERA_LIBRARIES} ${DEWARPER_ML_LIBRARIES}
  Ceres::ceres Eigen3::Eigen nlohmann_json::nlohmann_json TIFF::TIFF
  ${DEWARPER_ZSTD_TARGET}
  ${DEWARPER_MAGICK_TARGET} ${DEWARPER_MAGICK_OPENMP_TARGET} Threads::Threads
  ${DEWARPER_TESSERACT_TARGET} TBB::tbb)
if(MSVC)
  target_compile_options(dewarper_core PRIVATE /W4 /permissive- /utf-8)
else()
  target_compile_options(dewarper_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(dewarper_preview_cache STATIC EXCLUDE_FROM_ALL src/gui/preview_disk_store.cpp)
target_link_libraries(dewarper_preview_cache PUBLIC dewarper_core)
if(WIN32)
  target_link_libraries(dewarper_preview_cache PUBLIC shell32)
endif()

target_compile_definitions(dewarper_core PRIVATE
  DEWARPER_RELEASE_VERSION="${DEWARPER_RELEASE_VERSION}")
if(UNIX AND NOT APPLE)
  file(RELATIVE_PATH data_from_programs
    "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/dewarper")
  set_source_files_properties(src/image_io.cpp PROPERTIES
    COMPILE_DEFINITIONS DEWARPER_DATA_FROM_PROGRAMS="${data_from_programs}")
endif()

set_property(SOURCE src/orientation.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  DEWARPER_ORIENTATION_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/resources/ocr")
add_library(dewarper_orientation_models OBJECT EXCLUDE_FROM_ALL
  ${DEWARPER_ORIENTATION_MODEL_SOURCES})
target_include_directories(dewarper_orientation_models PRIVATE src)
set(DEWARPER_CARRIED_MODELS ${DEWARPER_ORIENTATION_MODELS})
set(DEWARPER_EMBEDDED_MODELS $<TARGET_OBJECTS:dewarper_orientation_models>)
if(DEWARPER_ML_ONNXRUNTIME AND DEWARPER_MODEL_FILES)
  add_library(dewarper_models OBJECT EXCLUDE_FROM_ALL
    "${CMAKE_CURRENT_BINARY_DIR}/models_embedded.cpp")
  target_include_directories(dewarper_models PRIVATE src)
  list(APPEND DEWARPER_CARRIED_MODELS ${DEWARPER_MODEL_FILES})
  list(APPEND DEWARPER_EMBEDDED_MODELS $<TARGET_OBJECTS:dewarper_models>)
endif()
function(dewarper_carry_models target)
  cmake_parse_arguments(carry "ALWAYS" "" "" ${ARGN})
  get_target_property(bundle ${target} MACOSX_BUNDLE)
  if(APPLE AND bundle)
    set_source_files_properties(${DEWARPER_CARRIED_MODELS} PROPERTIES
      MACOSX_PACKAGE_LOCATION Resources/models)
    target_sources(${target} PRIVATE ${DEWARPER_CARRIED_MODELS})
  elseif(DEWARPER_EMBED_MODELS OR carry_ALWAYS)
    target_sources(${target} PRIVATE ${DEWARPER_EMBEDDED_MODELS})
  endif()
endfunction()

if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  return()
endif()

add_executable(autodewarp src/main.cpp src/cli_options.cpp)
add_executable(autodewarp-batch src/batch_main.cpp src/cli_options.cpp)
foreach(program autodewarp autodewarp-batch)
  target_link_libraries(${program} PRIVATE dewarper_core)
  if(DEWARPER_ACKNOWLEDGMENTS_HEADER)
    target_compile_definitions(${program} PRIVATE
      DEWARPER_ACKNOWLEDGMENTS_HEADER="${DEWARPER_ACKNOWLEDGMENTS_HEADER}")
  endif()
  if(WIN32)
    if(MINGW)
      target_link_options(${program} PRIVATE -municode)
    endif()
    dewarper_windows_resources(${program} ${program})
    if(MSVC)
      target_link_options(${program} PRIVATE /MANIFEST:NO)
      if(DEWARPER_WINDOWS_SUBSYSTEM_VERSION)
        target_link_options(${program} PRIVATE
          "/SUBSYSTEM:CONSOLE,${DEWARPER_WINDOWS_SUBSYSTEM_VERSION}")
      endif()
    endif()
  endif()
endforeach()
install(TARGETS autodewarp autodewarp-batch RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(UNIX AND NOT APPLE)
  set(DEWARPER_MAGICK_POLICY packaging/linux/imagemagick/policy.xml)
  file(GENERATE OUTPUT "$<TARGET_FILE_DIR:autodewarp>/resources/ImageMagick/config/policy.xml"
    INPUT ${DEWARPER_MAGICK_POLICY})
  install(FILES ${DEWARPER_MAGICK_POLICY}
    DESTINATION "${CMAKE_INSTALL_DATADIR}/dewarper/ImageMagick/config")
endif()
dewarper_carry_models(autodewarp)
dewarper_carry_models(autodewarp-batch)
if(UNIX AND NOT APPLE AND NOT DEWARPER_EMBED_MODELS)
  install(FILES ${DEWARPER_CARRIED_MODELS} DESTINATION "${CMAKE_INSTALL_DATADIR}/dewarper/models")
endif()

if(DEWARPER_BUILD_GUI)
  if(UNIX AND NOT APPLE)
    set(wx_ipc net)
  endif()
  find_package(wxWidgets REQUIRED COMPONENTS ${wx_ipc} core base)
  if(wxWidgets_VERSION_STRING AND wxWidgets_VERSION_STRING VERSION_LESS 3.1)
    find_package(wxWidgets REQUIRED COMPONENTS ${wx_ipc} adv core base)
  endif()
  if(UNIX AND NOT APPLE)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES ${wxWidgets_INCLUDE_DIRS})
    foreach(definition IN LISTS wxWidgets_DEFINITIONS)
      list(APPEND CMAKE_REQUIRED_DEFINITIONS "-D${definition}")
    endforeach()
    string(REPLACE ";" " " CMAKE_REQUIRED_FLAGS "${wxWidgets_CXX_FLAGS}")
    set(CMAKE_REQUIRED_QUIET ON)
    unset(DEWARPER_WXWIDGETS_GTK3 CACHE)
    check_cxx_source_compiles([=[
#include <wx/defs.h>
#if !defined(__WXGTK__) || !defined(__WXGTK3__) || defined(__WXGTK4__)
#error "wxWidgets is not the GTK 3 port"
#endif
int main() { return 0; }
]=] DEWARPER_WXWIDGETS_GTK3)
    cmake_pop_check_state()
    if(NOT DEWARPER_WXWIDGETS_GTK3)
      message(FATAL_ERROR
        "The Linux GUI requires wxWidgets built for GTK 3 (wxGTK3), but the "
        "wxWidgets found (${wxWidgets_CONFIG_EXECUTABLE}; include directories: "
        "${wxWidgets_INCLUDE_DIRS}) is not the GTK 3 port. Install the GTK 3 "
        "development package (for example libwxgtk3.2-dev or "
        "libwxgtk3.0-gtk3-dev, or wxGTK-devel on Fedora), build wxWidgets with "
        "-DwxBUILD_TOOLKIT=gtk3 or --with-gtk=3, or select the GTK 3 build with "
        "-DwxWidgets_CONFIG_EXECUTABLE=... or -DwxWidgets_CONFIG_OPTIONS=--toolkit=gtk3. "
        "Use -DDEWARPER_BUILD_GUI=OFF for a CLI-only build.")
    endif()
  endif()
  include(${wxWidgets_USE_FILE})
  string(REGEX REPLACE "(^| )-lpthread( |$)" " " CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  add_executable(Dewarper WIN32 MACOSX_BUNDLE src/gui/dewarper_app.cpp src/gui/image_canvas.cpp
    src/gui/number_field.cpp src/gui/accessible_items.cpp src/gui/canvas_accessibility.cpp
    src/gui/translations.cpp)
  target_sources(Dewarper PRIVATE src/gui/about_window.cpp src/gui/app_menus.cpp
    src/gui/app_previews.cpp src/gui/app_project.cpp src/gui/app_text.cpp src/gui/app_widgets.cpp
    src/gui/check_tree.cpp
    src/gui/editor_corrections.cpp src/gui/editor_crop.cpp src/gui/editor_export.cpp
    src/gui/editor_frame.cpp src/gui/editor_images.cpp src/gui/editor_menus.cpp
    src/gui/editor_previews.cpp src/gui/editor_project.cpp src/gui/editor_settings.cpp
    src/gui/editor_tasks.cpp src/gui/editor_warnings.cpp src/gui/preferences_window.cpp
    src/gui/project_document.cpp src/gui/welcome_window.cpp)
  dewarper_embed_wx_catalogs(Dewarper)
  dewarper_add_updater(Dewarper)
  include(cmake/Help.cmake)
  dewarper_add_help(Dewarper)
  if(APPLE)
    enable_language(OBJCXX)
    target_sources(Dewarper PRIVATE src/gui/macos_window.mm src/gui/number_field_macos.mm
      src/gui/accessible_items_macos.mm src/gui/check_tree_macos.mm)
    set_target_properties(Dewarper PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    target_link_libraries(Dewarper PRIVATE "-framework UserNotifications"
      "-framework UniformTypeIdentifiers")
    set(DEWARPER_ICON_FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/macos/Assets.car"
                            "${CMAKE_CURRENT_SOURCE_DIR}/packaging/macos/Dewarper.icns")
    target_sources(Dewarper PRIVATE ${DEWARPER_ICON_FILES})
    set_source_files_properties(${DEWARPER_ICON_FILES} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    include(cmake/BuildNumber.cmake)
    dewarper_build_number(build_number)
    set_target_properties(Dewarper PROPERTIES MACOSX_BUNDLE_ICON_FILE Dewarper.icns
      MACOSX_BUNDLE_BUNDLE_VERSION "${build_number}")
    dewarper_bundle_strings(Dewarper)
    add_custom_command(TARGET Dewarper POST_BUILD
      COMMAND codesign --force --sign - --timestamp=none "$<TARGET_BUNDLE_DIR:Dewarper>"
      COMMAND "${CMAKE_COMMAND}" -E touch "$<TARGET_BUNDLE_DIR:Dewarper>"
      VERBATIM)
  else()
    set_target_properties(Dewarper PROPERTIES OUTPUT_NAME "dewarper")
    set(icon_arrays "")
    set(icon_table "")
    foreach(size 16 24 32 48 64 128 256)
      set(icon "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/icons/${size}x${size}/apps/org.dbmiller.dewarper.png")
      file(READ "${icon}" icon_hex HEX)
      string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," icon_hex "${icon_hex}")
      string(APPEND icon_arrays "inline const unsigned char application_icon_${size}[] = {${icon_hex}};\n")
      string(APPEND icon_table "    {application_icon_${size}, sizeof application_icon_${size}},\n")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${icon}")
    endforeach()
    set(icon "${CMAKE_CURRENT_SOURCE_DIR}/packaging/icons/dewarper.svg")
    file(READ "${icon}" icon_hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," icon_hex "${icon_hex}")
    string(APPEND icon_arrays "inline const unsigned char application_icon_svg[] = {${icon_hex}0x00};\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${icon}")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/application_icons.hpp"
      CONTENT "#pragma once\n#include <cstddef>\n\n${icon_arrays}\nstruct ApplicationIconData {\n    const unsigned char *png;\n    std::size_t size;\n};\ninline const ApplicationIconData application_icons[] = {\n${icon_table}};\n"
      @ONLY)
    target_include_directories(Dewarper PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_sources(Dewarper PRIVATE src/gui/svg_image.cpp)
    target_include_directories(Dewarper PRIVATE third_party/nanosvg)
  endif()
  if(NOT APPLE)
    target_sources(Dewarper PRIVATE src/gui/single_instance.cpp)
  endif()
  if(WIN32)
    target_sources(Dewarper PRIVATE src/gui/desktop_integration_windows.cpp)
    dewarper_windows_resources(Dewarper dewarper)
  elseif(NOT APPLE)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(DEWARPER_GIO REQUIRED IMPORTED_TARGET gio-2.0)
    target_sources(Dewarper PRIVATE src/gui/desktop_integration_linux.cpp src/gui/accessible_items_gtk.cpp)
    target_link_libraries(Dewarper PRIVATE PkgConfig::DEWARPER_GIO)
  endif()
  if(MSVC)
    target_compile_options(Dewarper PRIVATE /utf-8)
    target_link_options(Dewarper PRIVATE /MANIFEST:NO)
    if(DEWARPER_WINDOWS_SUBSYSTEM_VERSION)
      target_link_options(Dewarper PRIVATE
        "/SUBSYSTEM:WINDOWS,${DEWARPER_WINDOWS_SUBSYSTEM_VERSION}")
    endif()
  endif()
  target_link_libraries(Dewarper PRIVATE dewarper_preview_cache ${wxWidgets_LIBRARIES})
  if(UNIX AND NOT APPLE AND PkgConfig_FOUND)
    pkg_check_modules(GTK3 REQUIRED IMPORTED_TARGET gtk+-3.0)
    if(TARGET PkgConfig::GTK3)
      target_link_libraries(Dewarper PRIVATE PkgConfig::GTK3)
      target_compile_definitions(Dewarper PRIVATE DEWARPER_GDK_CURSORS)
    endif()
  endif()
  if(DEWARPER_ACKNOWLEDGMENTS_HEADER)
    target_compile_definitions(Dewarper PRIVATE
      DEWARPER_ACKNOWLEDGMENTS_HEADER="${DEWARPER_ACKNOWLEDGMENTS_HEADER}")
  endif()
  set_target_properties(Dewarper PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/packaging/macos/Info.plist.in"
    MACOSX_BUNDLE_BUNDLE_NAME "Dewarper"
    MACOSX_BUNDLE_GUI_IDENTIFIER "org.dbmiller.dewarper"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "${DEWARPER_NUMERIC_VERSION}")
  install(TARGETS Dewarper
    BUNDLE DESTINATION .
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  dewarper_carry_models(Dewarper)
endif()

include(CTest)

if(BUILD_TESTING AND IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  function(dewarper_add_check target source)
    cmake_parse_arguments(check "SCRATCH" "TEST" "" ${ARGN})
    add_executable(${target} ${source} tests/check_scheduler.cpp)
    target_link_libraries(${target} PRIVATE dewarper_core)
    if(check_TEST)
      set(arguments "")
      if(check_SCRATCH)
        set(arguments "${CMAKE_CURRENT_BINARY_DIR}/checks/${check_TEST}")
      endif()
      add_test(NAME ${check_TEST} COMMAND ${target} ${arguments})
    endif()
  endfunction()
  dewarper_add_check(dewarper-io-safety-check tests/native_io_safety.cpp
    TEST io-safety SCRATCH)
  if(APPLE)
    add_library(dewarper-exfat-like-volume SHARED tests/exfat_like_volume.cpp)
    dewarper_add_check(dewarper-publication-check tests/native_publication.cpp
      TEST publication SCRATCH)
    add_dependencies(dewarper-publication-check dewarper-exfat-like-volume)
    set_tests_properties(publication PROPERTIES SKIP_RETURN_CODE 77
      ENVIRONMENT "DYLD_INSERT_LIBRARIES=$<TARGET_FILE:dewarper-exfat-like-volume>")
  endif()
  dewarper_add_check(dewarper-damaged-inputs-check tests/native_damaged_inputs.cpp
    TEST damaged-inputs SCRATCH)
  dewarper_add_check(dewarper-gui-export-check tests/native_gui_export.cpp
    TEST gui-export-policy SCRATCH)
  dewarper_add_check(dewarper-reveal-files-check tests/native_reveal_files.cpp
    TEST reveal-files SCRATCH)
  dewarper_add_check(dewarper-i18n-check tests/native_i18n.cpp TEST i18n SCRATCH)
  if(Python3_Interpreter_FOUND)
    add_test(NAME i18n-strings
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_i18n.py")
    set_tests_properties(i18n-strings PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/format.sh")
    add_test(NAME format COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/format.sh" --check)
    set_tests_properties(format PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  dewarper_add_check(dewarper-staff-check tests/native_staff_detection.cpp TEST staff-detection)
  dewarper_add_check(dewarper-page-regions-check tests/native_page_regions.cpp TEST page-regions)
  dewarper_add_check(dewarper-orientation-check tests/native_orientation.cpp TEST orientation)
  target_sources(dewarper-orientation-check PRIVATE $<TARGET_OBJECTS:dewarper_orientation_models>)
  dewarper_add_check(dewarper-document-alignment-check tests/native_document_alignment.cpp
    TEST document-alignment)
  dewarper_add_check(dewarper-document-margins-check tests/native_document_margins.cpp
    TEST document-margins)
  dewarper_add_check(dewarper-document-ornaments-check tests/native_document_ornaments.cpp
    TEST document-ornaments)
  dewarper_add_check(dewarper-document-rules-check tests/native_document_rules.cpp
    TEST document-rules)
  dewarper_add_check(dewarper-document-stems-check tests/native_document_stems.cpp
    TEST document-stems)
  dewarper_add_check(dewarper-fit-math-check tests/consistent_fit_math.cpp TEST fit-math)
  dewarper_add_check(dewarper-fit-consistency-check tests/native_fit_consistency.cpp)
  add_test(NAME fit-consistency COMMAND dewarper-fit-consistency-check
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/fit-consistency.json")
  dewarper_add_check(dewarper-staff-arithmetic-check tests/native_staff_arithmetic.cpp
    TEST staff-arithmetic)
  dewarper_add_check(dewarper-document-probe tests/native_document_probe.cpp)
  dewarper_add_check(dewarper-fold-probe tests/native_fold_probe.cpp)
  dewarper_add_check(dewarper-document-support-check tests/native_document_support.cpp
    TEST document-support SCRATCH)
  dewarper_add_check(native-geometry-probe tests/native_geometry_probe.cpp)
  dewarper_add_check(dewarper-page-geometry-check tests/native_page_geometry.cpp TEST page-geometry)
  dewarper_add_check(dewarper-crop-check tests/native_cropping.cpp TEST cropping)
  dewarper_add_check(dewarper-long-rules-check tests/native_long_rules.cpp TEST long-rules)
  dewarper_add_check(dewarper-parallel-morphology-check tests/native_parallel_morphology.cpp
    TEST parallel-morphology)
  dewarper_add_check(interior-crop-check tests/native_interior_crop.cpp TEST interior-crop)
  dewarper_add_check(dewarper-page-support-check tests/native_page_support.cpp TEST page-support)
  dewarper_add_check(dewarper-shadow-support-check tests/native_shadow_support.cpp TEST shadow-support)
  dewarper_add_check(dewarper-layer-content-check tests/native_layer_content.cpp TEST layer-content)
  target_compile_definitions(dewarper-layer-content-check PRIVATE
    DEWARPER_LAYER_CONTENT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/faint-standalone-print.png")
  dewarper_add_check(dewarper-content-occlusion-check tests/native_content_occlusion.cpp TEST content-occlusion)
  dewarper_add_check(dewarper-interior-sampling-check tests/native_interior_sampling.cpp TEST interior-sampling)
  dewarper_add_check(native-crop-corpus tests/native_crop_corpus.cpp)
  dewarper_add_check(native-model-parity tests/native_model_parity.cpp)
  dewarper_add_check(dewarper-crop-evidence-check tests/native_crop_evidence.cpp TEST crop-evidence)
  dewarper_add_check(dewarper-cache-memory-check tests/native_cache_memory.cpp TEST cache-memory)
  dewarper_add_check(dewarper-initialization-check tests/native_initialization.cpp TEST initialization)
  dewarper_add_check(dewarper-notification-queue-check tests/native_notification_queue.cpp
    TEST notification-queue)
  dewarper_add_check(dewarper-preview-cache-check tests/native_preview_cache.cpp TEST preview-cache)
  dewarper_add_check(dewarper-preview-context-check tests/native_preview_context.cpp
    TEST preview-context SCRATCH)
  target_compile_definitions(dewarper-preview-context-check PRIVATE
    DEWARPER_PREVIEW_RASTER_EPOCH=${DEWARPER_PREVIEW_RASTER_EPOCH})
  target_link_libraries(dewarper-preview-cache-check PRIVATE dewarper_preview_cache)
  target_link_libraries(dewarper-preview-context-check PRIVATE dewarper_preview_cache)
  dewarper_add_check(dewarper-source-changes-check tests/native_source_changes.cpp
    TEST source-changes SCRATCH)
  target_link_libraries(dewarper-source-changes-check PRIVATE dewarper_preview_cache)
  if(WIN32 AND DEWARPER_BUILD_GUI)
    add_executable(dewarper-windows-toast-check tests/native_windows_toasts.cpp)
    target_include_directories(dewarper-windows-toast-check PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(dewarper-windows-toast-check PRIVATE dewarper_core ${wxWidgets_LIBRARIES})
    add_test(NAME windows-toasts COMMAND dewarper-windows-toast-check)
  endif()
  if(WIN32)
    add_executable(dewarper-windows-update-feeds-check tests/native_windows_update_feeds.cpp
      src/gui/update_feeds_windows.cpp tests/native_windows_update_feeds.rc)
    add_test(NAME windows-update-feeds COMMAND dewarper-windows-update-feeds-check)
  endif()
  dewarper_add_check(dewarper-io-efficiency-check tests/native_io_efficiency.cpp TEST io-efficiency SCRATCH)
  dewarper_add_check(dewarper-fit-cancellation-check tests/native_fit_cancellation.cpp TEST fit-cancellation)
  dewarper_add_check(dewarper-fit-preparation-check tests/native_fit_preparation.cpp TEST fit-preparation)
  dewarper_add_check(dewarper-lens-distortion-check tests/native_lens_distortion.cpp TEST lens-distortion)
  dewarper_add_check(native-pipeline-check tests/native_pipeline.cpp TEST pipeline SCRATCH)
  target_compile_definitions(native-pipeline-check PRIVATE
    DEWARPER_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  dewarper_add_check(dewarper-mixed-spreads-check tests/native_mixed_spreads.cpp
    TEST mixed-spreads)
  dewarper_add_check(dewarper-guide-check tests/native_guides.cpp TEST guides SCRATCH)
  dewarper_add_check(dewarper-no-auto-correction-check tests/native_no_auto_correction.cpp
    TEST no-auto-correction SCRATCH)
  dewarper_add_check(dewarper-correction-type-check tests/native_correction_type.cpp
    TEST correction-type SCRATCH)
  dewarper_add_check(dewarper-perspective-extent-check tests/native_perspective_extent.cpp
    TEST perspective-extent SCRATCH)
  set_tests_properties(perspective-extent PROPERTIES TIMEOUT 3600)
  target_compile_definitions(dewarper-perspective-extent-check PRIVATE
    DEWARPER_REAL_IMAGES="${CMAKE_CURRENT_SOURCE_DIR}/tests/real_images.json")
  dewarper_add_check(dewarper-layers-check tests/native_layers.cpp TEST layers SCRATCH)
  dewarper_add_check(dewarper-staff-redraw-check tests/native_staff_redraw.cpp
    TEST staff-redraw SCRATCH)
  dewarper_add_check(dewarper-leaf-outline-check tests/native_leaf_outline.cpp
    TEST leaf-outline SCRATCH)
  set_tests_properties(leaf-outline PROPERTIES TIMEOUT 1800)
  target_compile_definitions(dewarper-leaf-outline-check PRIVATE
    DEWARPER_REAL_IMAGES="${CMAKE_CURRENT_SOURCE_DIR}/tests/real_images.json")
  dewarper_add_check(dewarper-page-folds-check tests/native_page_folds.cpp TEST page-folds SCRATCH)
  dewarper_add_check(dewarper-page-boundary-check tests/native_page_boundary.cpp
    TEST page-boundary SCRATCH)
  dewarper_add_check(dewarper-pixel-check tests/native_pixels.cpp TEST pixels SCRATCH)
  dewarper_add_check(dewarper-region-check tests/native_regions.cpp TEST preview-regions SCRATCH)
  dewarper_add_check(dewarper-reduced-render-check tests/native_reduced_renders.cpp
    TEST reduced-renders)
  dewarper_add_check(dewarper-paper-synthesis-check tests/native_paper_synthesis.cpp
    TEST paper-synthesis SCRATCH)
  target_compile_definitions(dewarper-paper-synthesis-check PRIVATE
    DEWARPER_COVERED_PRINT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/covered-page-print.png")
  dewarper_add_check(dewarper-tiff-writer-check tests/native_tiff_writer.cpp TEST tiff-writer
    SCRATCH)
  dewarper_add_check(dewarper-bilevel-tiff-check tests/native_bilevel_tiff.cpp TEST bilevel-tiff
    SCRATCH)
  dewarper_add_check(dewarper-capture-metadata-check tests/native_capture_metadata.cpp
    TEST capture-metadata SCRATCH)
  dewarper_add_check(dewarper-page-render-check tests/native_page_render.cpp TEST page-render
    SCRATCH)
  if(DEWARPER_GPU)
    dewarper_add_check(dewarper-gpu-mapping-check tests/native_gpu_mapping.cpp TEST gpu-mapping)
    target_include_directories(dewarper-gpu-mapping-check SYSTEM PRIVATE
      ${DEWARPER_DAWN_ONNXRUNTIME_INCLUDE_DIRS})
    target_compile_definitions(dewarper-gpu-mapping-check PRIVATE DEWARPER_GPU=1)
  endif()
  dewarper_add_check(dewarper-gpu-choice-check tests/native_gpu_choice.cpp TEST gpu-choice)
  dewarper_add_check(dewarper-gpu-check tests/native_gpu.cpp TEST gpu)
  set_tests_properties(gpu PROPERTIES SKIP_RETURN_CODE 77)
  if(DEWARPER_GPU)
    target_include_directories(dewarper-gpu-check SYSTEM PRIVATE
      ${DEWARPER_DAWN_ONNXRUNTIME_INCLUDE_DIRS})
    target_compile_definitions(dewarper-gpu-check PRIVATE DEWARPER_GPU=1)
  endif()
  if(DEWARPER_ML_ONNXRUNTIME)
    dewarper_add_check(dewarper-models-check tests/native_models.cpp TEST models)
    set_tests_properties(models PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
    dewarper_carry_models(dewarper-models-check ALWAYS)
    if(DEWARPER_GPU)
      target_include_directories(dewarper-models-check SYSTEM PRIVATE
        ${DEWARPER_DAWN_ONNXRUNTIME_INCLUDE_DIRS})
      target_compile_definitions(dewarper-models-check PRIVATE DEWARPER_GPU=1)
    endif()
  endif()
  if(DEWARPER_GPU)
    dewarper_add_check(dewarper-gpu-switch-check tests/native_gpu_switch.cpp TEST gpu-switch)
    set_tests_properties(gpu-switch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
    target_include_directories(dewarper-gpu-switch-check SYSTEM PRIVATE
      ${DEWARPER_DAWN_ONNXRUNTIME_INCLUDE_DIRS})
    target_compile_definitions(dewarper-gpu-switch-check PRIVATE DEWARPER_GPU=1)
    if(DEWARPER_ML_ONNXRUNTIME)
      dewarper_carry_models(dewarper-gpu-switch-check ALWAYS)
    endif()
  endif()
  dewarper_add_check(dewarper-gpu-analysis-check tests/native_gpu_analysis.cpp TEST gpu-analysis)
  target_compile_definitions(dewarper-gpu-analysis-check PRIVATE
    DEWARPER_REAL_IMAGES="${CMAKE_CURRENT_SOURCE_DIR}/tests/real_images.json")
  set_tests_properties(gpu-analysis PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
  set(default_test_python "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
    set(default_test_python "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
  endif()
  set(DEWARPER_TEST_PYTHON "${default_test_python}" CACHE FILEPATH
    "Python with tests/requirements.txt for the Python checks (empty: they are not registered)")
  if(DEWARPER_TEST_PYTHON)
    add_test(NAME range-temporaries
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_range_temporaries.py")
    add_test(NAME release-snapshot
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_release_snapshot.py")
    add_test(NAME build-scripts
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_build_scripts.py")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_github_export.py")
      add_test(NAME github-export
        COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_github_export.py")
    endif()
    add_test(NAME linux-packages
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_linux_packages.py")
    add_test(NAME help
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_help.py")
    add_test(NAME windows-target
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_windows_target.py")
    add_test(NAME batch-cli
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_batch_cli.py")
    set_tests_properties(batch-cli PROPERTIES
      ENVIRONMENT "DEWARPER_EXECUTABLE=$<TARGET_FILE:autodewarp>;DEWARPER_LANGUAGE=en_US;DEWARPER_ML=$<BOOL:${DEWARPER_ML}>")
    add_test(NAME document-columns
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_document_columns.py"
        --binary $<TARGET_FILE:dewarper-document-probe>
        --output "${CMAKE_CURRENT_BINARY_DIR}/checks/document-columns")
    foreach(check native-cli export-safety corner-extrapolation document-proportions)
      string(REPLACE "-" "_" script "check_${check}.py")
      add_test(NAME ${check}
        COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/${script}")
      set_tests_properties(${check} PROPERTIES
        ENVIRONMENT "DEWARPER_EXECUTABLE=$<TARGET_FILE:autodewarp>")
    endforeach()
    add_test(NAME document-support-probe
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_document_support.py"
        --binary $<TARGET_FILE:dewarper-document-probe>
        --work "${CMAKE_CURRENT_BINARY_DIR}/checks/document-support-probe")
    add_test(NAME text-fallback
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_text_fallback.py"
        --probe $<TARGET_FILE:dewarper-document-probe>
        --output "${CMAKE_CURRENT_BINARY_DIR}/checks/text-fallback")
    foreach(check text-orientation document-layout-cli interrupted-frames-cli)
      string(REPLACE "-" "_" script "check_${check}.py")
      set(command "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/${script}"
        --cli $<TARGET_FILE:autodewarp>)
      add_test(NAME ${check}
        COMMAND ${command} --output "${CMAKE_CURRENT_BINARY_DIR}/checks/${check}")
      add_test(NAME ${check}-real
        COMMAND ${command} --real --output "${CMAKE_CURRENT_BINARY_DIR}/checks/${check}-real")
      set_tests_properties(${check}-real PROPERTIES LABELS "end-to-end;slow" SKIP_RETURN_CODE 77
        TIMEOUT 3600)
    endforeach()
    set_tests_properties(batch-cli document-columns native-cli export-safety corner-extrapolation
      document-proportions document-support-probe text-fallback text-orientation
      document-layout-cli interrupted-frames-cli PROPERTIES LABELS end-to-end)
    add_test(NAME windows-package
      COMMAND "${DEWARPER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_windows_package.py")
  endif()
  if(DEWARPER_BUILD_GUI)
    if(APPLE)
      add_executable(dewarper-accessibility-check tests/native_accessibility_macos.mm
        src/gui/accessible_items_macos.mm)
      target_link_libraries(dewarper-accessibility-check PRIVATE ${wxWidgets_LIBRARIES})
      set_target_properties(dewarper-accessibility-check PROPERTIES
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
      add_test(NAME accessibility COMMAND dewarper-accessibility-check)
      add_executable(dewarper-number-field-check tests/native_number_field_macos.mm
        src/gui/number_field.cpp src/gui/number_field_macos.mm)
      set_target_properties(dewarper-number-field-check PROPERTIES
        OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    else()
      add_executable(dewarper-accessibility-check tests/native_accessibility.cpp
        src/gui/accessible_items.cpp)
      target_link_libraries(dewarper-accessibility-check PRIVATE ${wxWidgets_LIBRARIES})
      if(UNIX)
        target_sources(dewarper-accessibility-check PRIVATE src/gui/accessible_items_gtk.cpp)
        target_link_libraries(dewarper-accessibility-check PRIVATE PkgConfig::GTK3)
      endif()
      add_test(NAME accessibility COMMAND dewarper-accessibility-check)
      add_executable(dewarper-pane-navigation-check tests/native_pane_navigation.cpp)
      target_link_libraries(dewarper-pane-navigation-check PRIVATE ${wxWidgets_LIBRARIES})
      add_test(NAME pane-navigation COMMAND dewarper-pane-navigation-check)
      set_tests_properties(pane-navigation PROPERTIES TIMEOUT 30 RESOURCE_LOCK keyboard-focus)
      add_executable(dewarper-number-field-check tests/native_number_field.cpp
        src/gui/number_field.cpp)
      target_link_libraries(dewarper-number-field-check PRIVATE dewarper_core)
    endif()
    target_link_libraries(dewarper-number-field-check PRIVATE ${wxWidgets_LIBRARIES})
    if(UNIX AND NOT APPLE)
      target_link_libraries(dewarper-number-field-check PRIVATE PkgConfig::GTK3)
    endif()
    add_test(NAME number-field COMMAND dewarper-number-field-check)
    set_tests_properties(number-field PROPERTIES RESOURCE_LOCK keyboard-focus)
    dewarper_add_check(dewarper-background-jobs-check tests/native_background_jobs.cpp
      TEST background-jobs)
    target_link_libraries(dewarper-background-jobs-check PRIVATE ${wxWidgets_LIBRARIES})
    dewarper_add_check(dewarper-scheduling-check tests/native_scheduling.cpp TEST scheduling)
    target_link_libraries(dewarper-scheduling-check PRIVATE ${wxWidgets_LIBRARIES})
    dewarper_add_check(dewarper-gui-state-check tests/native_gui_state.cpp
      TEST gui-state SCRATCH)
    target_link_libraries(dewarper-gui-state-check PRIVATE dewarper_preview_cache ${wxWidgets_LIBRARIES})
    if(UNIX AND NOT APPLE)
      target_link_libraries(dewarper-gui-state-check PRIVATE PkgConfig::GTK3)
    endif()
    dewarper_add_check(dewarper-task-queue-check tests/native_task_queue.cpp TEST task-queue)
    target_link_libraries(dewarper-task-queue-check PRIVATE ${wxWidgets_LIBRARIES})
    dewarper_add_check(dewarper-crop-editor-check tests/native_crop_editor.cpp TEST crop-editor)
    target_link_libraries(dewarper-crop-editor-check PRIVATE ${wxWidgets_LIBRARIES})
    dewarper_add_check(dewarper-zoom-check tests/native_zoom.cpp TEST preview-zoom)
  endif()
endif()

if(DEWARPER_SANITIZE)
  if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "DEWARPER_SANITIZE requires Clang or GCC")
  endif()
  message(STATUS "Sanitizers: ${DEWARPER_SANITIZE}")
  get_property(dewarper_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS dewarper_targets)
    get_target_property(target_type ${target} TYPE)
    if(target_type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY)$")
      target_compile_options(${target} PRIVATE
        "-fsanitize=${DEWARPER_SANITIZE}" -fno-omit-frame-pointer -g)
      target_link_options(${target} PRIVATE "-fsanitize=${DEWARPER_SANITIZE}")
    endif()
  endforeach()
  if(DEWARPER_SANITIZE MATCHES "(^|,)thread(,|$)")
    get_property(dewarper_tests DIRECTORY PROPERTY TESTS)
    foreach(test IN LISTS dewarper_tests)
      get_test_property(${test} TIMEOUT timeout)
      if(NOT timeout)
        set(timeout ${DART_TESTING_TIMEOUT})
      endif()
      math(EXPR timeout "${timeout} * 5")
      set_tests_properties(${test} PROPERTIES TIMEOUT ${timeout})
    endforeach()
  endif()
endif()

if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  enable_language(ASM)
  get_property(dewarper_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS dewarper_targets)
    get_target_property(target_type ${target} TYPE)
    if(target_type STREQUAL "EXECUTABLE")
      target_sources(${target} PRIVATE packaging/windows/load_config.S)
    endif()
  endforeach()
  if(DEWARPER_WINDOWS_INSTALLED)
    set_source_files_properties(packaging/windows/load_config.S PROPERTIES
      COMPILE_DEFINITIONS DEWARPER_DEPENDENT_LOAD_FLAGS=0xA00)
  endif()
endif()

include(cmake/Packaging.cmake OPTIONAL)
