function(dewarper_check_models folder)
  file(READ "${PROJECT_SOURCE_DIR}/third_party/models/models.json" manifest)
  string(JSON count LENGTH "${manifest}" models)
  math(EXPR last "${count} - 1")
  set(names)
  set(files)
  set(checked)
  foreach(index RANGE ${last})
    string(JSON name GET "${manifest}" models ${index} name)
    string(JSON bytes GET "${manifest}" models ${index} bytes)
    string(JSON sha256 GET "${manifest}" models ${index} sha256)
    set(file "${folder}/${name}.onnx")
    if(NOT EXISTS "${file}")
      message(FATAL_ERROR "The model ${name} is missing: no ${file}")
    endif()
    file(SIZE "${file}" size)
    file(TIMESTAMP "${file}" time "%Y-%m-%dT%H:%M:%S" UTC)
    set(record "${file}|${size}|${time}|${sha256}")
    if(NOT record IN_LIST DEWARPER_MODELS_CHECKED)
      file(SHA256 "${file}" actual)
      if(NOT size EQUAL bytes OR NOT actual STREQUAL sha256)
        message(FATAL_ERROR "${file} is not the model ${name} that third_party/models/models.json "
          "pins (${bytes} bytes, SHA-256 ${sha256}): ${size} bytes, SHA-256 ${actual}")
      endif()
    endif()
    list(APPEND checked "${record}")
    list(APPEND names "${name}")
    file(COPY "${file}" DESTINATION "${PROJECT_BINARY_DIR}/models"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
    list(APPEND files "${PROJECT_BINARY_DIR}/models/${name}.onnx")
  endforeach()
  set(DEWARPER_MODELS_CHECKED "${checked}" CACHE INTERNAL "The models' files as last checked")
  set(DEWARPER_MODEL_NAMES "${names}" PARENT_SCOPE)
  set(DEWARPER_MODEL_FILES "${files}" PARENT_SCOPE)
endfunction()

function(dewarper_write_embedded_models output)
  set(content [=[#include "model_data.hpp"

#define DEWARPER_MODEL_STRING2(text) #text
#define DEWARPER_MODEL_STRING(text) DEWARPER_MODEL_STRING2(text)
#define DEWARPER_MODEL_LABEL(symbol) DEWARPER_MODEL_STRING(__USER_LABEL_PREFIX__) #symbol
// Read-only data, and back to the code after it.
#if defined(__APPLE__)
#define DEWARPER_MODEL_SECTION ".section __TEXT,__const\n"
#define DEWARPER_MODEL_SECTION_END ".text\n"
#elif defined(_WIN32)
#define DEWARPER_MODEL_SECTION ".section .rdata,\"dr\"\n"
#define DEWARPER_MODEL_SECTION_END ".text\n"
#else
#define DEWARPER_MODEL_SECTION ".pushsection .rodata.dewarper_models,\"a\"\n"
#define DEWARPER_MODEL_SECTION_END ".popsection\n"
#endif
#define DEWARPER_MODEL(symbol, path)                                                               \
    __asm__(DEWARPER_MODEL_SECTION ".p2align 6\n"                                                  \
            ".globl " DEWARPER_MODEL_LABEL(symbol) "\n" DEWARPER_MODEL_LABEL(symbol) ":\n"         \
            ".incbin \"" path "\"\n" DEWARPER_MODEL_SECTION_END);                                  \
    extern "C" const unsigned char symbol[];

]=])
  set(table)
  set(index 0)
  foreach(name file IN ZIP_LISTS DEWARPER_MODEL_NAMES DEWARPER_MODEL_FILES)
    if(file MATCHES "[\"\\\\\n]")
      message(FATAL_ERROR "A model's path cannot hold quotes or backslashes: ${file}")
    endif()
    file(SIZE "${file}" size)
    string(APPEND content "DEWARPER_MODEL(dewarper_model_${index}, \"${file}\")\n")
    string(APPEND table "    {\"${name}\", dewarper_model_${index}, ${size}u},\n")
    math(EXPR index "${index} + 1")
  endforeach()
  string(APPEND content "
namespace {
const dewarper::detail::models::EmbeddedModel models[] = {
${table}};
[[maybe_unused]] const bool registered = (dewarper::detail::models::registerEmbeddedModels(
                             models, sizeof(models) / sizeof(models[0])),
                         true);
} // namespace
")
  set(previous "")
  if(EXISTS "${output}")
    file(READ "${output}" previous)
  endif()
  if(NOT previous STREQUAL content)
    file(WRITE "${output}" "${content}")
  endif()
  set_source_files_properties("${output}" PROPERTIES OBJECT_DEPENDS "${DEWARPER_MODEL_FILES}")
endfunction()
