set(DEWARPER_PO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/po")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${DEWARPER_PO_DIR}/LINGUAS")
file(STRINGS "${DEWARPER_PO_DIR}/LINGUAS" linguas_lines)
set(DEWARPER_LANGUAGES "")
foreach(line IN LISTS linguas_lines)
  string(REGEX REPLACE "#.*" "" line "${line}")
  string(REGEX MATCHALL "[^ \t]+" languages "${line}")
  list(APPEND DEWARPER_LANGUAGES ${languages})
endforeach()

find_program(DEWARPER_MSGFMT msgfmt)
find_program(DEWARPER_MSGMERGE msgmerge)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(DEWARPER_LANGUAGES)
  message(STATUS "Message catalogs: ${DEWARPER_LANGUAGES}")
  if(NOT DEWARPER_MSGFMT AND NOT Python3_Interpreter_FOUND)
    message(FATAL_ERROR "Compiling the message catalogs needs msgfmt (gettext) or Python 3")
  endif()
endif()

function(dewarper_compile_catalog source output)
  if(DEWARPER_MSGFMT)
    set(compile "${DEWARPER_MSGFMT}" --check -o "${output}" "${source}")
  else()
    set(compile "${Python3_EXECUTABLE}" "${DEWARPER_PO_DIR}/catalogs.py" compile "${source}" "${output}")
  endif()
  get_filename_component(folder "${output}" DIRECTORY)
  add_custom_command(OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${folder}"
    COMMAND ${compile}
    DEPENDS "${source}" "${DEWARPER_PO_DIR}/catalogs.py"
    VERBATIM)
endfunction()

set(DEWARPER_CATALOG_FILES "")
foreach(language IN LISTS DEWARPER_LANGUAGES)
  set(catalog "${CMAKE_CURRENT_BINARY_DIR}/locale/${language}/LC_MESSAGES/dewarper.mo")
  dewarper_compile_catalog("${DEWARPER_PO_DIR}/${language}.po" "${catalog}")
  list(APPEND DEWARPER_CATALOG_FILES "${catalog}")
endforeach()

function(dewarper_embed_catalogs output symbol namespace include languages files)
  string(REPLACE ";" "|" language_list "${languages}")
  string(REPLACE ";" "|" file_list "${files}")
  add_custom_command(OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${output}" "-DSYMBOL=${symbol}"
      "-DNAMESPACE=${namespace}" "-DINCLUDE=${include}" "-DLANGUAGES=${language_list}"
      "-DFILES=${file_list}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedCatalogs.cmake"
    DEPENDS ${files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedCatalogs.cmake"
      "${DEWARPER_PO_DIR}/LINGUAS"
    VERBATIM)
endfunction()

dewarper_embed_catalogs("${CMAKE_CURRENT_BINARY_DIR}/generated/message_catalogs.cpp"
  embedded_catalogs dewarper::detail "${CMAKE_CURRENT_SOURCE_DIR}/src/message_catalog.hpp"
  "${DEWARPER_LANGUAGES}" "${DEWARPER_CATALOG_FILES}")
target_sources(dewarper_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated/message_catalogs.cpp")

function(dewarper_embed_wx_catalogs target)
  set(languages "")
  set(files "")
  if(DEWARPER_LANGUAGES AND wxWidgets_CONFIG_EXECUTABLE)
    execute_process(COMMAND "${wxWidgets_CONFIG_EXECUTABLE}" --prefix
      OUTPUT_VARIABLE prefix OUTPUT_STRIP_TRAILING_WHITESPACE)
    foreach(language IN LISTS DEWARPER_LANGUAGES)
      set(found "")
      foreach(name wxstd-${wxWidgets_VERSION_MAJOR}.${wxWidgets_VERSION_MINOR}.mo wxstd.mo)
        if(NOT found AND EXISTS "${prefix}/share/locale/${language}/LC_MESSAGES/${name}")
          set(found "${prefix}/share/locale/${language}/LC_MESSAGES/${name}")
        endif()
      endforeach()
      if(found)
        list(APPEND languages "${language}")
        list(APPEND files "${found}")
      else()
        message(WARNING "No wxWidgets catalog for ${language} in ${prefix}/share/locale: "
          "wxWidgets' own text will follow the system's catalogs")
      endif()
    endforeach()
  endif()
  set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/wx_catalogs.cpp")
  dewarper_embed_catalogs("${output}" wx_catalogs dewarper::gui
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gui/translations.hpp" "${languages}" "${files}")
  target_sources(${target} PRIVATE "${output}")
endfunction()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${DEWARPER_PO_DIR}/platform_strings.py" "${DEWARPER_PO_DIR}/catalogs.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/macos/Info.plist.in"
  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/org.dbmiller.dewarper.desktop"
  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/org.dbmiller.dewarper.xml")
foreach(language IN LISTS DEWARPER_LANGUAGES)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${DEWARPER_PO_DIR}/${language}.po")
endforeach()

function(dewarper_write_platform_file)
  if(NOT Python3_Interpreter_FOUND)
    message(FATAL_ERROR "Writing the platform files (po/platform_strings.py ${ARGV0}) needs Python 3")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}" "${DEWARPER_PO_DIR}/platform_strings.py" ${ARGN}
    RESULT_VARIABLE failed)
  if(failed)
    message(FATAL_ERROR "po/platform_strings.py ${ARGN} failed")
  endif()
endfunction()

function(dewarper_windows_resources target program)
  set(folder "${CMAKE_CURRENT_BINARY_DIR}/generated/windows")
  dewarper_write_platform_file(windows-rc ${program} ${DEWARPER_RELEASE_VERSION}
    "${folder}/${program}.rc")
  target_sources(${target} PRIVATE "${folder}/${program}.rc")
  target_include_directories(${target} PRIVATE "${folder}"
    "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows")
  set_source_files_properties("${folder}/${program}.rc" PROPERTIES OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/application.rc;${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/dewarper.ico;${folder}/application.manifest")
endfunction()

set(DEWARPER_BUNDLE_LANGUAGES "")
set(DEWARPER_BUNDLE_LOCALIZATIONS "<string>en</string>")
foreach(language IN LISTS DEWARPER_LANGUAGES)
  if(language STREQUAL "zh_CN")
    set(bundle_language zh-Hans)
  elseif(language STREQUAL "zh_TW")
    set(bundle_language zh-Hant)
  else()
    string(REPLACE "_" "-" bundle_language "${language}")
  endif()
  list(APPEND DEWARPER_BUNDLE_LANGUAGES "${bundle_language}")
  string(APPEND DEWARPER_BUNDLE_LOCALIZATIONS "<string>${bundle_language}</string>")
endforeach()

function(dewarper_bundle_strings target)
  foreach(language bundle_language IN ZIP_LISTS DEWARPER_LANGUAGES DEWARPER_BUNDLE_LANGUAGES)
    set(strings "${CMAKE_CURRENT_BINARY_DIR}/generated/macos/${bundle_language}.lproj/InfoPlist.strings")
    dewarper_write_platform_file(infoplist ${language} "${strings}")
    target_sources(${target} PRIVATE "${strings}")
    set_source_files_properties("${strings}" PROPERTIES
      MACOSX_PACKAGE_LOCATION "Resources/${bundle_language}.lproj")
  endforeach()
endfunction()

if(UNIX AND NOT APPLE AND DEWARPER_BUILD_GUI)
  set(DEWARPER_DESKTOP_FILE "${CMAKE_CURRENT_BINARY_DIR}/generated/linux/org.dbmiller.dewarper.desktop")
  set(DEWARPER_MIME_FILE "${CMAKE_CURRENT_BINARY_DIR}/generated/linux/org.dbmiller.dewarper.xml")
  if(DEWARPER_LANGUAGES)
    dewarper_write_platform_file(desktop "${DEWARPER_DESKTOP_FILE}")
    dewarper_write_platform_file(mime "${DEWARPER_MIME_FILE}")
  else()
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/org.dbmiller.dewarper.desktop"
      "${DEWARPER_DESKTOP_FILE}" COPYONLY)
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/org.dbmiller.dewarper.xml"
      "${DEWARPER_MIME_FILE}" COPYONLY)
  endif()
endif()

if(Python3_Interpreter_FOUND)
  add_custom_target(dewarper-pot
    COMMAND "${Python3_EXECUTABLE}" "${DEWARPER_PO_DIR}/catalogs.py" pot
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Regenerating po/dewarper.pot" VERBATIM)
  add_custom_target(dewarper-update-po
    COMMAND "${Python3_EXECUTABLE}" "${DEWARPER_PO_DIR}/catalogs.py" update
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Merging po/dewarper.pot into the languages' catalogs" VERBATIM)
  set(pseudo_catalog "${CMAKE_CURRENT_BINARY_DIR}/locale/en_XA/LC_MESSAGES/dewarper.mo")
  add_custom_command(OUTPUT "${pseudo_catalog}"
    COMMAND "${Python3_EXECUTABLE}" "${DEWARPER_PO_DIR}/catalogs.py" pseudo
      "${DEWARPER_PO_DIR}/dewarper.pot" "${CMAKE_CURRENT_BINARY_DIR}/po/en_XA.po"
    COMMAND "${Python3_EXECUTABLE}" "${DEWARPER_PO_DIR}/catalogs.py" compile
      "${CMAKE_CURRENT_BINARY_DIR}/po/en_XA.po" "${pseudo_catalog}"
    DEPENDS "${DEWARPER_PO_DIR}/dewarper.pot" "${DEWARPER_PO_DIR}/catalogs.py"
    VERBATIM)
  add_custom_target(dewarper-pseudo-locale DEPENDS "${pseudo_catalog}")
endif()
