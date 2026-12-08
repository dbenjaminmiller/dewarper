include_guard(GLOBAL)

set(DEWARPER_UPDATE_FEED_URL "" CACHE STRING
  "The appcast the application updates from, an https URL (empty: no updates)")
set(DEWARPER_UPDATE_PRERELEASE_FEED_URL "" CACHE STRING
  "Windows: the appcast with the pre-releases too, an https URL (macOS's one appcast has both)")
set(DEWARPER_UPDATE_PUBLIC_KEY "" CACHE STRING
  "The public EdDSA key the updates are signed with, in base64 (empty: no updates)")
set(DEWARPER_SPARKLE_FRAMEWORK "" CACHE PATH
  "macOS: Sparkle.framework, embedded in Dewarper.app (packaging/updater_sources.py sparkle)")
option(DEWARPER_WINDOWS_INSTALLED
  "Windows: the installed programs, with their DLLs beside them and WinSparkle (the portable ones have no updater)"
  OFF)
set(DEWARPER_WINSPARKLE_DIR "" CACHE PATH
  "Windows: WinSparkle's release folder (packaging/updater_sources.py winsparkle)")

function(dewarper_https_url name url)
  if(NOT url MATCHES "^https://[A-Za-z0-9.-]+(:[0-9]+)?/[^ \t\"'<>&\\\\]*$")
    message(FATAL_ERROR "${name} must be an https URL: ${url}")
  endif()
endfunction()

function(dewarper_update_settings feed key result)
  string(STRIP "${feed}" feed)
  string(STRIP "${key}" key)
  if(feed STREQUAL "" AND key STREQUAL "")
    set(${result} OFF PARENT_SCOPE)
    return()
  endif()
  if(feed STREQUAL "" OR key STREQUAL "")
    message(FATAL_ERROR "DEWARPER_UPDATE_FEED_URL and DEWARPER_UPDATE_PUBLIC_KEY go together: "
      "set both, or neither for a build without updates")
  endif()
  dewarper_https_url(DEWARPER_UPDATE_FEED_URL "${feed}")
  if(NOT key MATCHES "^[A-Za-z0-9+/]+=?$")
    message(FATAL_ERROR "DEWARPER_UPDATE_PUBLIC_KEY must be the base64 public key "
      "Sparkle's generate_keys prints")
  endif()
  string(LENGTH "${key}" length)
  if(NOT length EQUAL 44)
    message(FATAL_ERROR "DEWARPER_UPDATE_PUBLIC_KEY must be an Ed25519 public key "
      "(44 base64 characters), not ${length} characters")
  endif()
  set(${result} ON PARENT_SCOPE)
endfunction()

function(dewarper_add_updater target)
  dewarper_update_settings("${DEWARPER_UPDATE_FEED_URL}" "${DEWARPER_UPDATE_PUBLIC_KEY}" updates)
  string(STRIP "${DEWARPER_UPDATE_FEED_URL}" feed)
  string(STRIP "${DEWARPER_UPDATE_PUBLIC_KEY}" key)
  set(DEWARPER_SPARKLE_PLIST "" PARENT_SCOPE)
  if(APPLE)
    target_sources(${target} PRIVATE src/gui/updater_macos.mm)
    target_compile_definitions(${target} PRIVATE DEWARPER_UPDATER=1)
    if(NOT DEWARPER_SPARKLE_FRAMEWORK)
      if(updates)
        message(FATAL_ERROR "Updates need DEWARPER_SPARKLE_FRAMEWORK")
      endif()
      message(STATUS "Updates: none (no DEWARPER_SPARKLE_FRAMEWORK)")
      return()
    endif()
    if(NOT EXISTS "${DEWARPER_SPARKLE_FRAMEWORK}/Versions/B/Sparkle")
      message(FATAL_ERROR "No Sparkle 2 framework in ${DEWARPER_SPARKLE_FRAMEWORK}")
    endif()
    get_filename_component(frameworks "${DEWARPER_SPARKLE_FRAMEWORK}" DIRECTORY)
    target_compile_definitions(${target} PRIVATE DEWARPER_SPARKLE=1)
    set_source_files_properties(src/gui/updater_macos.mm PROPERTIES COMPILE_OPTIONS "-F${frameworks}")
    set(embedded "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks/Sparkle.framework")
    set(unshipped)
    foreach(part XPCServices Headers PrivateHeaders Modules)
      list(APPEND unshipped "${embedded}/${part}" "${embedded}/Versions/B/${part}")
    endforeach()
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E rm -rf "${embedded}"
      COMMAND ditto "${DEWARPER_SPARKLE_FRAMEWORK}" "${embedded}"
      COMMAND "${CMAKE_COMMAND}" -E rm -rf ${unshipped}
      COMMAND codesign --force --sign - --timestamp=none "${embedded}/Versions/B/Autoupdate"
      COMMAND codesign --force --sign - --timestamp=none "${embedded}/Versions/B/Updater.app"
      COMMAND codesign --force --sign - --timestamp=none "${embedded}"
      VERBATIM)
    if(updates)
      set(DEWARPER_SPARKLE_PLIST
        "<key>SUFeedURL</key><string>${feed}</string><key>SUPublicEDKey</key><string>${key}</string>"
        PARENT_SCOPE)
      message(STATUS "Updates: Sparkle, from ${feed}")
    else()
      message(STATUS "Updates: Sparkle, not set up (no DEWARPER_UPDATE_FEED_URL and DEWARPER_UPDATE_PUBLIC_KEY)")
    endif()
  elseif(WIN32 AND DEWARPER_WINDOWS_INSTALLED)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|aarch64|arm64)$")
      set(platform ARM64)
    else()
      set(platform x64)
    endif()
    set(library "${DEWARPER_WINSPARKLE_DIR}/${platform}/Release/WinSparkle.lib")
    if(NOT EXISTS "${DEWARPER_WINSPARKLE_DIR}/include/winsparkle.h" OR NOT EXISTS "${library}")
      message(FATAL_ERROR "DEWARPER_WINDOWS_INSTALLED needs WinSparkle's release in DEWARPER_WINSPARKLE_DIR")
    endif()
    target_sources(${target} PRIVATE src/gui/updater_windows.cpp src/gui/update_feeds_windows.cpp)
    target_include_directories(${target} SYSTEM PRIVATE "${DEWARPER_WINSPARKLE_DIR}/include")
    target_link_libraries(${target} PRIVATE "${library}")
    target_compile_definitions(${target} PRIVATE DEWARPER_UPDATER=1
      DEWARPER_UPDATE_VERSION="${DEWARPER_RELEASE_VERSION}")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${DEWARPER_WINSPARKLE_DIR}/${platform}/Release/WinSparkle.dll" "$<TARGET_FILE_DIR:${target}>"
      VERBATIM)
    if(updates)
      string(STRIP "${DEWARPER_UPDATE_PRERELEASE_FEED_URL}" prerelease_feed)
      dewarper_https_url(DEWARPER_UPDATE_PRERELEASE_FEED_URL "${prerelease_feed}")
      set(resources "${CMAKE_CURRENT_BINARY_DIR}/generated/windows/updates.rc")
      string(CONCAT content "FeedURL APPCAST {\"${feed}\"}\n"
        "PrereleaseFeedURL APPCAST {\"${prerelease_feed}\"}\n" "EdDSAPub EDDSA {\"${key}\"}\n")
      file(CONFIGURE OUTPUT "${resources}" CONTENT "${content}")
      target_sources(${target} PRIVATE "${resources}")
      message(STATUS "Updates: WinSparkle, from ${feed}")
    else()
      message(STATUS "Updates: WinSparkle, not set up (no DEWARPER_UPDATE_FEED_URL and DEWARPER_UPDATE_PUBLIC_KEY)")
    endif()
  else()
    message(STATUS "Updates: none in this build")
  endif()
endfunction()
