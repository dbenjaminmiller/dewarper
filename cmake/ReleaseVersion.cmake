set(dewarper_version_file "${CMAKE_CURRENT_LIST_DIR}/../VERSION")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dewarper_version_file}")
file(STRINGS "${dewarper_version_file}" DEWARPER_RELEASE_VERSION LIMIT_COUNT 1)
if(NOT DEWARPER_RELEASE_VERSION MATCHES
    "^([0-9]+\\.[0-9]+\\.[0-9]+)(-(alpha|beta|rc)\\.[0-9]+)?$")
  message(FATAL_ERROR "VERSION must hold a semantic version, MAJOR.MINOR.PATCH such as 1.0.0, "
    "or a pre-release, MAJOR.MINOR.PATCH-(alpha|beta|rc).N such as 1.1.0-beta.1, "
    "not \"${DEWARPER_RELEASE_VERSION}\"")
endif()
set(DEWARPER_NUMERIC_VERSION "${CMAKE_MATCH_1}")
unset(dewarper_version_file)
