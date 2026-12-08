function(dewarper_add_help target)
  if(NOT Python3_Interpreter_FOUND)
    message(FATAL_ERROR "The application's help (packaging/help.py) needs Python 3")
  endif()
  set(script "${CMAKE_CURRENT_SOURCE_DIR}/packaging/help.py")
  set(text "${CMAKE_CURRENT_SOURCE_DIR}/resources/help.md")
  if(APPLE)
    add_custom_command(TARGET ${target} POST_BUILD VERBATIM
      COMMAND "${Python3_EXECUTABLE}" "${script}" macos
        "$<TARGET_BUNDLE_CONTENT_DIR:${target}>/Resources/Dewarper.help")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${script}" "${text}")
    return()
  endif()
  set(folder "${CMAKE_CURRENT_BINARY_DIR}/generated/help")
  if(WIN32)
    find_program(DEWARPER_CHMCMD chmcmd REQUIRED DOC "Free Pascal's help compiler")
    set(output "${folder}/dewarper.chm")
    add_custom_command(OUTPUT "${output}" DEPENDS "${script}" "${text}" VERBATIM
      COMMAND "${Python3_EXECUTABLE}" "${script}" windows "${output}")
    file(CONFIGURE OUTPUT "${folder}/help.rc" CONTENT "HELP CHM \"dewarper.chm\"\n" @ONLY)
    target_sources(${target} PRIVATE "${folder}/help.rc")
    set_source_files_properties("${folder}/help.rc" PROPERTIES OBJECT_DEPENDS "${output}"
      INCLUDE_DIRECTORIES "${folder}")
  else()
    add_custom_command(OUTPUT "${folder}/index.page" DEPENDS "${script}" "${text}" VERBATIM
      COMMAND "${Python3_EXECUTABLE}" "${script}" linux "${folder}")
    target_sources(${target} PRIVATE "${folder}/index.page")
    install(DIRECTORY "${folder}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/help/C/dewarper"
      FILES_MATCHING PATTERN "*.page")
  endif()
endfunction()
