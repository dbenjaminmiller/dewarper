string(REPLACE "|" ";" LANGUAGES "${LANGUAGES}")
string(REPLACE "|" ";" FILES "${FILES}")
set(table "")
set(arrays "")
list(LENGTH LANGUAGES count)
if(count GREATER 0)
  math(EXPR last "${count} - 1")
  foreach(index RANGE ${last})
    list(GET LANGUAGES ${index} language)
    list(GET FILES ${index} file)
    file(READ "${file}" bytes HEX)
    string(REGEX REPLACE "(..)" "0x\\1," bytes "${bytes}")
    string(APPEND arrays "alignas(4) const unsigned char catalog_${index}[] = {${bytes}};\n")
    string(APPEND table "    {\"${language}\", catalog_${index}, sizeof catalog_${index}},\n")
  endforeach()
endif()
file(WRITE "${OUTPUT}.new"
  "#include \"${INCLUDE}\"\n\n"
  "namespace ${NAMESPACE} {\n"
  "namespace {\n${arrays}} // namespace\n"
  "const EmbeddedCatalog ${SYMBOL}[] = {\n${table}    {nullptr, nullptr, 0},\n};\n"
  "const std::size_t ${SYMBOL}_count = ${count};\n"
  "} // namespace ${NAMESPACE}\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${OUTPUT}.new" "${OUTPUT}")
file(REMOVE "${OUTPUT}.new")
