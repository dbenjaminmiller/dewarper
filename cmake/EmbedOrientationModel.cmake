file(READ "${INPUT}" model HEX)
string(REGEX REPLACE "(..)" "0x\\1," model "${model}")
file(WRITE "${OUTPUT}" "#include <cstddef>\nnamespace dewarper::detail {\nnamespace { alignas(16) const unsigned char data[] = {${model}}; }\nconst unsigned char* orientationModelData() { return data; }\nstd::size_t orientationModelSize() { return sizeof(data); }\n}\n")
