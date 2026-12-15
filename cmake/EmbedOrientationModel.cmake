file(READ "${INPUT}" model HEX)
string(REGEX REPLACE "(..)" "0x\\1," model "${model}")
file(WRITE "${OUTPUT}" "#include \"model_data.hpp\"\nnamespace {\nalignas(16) const unsigned char data[] = {${model}};\nconst dewarper::detail::models::EmbeddedModel model{\"${NAME}\", data, sizeof(data)};\n[[maybe_unused]] const bool registered =\n    (dewarper::detail::models::registerEmbeddedModels(&model, 1), true);\n}\n")
