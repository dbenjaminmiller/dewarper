#include "model_runtime.hpp"

namespace dewarper::detail::models {
std::filesystem::path folder() { return {}; }

const LoadedNetwork &network(const std::string &) {
    static const LoadedNetwork none{nullptr, "this build runs no models (DEWARPER_ML is off)",
                                    false};
    return none;
}
} // namespace dewarper::detail::models
