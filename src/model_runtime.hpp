#pragma once
#include <opencv2/core.hpp>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::detail::models {
std::filesystem::path folder();

class Network {
  public:
    virtual ~Network() = default;
    virtual std::vector<cv::Mat> run(const std::vector<std::pair<std::string, cv::Mat>> &inputs,
                                     const std::vector<std::string> &outputs = {}) = 0;
    virtual void openSessions() {}
};
struct LoadedNetwork {
    std::shared_ptr<Network> network;
    std::string error;
    bool wanted = true;
};
const LoadedNetwork &network(const std::string &name);

cv::Mat imageTensor(const cv::Mat &bgr, cv::Size size, const cv::Scalar &mean,
                    const cv::Scalar &scale, bool swap_rb);
cv::Mat tensorPlane(const cv::Mat &tensor, int plane);
} // namespace dewarper::detail::models
