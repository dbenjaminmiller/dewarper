#include "../src/paper_detection.cpp"
#include "../src/page_support.hpp"
#include <chrono>
#include <iostream>

int main() {
    const auto require = [](bool condition, const char *message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    dewarper::SideSearch search;
    search.vertical = search.lower = true;
    search.run_low = 20.;
    search.run_high = 180.;
    search.run_span = 160.;
    dewarper::SideObservations observations;
    for (int i = 0; i < dewarper::SideSearch::runs; ++i) {
        const double y = 20. + 160. * (.025 + .95 * i / 100.);
        observations.mask_edges.emplace_back(y, 50.);
        if (i >= 10 && i <= 90 && (i < 40 || i > 60))
            observations.image_edges.emplace_back(y, 20.);
    }
    dewarper::BoundaryCurve boundary;
    boundary.coefficients = {20., 0., 0.};
    boundary.scale = 1.;
    const auto strips = dewarper::observedShadowStrips(search, observations, boundary, 2.);
    require(!strips.empty(), "Independent side observations must produce restoration strips");
    cv::Mat interior(200, 200, CV_8U, cv::Scalar(0));
    interior(cv::Rect(20, 20, 161, 161)).setTo(255);
    cv::Mat observed = interior.clone();
    observed(cv::Rect(20, 20, 30, 161)).setTo(0);
    observed(cv::Rect(170, 20, 11, 161)).setTo(0);
    auto recovered = observed.clone();
    require(dewarper::restoreObservedShadows(recovered, interior, strips) > 0,
            "A strongly measured shaded edge should retain continuous paper");
    require(recovered.at<unsigned char>(60, 25) == 255,
            "The independently observed shaded side remained cut inward");
    require(recovered.at<unsigned char>(100, 25) == 0,
            "Missing local edge observations were bridged across a genuine "
            "middle notch");
    require(recovered.at<unsigned char>(25, 25) == 0,
            "A corner beyond the observed side run was extrapolated across");
    require(recovered.at<unsigned char>(100, 175) == 0,
            "The opposite unconfirmed side was expanded");
    require(cv::countNonZero(recovered & ~interior) == 0,
            "Recovery escaped the independently observed outline");
    observations.image_edges.clear();
    require(dewarper::observedShadowStrips(search, observations, boundary, 2.).empty(),
            "Mask edges alone cannot justify overriding the observed mask");

    search.run_low = 20.;
    search.run_high = 980.;
    search.run_span = 960.;
    observations = {};
    for (int i = 0; i < dewarper::SideSearch::runs; ++i) {
        const double y = 20. + 960. * (.025 + .95 * i / 100.);
        observations.mask_edges.emplace_back(y, 50.);
        observations.image_edges.emplace_back(y, 20.);
    }
    const auto coarse = dewarper::observedShadowStrips(search, observations, boundary, 2.);
    cv::Mat photograph(1000, 200, CV_8U, cv::Scalar(20));
    photograph(cv::Rect(20, 20, 161, 961)).setTo(90);
    photograph(cv::Rect(50, 20, 131, 961)).setTo(230);
    photograph(cv::Rect(20, 321, 36, 4)).setTo(20);
    cv::Mat complete = cv::Mat::zeros(photograph.size(), CV_8U);
    complete(cv::Rect(20, 20, 161, 961)).setTo(255);
    cv::Mat segmented = complete.clone();
    segmented(cv::Rect(20, 20, 30, 961)).setTo(0);
    segmented(cv::Rect(20, 321, 36, 4)).setTo(0);
    auto coarse_recovery = segmented.clone();
    dewarper::restoreObservedShadows(coarse_recovery, complete, coarse);
    require(coarse_recovery.at<unsigned char>(322, 25) == 255,
            "Sub-ray notch fixture did not exercise the former coarse bridge");
    const dewarper::PageModel identity(cv::Matx33d::eye(), {0., 0., 1.}, 1., {0., 0.}, 0., 0., 1.);
    const auto start = std::chrono::steady_clock::now();
    for (int orientation = 0; orientation < 4; ++orientation) {
        const auto turn = [&](cv::Point2d point) {
            if (orientation == 1)
                return cv::Point2d(photograph.rows - 1 - point.y, point.x);
            if (orientation == 2)
                return cv::Point2d(photograph.cols - 1 - point.x, photograph.rows - 1 - point.y);
            if (orientation == 3)
                return cv::Point2d(point.y, photograph.cols - 1 - point.x);
            return point;
        };
        const auto rotated = [&](const cv::Mat &image) {
            cv::Mat result;
            if (!orientation)
                return image.clone();
            cv::rotate(image, result,
                       orientation == 1   ? cv::ROTATE_90_CLOCKWISE
                       : orientation == 2 ? cv::ROTATE_180
                                          : cv::ROTATE_90_COUNTERCLOCKWISE);
            return result;
        };
        const auto source = rotated(photograph);
        auto corrected = rotated(segmented);
        std::vector<dewarper::Points> supported;
        for (auto strip : coarse) {
            for (auto &point : strip)
                point = turn(point);
            auto measured = dewarper::corroboratedShadowStrips(strip, identity, source, {});
            supported.insert(supported.end(), measured.begin(), measured.end());
        }
        require(dewarper::restoreObservedShadows(corrected, rotated(complete), supported) > 0,
                "Dense edge corroboration rejected the genuine shaded margin");
        for (int y = 321; y < 325; ++y)
            require(corrected.at<unsigned char>(cv::Point(turn({25., double(y)}))) == 0,
                    "Dense edge corroboration bridged a sub-ray missing-paper notch");
        require(corrected.at<unsigned char>(cv::Point(turn({25., 100.}))) == 255,
                "A confirmed intact portion of the shaded edge was not restored");
        require(corrected.at<unsigned char>(cv::Point(turn({25., 25.}))) == 0,
                "Dense support extrapolated into an unmeasured corner");
    }
    cv::Mat uniform(photograph.size(), CV_8U, cv::Scalar(90));
    require(dewarper::corroboratedShadowStrips(coarse.front(), identity, uniform, {}).empty(),
            "Luminance alone restored a margin without an independently measured "
            "edge");
    int polls = 0;
    bool cancelled = false;
    try {
        dewarper::corroboratedShadowStrips(coarse.front(), identity, photograph, [&] {
            if (++polls == 3)
                throw std::runtime_error("cancel shadow support");
        });
    } catch (const std::runtime_error &error) {
        cancelled = std::string(error.what()) == "cancel shadow support";
    }
    require(cancelled && polls == 3, "Dense shadow support swallowed or delayed cancellation");
    std::cout << "Four 1000-pixel shadow-side checks: "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count()
              << " ms\n";
    auto silhouette_model = identity;
    silhouette_model.music_bounds = {70., 90., 130., 150.};
    cv::Mat silhouette = cv::Mat::zeros(240, 200, CV_8U);
    silhouette(cv::Rect(40, 40, 120, 160)).setTo(255);
    cv::Mat material(240, 200, CV_8U, cv::Scalar(40));
    material.setTo(220, silhouette);
    const auto measured_start = std::chrono::steady_clock::now();
    const auto measured = dewarper::measureSilhouetteSides(material, silhouette, silhouette_model);
    for (const char *side : {"left", "top", "right", "bottom"})
        require(dewarper::detail::hasObservedSilhouetteSide(
                    {{"silhouette_side_evidence", measured}}, side),
                "Observed silhouette material edge was not corroborated");
    cv::Mat large_mask(2400, 2000, CV_8U, cv::Scalar(0));
    large_mask(cv::Rect(403, 407, 1191, 1587)).setTo(255);
    cv::Mat large_material(large_mask.size(), CV_8U, cv::Scalar(40));
    large_material.setTo(220, large_mask);
    auto large_model = identity;
    large_model.music_bounds = {700., 900., 1300., 1500.};
    const auto large_edges =
        dewarper::measureSilhouetteSides(large_material, large_mask, large_model);
    for (const char *side : {"left", "top", "right", "bottom"})
        require(dewarper::detail::hasObservedSilhouetteSide(
                    {{"silhouette_side_evidence", large_edges}}, side),
                "Coarse mask-ray spacing missed a large image's real material edge");
    const auto no_edge = dewarper::measureSilhouetteSides(
        cv::Mat(material.size(), CV_8U, cv::Scalar(220)), silhouette, silhouette_model);
    for (const char *side : {"left", "top", "right", "bottom"})
        require(!dewarper::detail::hasObservedSilhouetteSide(
                    {{"silhouette_side_evidence", no_edge}}, side),
                "A segmentation boundary with no photographed edge was accepted");
    auto ridge = cv::Mat(material.size(), CV_8U, cv::Scalar(220));
    ridge.row(40).setTo(20);
    const auto ridge_only = dewarper::measureSilhouetteSides(ridge, silhouette, silhouette_model);
    require(!dewarper::detail::hasObservedSilhouetteSide({{"silhouette_side_evidence", ridge_only}},
                                                         "top"),
            "A dark line on unchanged material was accepted as a silhouette edge");
    auto partial = cv::Mat(material.size(), CV_8U, cv::Scalar(220));
    partial(cv::Rect(70, 20, 15, 20)).setTo(40);
    const auto short_edge = dewarper::measureSilhouetteSides(partial, silhouette, silhouette_model);
    require(!dewarper::detail::hasObservedSilhouetteSide({{"silhouette_side_evidence", short_edge}},
                                                         "top"),
            "A short material segment justified an entire silhouette side");
    auto notched_mask = silhouette.clone(), notched_image = material.clone();
    notched_mask(cv::Rect(95, 40, 4, 25)).setTo(0);
    notched_image(cv::Rect(95, 40, 4, 25)).setTo(40);
    const auto before_notch = notched_mask.clone();
    const auto notched_edges =
        dewarper::measureSilhouetteSides(notched_image, notched_mask, silhouette_model);
    require(dewarper::detail::hasObservedSilhouetteSide(
                {{"silhouette_side_evidence", notched_edges}}, "top") &&
                cv::countNonZero(notched_mask != before_notch) == 0,
            "Local silhouette validation smoothed or rejected a genuinely notched edge");
    int silhouette_polls = 0;
    bool silhouette_canceled = false;
    try {
        dewarper::measureSilhouetteSides(material, silhouette, silhouette_model, [&] {
            if (++silhouette_polls == 3)
                throw std::runtime_error("cancel silhouette support");
        });
    } catch (const std::runtime_error &error) {
        silhouette_canceled = std::string(error.what()) == "cancel silhouette support";
    }
    require(silhouette_canceled && silhouette_polls == 3,
            "Silhouette evidence swallowed or delayed cancellation");
    std::cout << "Six four-side silhouette evidence checks: "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                           measured_start)
                     .count()
              << " ms\n";
    std::cout << "locally observed shadow-support contracts passed\n";
}
