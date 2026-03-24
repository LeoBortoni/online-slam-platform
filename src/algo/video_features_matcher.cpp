#include "video_features_matcher.h"

#include <vector>
#include <ranges>
#include <numeric>

#include <fmt/format.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

#include "core.h"

namespace algo
{
    namespace
    {
        void LogStatistics(const std::vector<FrameMatch> &frames_match, const std::vector<FrameData> &frames_data)
        {
            std::cout << fmt::format("[MatchVideoFeatures]: Total of descriptors: {}", frames_data.size()) << std::endl;
            size_t not_empty = std::count_if(frames_match.begin(), frames_match.end(),
                                             [](const auto &m)
                                             { return m.features_match.size() > 0; });
            std::cout << fmt::format("[MatchVideoFeatures]: Matches between descriptors: {}", not_empty) << std::endl;

            auto sizes_view = frames_match | std::views::filter([](const auto &v)
                                                                { return v.features_match.size() > 0; }) |
                              std::views::transform([](const auto &frame_match) -> double
                                                    { return static_cast<double>(frame_match.features_match.size()); }) |
                              std::ranges::to<std::vector<double>>();

            if (sizes_view.size() <= 1)
            {
                std::cout << "[MatchVideoFeatures]: Not enough matches to compute statistics." << std::endl;
                return;
            }

            double mean = std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0) / sizes_view.size();
            double std = std::sqrt(
                std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0,
                                [mean](const double &acc, const double &val)
                                { return acc + std::pow(val - mean, 2.0); }) /
                (sizes_view.size() - 1.0));

            size_t n_features_per_descriptor = frames_data.front().frame_features.descriptors.cols();
            std::cout
                << fmt::format("[MatchVideoFeatures]: Mean Features matched: {:.2f}+-{:.2f} (from {} features per descriptor)", mean, std, n_features_per_descriptor) << std::endl;
        }
    }

    std::vector<FrameMatch> VideoFeaturesMatcher::MatchesFromVideo(const std::vector<FrameData> &frames_data)
    {
        std::vector<FrameMatch> feature_matches;
        feature_matches.reserve(frames_data.size());

        for (int i = 0; i < frames_data.size() - 1; i++)
        {
            auto fd1 = frames_data[i];
            auto fd2 = frames_data[i + 1];

            std::vector<FeatureMatch> fm = features_matcher_.GetMatch(fd1.frame_features, fd2.frame_features);

            feature_matches.emplace_back(
                FrameMatch{.query_frame = fd1.id,
                           .train_frame = fd2.id,
                           .features_match = std::move(fm)});
        }

        LogStatistics(feature_matches, frames_data);

        return feature_matches;
    }
}