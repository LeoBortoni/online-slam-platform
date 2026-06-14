#include "video_features_matcher.h"

#include <vector>
#include <ranges>
#include <numeric>
#include <cmath>

#include <fmt/format.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

#include "core.h"

namespace algo
{
    namespace
    {
        std::vector<FeatureMatch> FilterMatchesByEpipolarGeometry(const std::vector<FeaturePoint> &kp1, const std::vector<FeaturePoint> &kp2, const std::vector<FeatureMatch> &raw_matches)
        {
            if (raw_matches.size() < 8)
            {
                return raw_matches;
            }

            std::vector<cv::Point2f> pts1;
            std::vector<cv::Point2f> pts2;
            pts1.reserve(raw_matches.size());
            pts2.reserve(raw_matches.size());

            for (const FeatureMatch &m : raw_matches)
            {
                pts1.emplace_back(kp1[m.feature_query_idx].x, kp1[m.feature_query_idx].y);
                pts2.emplace_back(kp2[m.feature_train_idx].x, kp2[m.feature_train_idx].y);
            }

            std::vector<uchar> inlier_mask;
            cv::findFundamentalMat(pts1, pts2, cv::FM_RANSAC, 1.2, 0.999, inlier_mask);

            std::vector<FeatureMatch> filtered_matches;
            filtered_matches.reserve(raw_matches.size());

            for (size_t i = 0; i < inlier_mask.size(); ++i)
            {
                if (inlier_mask[i])
                {
                    filtered_matches.push_back(raw_matches[i]);
                }
            }

            return filtered_matches;
        }

        void LogStatistics(const std::vector<FrameMatch> &frames_match, const std::vector<FrameData> &frames_data)
        {
            std::cout << fmt::format("[MatchVideoFeatures]: Total of descriptors: {}", frames_data.size()) << std::endl;

            size_t not_empty = 0;
            for (const FrameMatch &m : frames_match)
            {
                if (m.features_match.size() > 0)
                {
                    not_empty++;
                }
            }
            std::cout << fmt::format("[MatchVideoFeatures]: Matches between descriptors: {}", not_empty) << std::endl;

            std::vector<double> sizes_view;
            for (const FrameMatch &v : frames_match)
            {
                if (v.features_match.size() > 0)
                {
                    sizes_view.push_back(static_cast<double>(v.features_match.size()));
                }
            }

            if (sizes_view.size() <= 1)
            {
                std::cout << "[MatchVideoFeatures]: Not enough matches to compute statistics." << std::endl;
                return;
            }

            double mean = std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0) / sizes_view.size();
            double std_dev = std::sqrt(
                std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0,
                                [mean](const double &acc, const double &val)
                                { return acc + std::pow(val - mean, 2.0); }) /
                (sizes_view.size() - 1.0));

            size_t n_features_per_descriptor = frames_data.front().frame_features.descriptors.cols();
            std::cout
                << fmt::format("[MatchVideoFeatures]: Mean Features matched: {:.2f}+-{:.2f} (from {} features per descriptor)", mean, std_dev, n_features_per_descriptor) << std::endl;
        }
    }

    std::vector<FrameMatch> VideoFeaturesMatcher::MatchesFromVideo(const std::vector<FrameData> &frames_data)
    {
        std::vector<FrameMatch> feature_matches;
        feature_matches.reserve(frames_data.size());

        for (size_t i = 0; i < frames_data.size() - 1; i++)
        {
            FrameData fd1 = frames_data[i];
            FrameData fd2 = frames_data[i + 1];

            std::vector<FeatureMatch> fm = features_matcher_.GetMatch(fd1.frame_features, fd2.frame_features);

            std::vector<FeatureMatch> filtered_fm = FilterMatchesByEpipolarGeometry(fd1.frame_features.feature_pts, fd2.frame_features.feature_pts, fm);

            feature_matches.emplace_back(
                FrameMatch{.query_frame = fd1.id,
                           .train_frame = fd2.id,
                           .features_match = std::move(filtered_fm)});
        }

        LogStatistics(feature_matches, frames_data);

        return feature_matches;
    }
}