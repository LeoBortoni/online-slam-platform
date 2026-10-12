#include "algo/odometry/keyframe_selector.h"

#include <cstdint>
#include <numeric>
#include <vector>

#include <fmt/format.h>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>

namespace algo
{
    namespace
    {
        struct KeyframeScore
        {
            Eigen::Index correspondences;
            Eigen::Index explained;
            double confidence;
        };

        KeyframeScore ComputeKeyframeScore(const Eigen::Matrix2Xd &reference_pts,
                                           const Eigen::Matrix2Xd &candidate_pts)
        {
            constexpr Eigen::Index kMinPointsForHomography = 4;
            const Eigen::Index total = reference_pts.cols();

            if (total != candidate_pts.cols())
            {
                LOG(ERROR) << fmt::format("Keyframe selector: {} reference points but {} candidate points",
                                          total, candidate_pts.cols());
                return {total, 0, 1.0};
            }

            if (total < kMinPointsForHomography)
            {
                LOG(INFO) << fmt::format("Keyframe selector: only {} correspondences, homography needs {}",
                                         total, kMinPointsForHomography);
                return {total, 0, 1.0};
            }

            std::vector<cv::Point2f> reference;
            std::vector<cv::Point2f> candidate;
            reference.reserve(total);
            candidate.reserve(total);

            for (Eigen::Index i = 0; i < total; ++i)
            {
                reference.emplace_back(static_cast<float>(reference_pts(0, i)),
                                       static_cast<float>(reference_pts(1, i)));
                candidate.emplace_back(static_cast<float>(candidate_pts(0, i)),
                                       static_cast<float>(candidate_pts(1, i)));
            }

            std::vector<uint8_t> inlier_mask;
            constexpr double kRansacThresholdPx = 3.0;
            cv::Mat homography = cv::findHomography(reference, candidate, cv::RANSAC,
                                                    kRansacThresholdPx, inlier_mask);

            if (homography.empty())
            {
                LOG(INFO) << fmt::format("Keyframe selector: homography fit failed on {} correspondences", total);
                return {total, 0, 1.0};
            }

            const Eigen::Index explained = static_cast<Eigen::Index>(
                std::accumulate(inlier_mask.begin(), inlier_mask.end(), size_t{0}));

            return {total, explained, static_cast<double>(total - explained) / static_cast<double>(total)};
        }
    }

    bool IsKeyFrame(const Eigen::Matrix2Xd &reference_pts,
                    const Eigen::Matrix2Xd &candidate_pts,
                    KeyFrameCriteria criteria)
    {
        const KeyframeScore score = ComputeKeyframeScore(reference_pts, candidate_pts);
        const bool is_keyframe = score.confidence >= criteria.min_keyframe_confidence;

        LOG(INFO) << fmt::format("Keyframe confidence {:.3f} (min {:.2f}): {}/{} correspondences explained by homography -> {}",
                                 score.confidence, criteria.min_keyframe_confidence,
                                 score.explained, score.correspondences,
                                 is_keyframe ? "keyframe" : "skip");

        return is_keyframe;
    }
}
