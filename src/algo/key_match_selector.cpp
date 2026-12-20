#include "key_match_selector.h"

#include <algorithm>
#include <optional>
#include <vector>

#include <glog/logging.h>
#include <fmt/format.h>
#include <opencv2/opencv.hpp>

#include "core.h"

namespace algo
{
    namespace
    {
        std::vector<FeatureMatch> FilterMatchesByEpipolarGeometry(const std::vector<FeaturePoint> &kp1,
                                                                  const std::vector<FeaturePoint> &kp2,
                                                                  const std::vector<FeatureMatch> &raw_matches)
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
                pts1.emplace_back(kp1[m.feature_1_idx].x, kp1[m.feature_1_idx].y);
                pts2.emplace_back(kp2[m.feature_2_idx].x, kp2[m.feature_2_idx].y);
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

        std::pair<Eigen::Matrix2Xd, Eigen::Matrix2Xd> CorrespondencePoints(
            const std::vector<FeaturePoint> &reference_kp,
            const std::vector<FeaturePoint> &candidate_kp,
            const std::vector<FeatureMatch> &matches)
        {
            Eigen::Matrix2Xd reference_pts(2, matches.size());
            Eigen::Matrix2Xd candidate_pts(2, matches.size());

            for (size_t i = 0; i < matches.size(); ++i)
            {
                const FeatureMatch &m = matches[i];
                reference_pts.col(i) << reference_kp[m.feature_1_idx].x, reference_kp[m.feature_1_idx].y;
                candidate_pts.col(i) << candidate_kp[m.feature_2_idx].x, candidate_kp[m.feature_2_idx].y;
            }

            return {reference_pts, candidate_pts};
        }
    }

    bool KeyMatchSelector::AreTracksDecayed(int candidate_count)
    {
        reference_peak_tracks_ = std::max(reference_peak_tracks_, candidate_count);
        return max_track_loss_ && candidate_count <= (1.0 - *max_track_loss_) * reference_peak_tracks_;
    }

    KeyMatchResult KeyMatchSelector::Append(const FrameData &frame)
    {
        if (!reference_)
        {
            LOG(WARNING) << "No reference has been set!";
            return {.frame_match = std::nullopt, .matches = 0};
        }

        std::vector<FeatureMatch> matches = features_matcher_.GetMatch(reference_->frame_features, frame.frame_features);
        std::vector<FeatureMatch> filtered = FilterMatchesByEpipolarGeometry(
            reference_->frame_features.feature_pts, frame.frame_features.feature_pts, matches);
        int number_of_matches = static_cast<int>(filtered.size());

        auto [reference_pts, candidate_pts] = CorrespondencePoints(
            reference_->frame_features.feature_pts, frame.frame_features.feature_pts, filtered);
        const bool tracks_decayed = AreTracksDecayed(static_cast<int>(candidate_pts.cols()));

        if (!tracks_decayed && !IsKeyFrame(reference_pts, candidate_pts, criteria_))
        {
            // Didnt decay and is not keyframe: return.
            return {.frame_match = std::nullopt, .matches = number_of_matches};
        }

        LOG(INFO) << fmt::format("Keyframe {} -> {} ({} frames apart): {} matches{}",
                                 reference_->id, frame.id, frame.id - reference_->id, filtered.size(),
                                 tracks_decayed ? fmt::format(", forced by track decay ({} of peak {})",
                                                              candidate_pts.cols(), reference_peak_tracks_)
                                                : "");

        FrameMatch keyframe_match{.frame1 = reference_->id,
                                  .frame2 = frame.id,
                                  .features_match = std::move(filtered)};
        reference_peak_tracks_ = 0;

        return {.frame_match = keyframe_match, .matches = number_of_matches};
        ;
    }
}
