#pragma once

#include <vector>
#include <algorithm>
#include <ranges>
#include <cassert>

#include <glog/logging.h>
#include <fmt/format.h>
#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{
    struct FeatureCorrespondence
    {
        FrameID frame1_id;
        FrameID frame2_id;
        FeatureIdx feature_idx_1;
        FeatureIdx feature_idx_2;
        Eigen::Vector2d pt2d_1;
        Eigen::Vector2d pt2d_2;
    };

    struct FramesObsevationMatches
    {
        FrameID frame1_id;
        FrameID frame2_id;
        Eigen::Matrix2Xd pts2d_1;
        Eigen::Matrix2Xd pts2d_2;
        std::vector<FeatureIdx> feature_idx_1;
        std::vector<FeatureIdx> feature_idx_2;

        size_t MatchCount() const { return static_cast<size_t>(pts2d_1.cols()); }

        FeatureCorrespondence MatchAt(size_t index) const
        {
            assert(index < MatchCount());
            assert(index < feature_idx_1.size());
            assert(index < feature_idx_2.size());

            return FeatureCorrespondence{
                .frame1_id = frame1_id,
                .frame2_id = frame2_id,
                .feature_idx_1 = feature_idx_1[index],
                .feature_idx_2 = feature_idx_2[index],
                .pt2d_1 = pts2d_1.col(index),
                .pt2d_2 = pts2d_2.col(index)};
        }
    };

    inline std::vector<FramesObsevationMatches> ToFramesObservationMatches(const std::vector<FrameData> &fds, const std::vector<FrameMatch> &fms)
    {
        std::vector<FramesObsevationMatches> observations;
        observations.reserve(fms.size());

        for (size_t i = 0; i < fms.size(); ++i)
        {
            const FrameMatch &match = fms[i];
            FrameID id1 = match.frame1;
            FrameID id2 = match.frame2;

            std::vector<FrameData>::const_iterator it1 = std::ranges::find(fds, id1, &FrameData::id);
            std::vector<FrameData>::const_iterator it2 = std::ranges::find(fds, id2, &FrameData::id);

            if (it1 == fds.end() || it2 == fds.end())
            {
                LOG(INFO) << fmt::format("Missing frame data for match: {} -> {}", id1, id2);
                continue;
            }

            const FrameData &fd1 = *it1;
            const FrameData &fd2 = *it2;

            size_t num_matches = match.features_match.size();

            Eigen::Matrix2Xd pts1(2, num_matches);
            Eigen::Matrix2Xd pts2(2, num_matches);
            std::vector<FeatureIdx> feature_idx_1(num_matches);
            std::vector<FeatureIdx> feature_idx_2(num_matches);

            for (size_t j = 0; j < num_matches; ++j)
            {
                const FeatureMatch &fm = match.features_match[j];
                FeatureIdx idx1 = static_cast<FeatureIdx>(fm.feature_1_idx);
                FeatureIdx idx2 = static_cast<FeatureIdx>(fm.feature_2_idx);

                const FeaturePoint &pt1 = fd1.frame_features.feature_pts[idx1];
                const FeaturePoint &pt2 = fd2.frame_features.feature_pts[idx2];

                pts1(0, j) = pt1.x;
                pts1(1, j) = pt1.y;

                pts2(0, j) = pt2.x;
                pts2(1, j) = pt2.y;

                feature_idx_1[j] = idx1;
                feature_idx_2[j] = idx2;
            }

            FramesObsevationMatches obs;
            obs.frame1_id = id1;
            obs.frame2_id = id2;
            obs.pts2d_1 = std::move(pts1);
            obs.pts2d_2 = std::move(pts2);
            obs.feature_idx_1 = std::move(feature_idx_1);
            obs.feature_idx_2 = std::move(feature_idx_2);

            observations.push_back(std::move(obs));
        }

        return observations;
    }
}