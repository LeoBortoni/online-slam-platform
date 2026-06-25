#pragma once

#include <vector>
#include <algorithm>
#include <iostream>
#include <ranges>

#include <fmt/format.h>
#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{

    struct FramesObsevation
    {
        FrameID frame1_id;
        FrameID frame2_id;
        Eigen::Matrix2Xd pts2d_1;
        Eigen::Matrix2Xd pts2d_2;
        Descriptors d1;
        Descriptors d2;
    };

    inline std::vector<FramesObsevation> ToFramesObservation(const std::vector<FrameData> &fds, const std::vector<FrameMatch> &fms)
    {
        std::vector<FramesObsevation> observations;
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
                std::cout << fmt::format("[ToFramesObservation] Missing frame data for match: {} -> {}", id1, id2) << std::endl;
                continue;
            }

            const FrameData &fd1 = *it1;
            const FrameData &fd2 = *it2;

            size_t num_matches = match.features_match.size();
            size_t descriptor_rows = fd1.frame_features.descriptors.rows();

            Eigen::Matrix2Xd pts1(2, num_matches);
            Eigen::Matrix2Xd pts2(2, num_matches);
            Descriptors d1(descriptor_rows, num_matches);
            Descriptors d2(descriptor_rows, num_matches);

            for (size_t j = 0; j < num_matches; ++j)
            {
                const FeatureMatch &fm = match.features_match[j];
                int idx1 = fm.feature_1_idx;
                int idx2 = fm.feature_2_idx;

                const FeaturePoint &pt1 = fd1.frame_features.feature_pts[idx1];
                const FeaturePoint &pt2 = fd2.frame_features.feature_pts[idx2];

                pts1(0, j) = pt1.x;
                pts1(1, j) = pt1.y;

                pts2(0, j) = pt2.x;
                pts2(1, j) = pt2.y;

                d1.col(j) = fd1.frame_features.descriptors.col(idx1);
                d2.col(j) = fd2.frame_features.descriptors.col(idx2);
            }

            FramesObsevation obs;
            obs.frame1_id = id1;
            obs.frame2_id = id2;
            obs.pts2d_1 = std::move(pts1);
            obs.pts2d_2 = std::move(pts2);
            obs.d1 = std::move(d1);
            obs.d2 = std::move(d2);

            observations.push_back(std::move(obs));
        }

        return observations;
    }
}