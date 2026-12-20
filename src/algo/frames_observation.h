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
        Eigen::Vector2d pt2d_1;
        Eigen::Vector2d pt2d_2;
        Descriptor descriptor_1;
        Descriptor descriptor_2;
    };

    struct FramesObsevationMatches
    {
        FrameID frame1_id;
        FrameID frame2_id;
        Eigen::Matrix2Xd pts2d_1;
        Eigen::Matrix2Xd pts2d_2;
        std::vector<Descriptor> descriptors_1;
        std::vector<Descriptor> descriptors_2;

        size_t MatchCount() const { return static_cast<size_t>(pts2d_1.cols()); }

        FeatureCorrespondence MatchAt(size_t index) const
        {
            assert(index < MatchCount());
            assert(index < descriptors_1.size());
            assert(index < descriptors_2.size());

            return FeatureCorrespondence{
                .frame1_id = frame1_id,
                .frame2_id = frame2_id,
                .pt2d_1 = pts2d_1.col(index),
                .pt2d_2 = pts2d_2.col(index),
                .descriptor_1 = descriptors_1[index],
                .descriptor_2 = descriptors_2[index]};
        }
    };

    inline FramesObsevationMatches ToFramesObservationMatches(const FrameMatch &match,
                                                              const ImageFeatures &features_1,
                                                              const ImageFeatures &features_2)
    {
        size_t num_matches = match.features_match.size();

        Eigen::Matrix2Xd pts1(2, num_matches);
        Eigen::Matrix2Xd pts2(2, num_matches);
        std::vector<Descriptor> descriptors_1(num_matches);
        std::vector<Descriptor> descriptors_2(num_matches);

        for (size_t j = 0; j < num_matches; ++j)
        {
            const FeatureMatch &fm = match.features_match[j];
            FeatureIdx idx1 = static_cast<FeatureIdx>(fm.feature_1_idx);
            FeatureIdx idx2 = static_cast<FeatureIdx>(fm.feature_2_idx);

            const FeaturePoint &pt1 = features_1.feature_pts[idx1];
            const FeaturePoint &pt2 = features_2.feature_pts[idx2];

            pts1(0, j) = pt1.x;
            pts1(1, j) = pt1.y;

            pts2(0, j) = pt2.x;
            pts2(1, j) = pt2.y;

            descriptors_1[j] = features_1.DescriptorAt(idx1);
            descriptors_2[j] = features_2.DescriptorAt(idx2);
        }

        FramesObsevationMatches obs;
        obs.frame1_id = match.frame1;
        obs.frame2_id = match.frame2;
        obs.pts2d_1 = std::move(pts1);
        obs.pts2d_2 = std::move(pts2);
        obs.descriptors_1 = std::move(descriptors_1);
        obs.descriptors_2 = std::move(descriptors_2);

        return obs;
    }
}
