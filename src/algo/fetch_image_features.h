#pragma once

#include <optional>

#include "algo/core.h"

namespace algo
{
    struct ImgPointsAndDescriptors
    {
        Eigen::Matrix2Xd pts2d;
        Descriptors descriptors;
    };

    inline std::optional<ImgPointsAndDescriptors> FetchImageFeatures(
        FrameID target_id,
        std::span<const FrameData> frames_data,
        const std::vector<size_t> &features_indexes)
    {
        auto it = std::find_if(frames_data.begin(), frames_data.end(),
                               [target_id](const FrameData &fd)
                               { return fd.id == target_id; });

        if (it == frames_data.end())
        {
            return std::nullopt;
        }

        const auto &features = it->frame_features;
        const size_t num_inliers = features_indexes.size();

        Eigen::Matrix2Xd pts2d(2, num_inliers);
        Descriptors descriptors(features.descriptors.rows(), num_inliers);

        for (size_t i = 0; i < num_inliers; ++i)
        {
            const size_t idx = features_indexes[i];

            pts2d(0, i) = features.feature_pts[idx].x;
            pts2d(1, i) = features.feature_pts[idx].y;
            descriptors.col(i) = features.descriptors.col(idx);
        }

        return ImgPointsAndDescriptors{pts2d, descriptors};
    }
}