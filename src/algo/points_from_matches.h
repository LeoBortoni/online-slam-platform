#pragma once

#include <vector>

#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{
    struct MatchedCoordinates
    {
        Eigen::Matrix2Xd query_pts;
        Eigen::Matrix2Xd train_pts;
    };

    inline MatchedCoordinates Points2DFromMatches(
        const std::vector<FeaturePoint> &query_pts,
        const std::vector<FeaturePoint> &train_pts,
        const std::vector<FeatureMatch> &matches)
    {
        const size_t num_matches = matches.size();
        Eigen::Matrix2Xd pts1(2, num_matches);
        Eigen::Matrix2Xd pts2(2, num_matches);

        for (size_t i = 0; i < num_matches; ++i)
        {
            const auto &match = matches[i];

            pts1(0, i) = query_pts[match.feature_query_idx].x;
            pts1(1, i) = query_pts[match.feature_query_idx].y;

            pts2(0, i) = train_pts[match.feature_train_idx].x;
            pts2(1, i) = train_pts[match.feature_train_idx].y;
        }

        return MatchedCoordinates{std::move(pts1), std::move(pts2)};
    }
}