#include "algo/metrics/reproj_error.h"

#include <format>
#include <Eigen/Dense>

#include <glog/logging.h>

#include "algo/metrics/reproj_error.h"
#include "algo/core.h"
#include "algo/intrinsics.h"

namespace algo
{
    inline void LogNodeReprojectionError(const Intrinsics &intrinsics, const Node &node, const Tracks &tracks)
    {
        size_t num_obs = node.observations.size();

        if (num_obs == 0)
        {
            LOG(INFO) << std::format("Node {} has 0 observations.", node.id);
            return;
        }

        Eigen::Matrix<double, 3, 4> extrinsics;
        extrinsics.block<3, 3>(0, 0) = node.pose.Rwc();
        extrinsics.col(3) = node.pose.Twc();
        Eigen::Matrix<double, 3, 4> P = intrinsics.K() * extrinsics;

        Eigen::Matrix2Xd pts_2d(2, num_obs);
        Eigen::Matrix3Xd pts_3d(3, num_obs);

        size_t i = 0;

        for (const auto &[track_id, obs] : node.observations)
        {
            pts_2d.col(i) = obs.pt2d;
            pts_3d.col(i) = tracks.at(track_id).pt3d;
            ++i;
        }

        std::optional<ReprojErrorResult> result = ReprojectionError(pts_2d, pts_3d, P);
        LogSuspiciousPoints(pts_2d, pts_3d, P);

        if (result.has_value())
        {
            LOG(INFO) << std::format("Node {} Reprojection Error: mean = {:.2f}, std = {:.2f}", node.id, result->mean, result->std);
            return;
        }

        LOG(INFO) << std::format("Failed to compute reprojection error for Node {}.", node.id);
    }
}
