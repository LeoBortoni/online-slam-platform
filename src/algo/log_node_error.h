#include "algo/metrics/reproj_error.h"

#include <iostream>
#include <format>
#include <Eigen/Dense>

#include "algo/metrics/reproj_error.h"

namespace algo
{
    inline void LogNodeReprojectionError(const Intrinsics &intrinsics, const SceneNode &node, const TrackRepository *repo)
    {
        size_t num_obs = node.GetObservations().size();

        if (num_obs == 0)
        {
            std::cout << std::format("Node {} has 0 observations.", node.Id()) << std::endl;
            return;
        }

        Eigen::Matrix<double, 3, 4> extrinsics;
        extrinsics.block<3, 3>(0, 0) = node.camera_pose.R;
        extrinsics.col(3) = node.camera_pose.T;
        Eigen::Matrix<double, 3, 4> P = intrinsics.K * extrinsics;

        Eigen::Matrix2Xd pts_2d(2, num_obs);
        Eigen::Matrix3Xd pts_3d(3, num_obs);

        for (size_t i = 0; i < num_obs; ++i)
        {
            const FeatureObservation &obs = node.GetObservations()[i];
            const Track &track = repo->GetTrack(obs.track_id);

            pts_2d.col(i) = obs.pt2d;
            pts_3d.col(i) = track.pt3d;
        }

        std::optional<ReprojErrorResult> result = ReprojectionError(pts_2d, pts_3d, P);
        LogSuspiciousPoints(pts_2d, pts_3d, P);

        if (result.has_value())
        {
            std::cout << std::format("Node {} Reprojection Error: mean = {:.2f}, std = {:.2f}", node.Id(), result->mean, result->std) << std::endl;
            return;
        }

        std::cout << std::format("Failed to compute reprojection error for Node {}.", node.Id()) << std::endl;
    }
}