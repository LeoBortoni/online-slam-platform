#include "algo/metrics/reproj_error.h"

#include <format>
#include <Eigen/Dense>

#include <glog/logging.h>

#include "algo/metrics/reproj_error.h"
#include "algo/services/track_services.h"

namespace algo
{
    inline void LogNodeReprojectionError(const Intrinsics &intrinsics, const SceneNode &node, const TrackServices *track_services)
    {
        size_t num_obs = node.GetObservations().size();

        if (num_obs == 0)
        {
            LOG(INFO) << std::format("Node {} has 0 observations.", node.Id());
            return;
        }

        Eigen::Matrix<double, 3, 4> extrinsics;
        extrinsics.block<3, 3>(0, 0) = node.camera_pose.Rwc();
        extrinsics.col(3) = node.camera_pose.Twc();
        Eigen::Matrix<double, 3, 4> P = intrinsics.K * extrinsics;

        Eigen::Matrix2Xd pts_2d(2, num_obs);
        Eigen::Matrix3Xd pts_3d(3, num_obs);

        for (size_t i = 0; i < num_obs; ++i)
        {
            const FeatureObservation &obs = node.GetObservations()[i];
            const Track &track = track_services->GetTrack(obs.track_id);

            pts_2d.col(i) = obs.pt2d;
            pts_3d.col(i) = track.pt3d;
        }

        std::optional<ReprojErrorResult> result = ReprojectionError(pts_2d, pts_3d, P);
        LogSuspiciousPoints(pts_2d, pts_3d, P);

        if (result.has_value())
        {
            LOG(INFO) << std::format("Node {} Reprojection Error: mean = {:.2f}, std = {:.2f}", node.Id(), result->mean, result->std);
            return;
        }

        LOG(INFO) << std::format("Failed to compute reprojection error for Node {}.", node.Id());
    }
}