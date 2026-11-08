#include "algo/odometry/two_view_reconstruction.h"

#include <optional>
#include <utility>
#include <vector>

#include <glog/logging.h>
#include <Eigen/Core>
#include <fmt/format.h>

#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"

namespace algo
{
    std::optional<TwoViewReconstruction> ReconstructTwoViews(const Intrinsics &intrinsics,
                                                             const FramesObsevationMatches &matches)
    {
        const Eigen::Matrix2Xd &pts1 = matches.pts2d_1;
        const Eigen::Matrix2Xd &pts2 = matches.pts2d_2;
        FrameID id1 = matches.frame1_id;
        FrameID id2 = matches.frame2_id;

        LOG(INFO) << fmt::format("Pts to guess pose: {}", pts1.cols());

        std::optional<RelativePoseGuess> guess_result = GuessRelativePose(intrinsics, pts1, pts2);

        if (!guess_result)
        {
            LOG(INFO) << fmt::format("Failed to guess relative pose between frame {} and frame {}", id1, id2);
            return std::nullopt;
        }

        CameraPose relative_pose = std::move(guess_result->relative_pose);
        const std::vector<size_t> &inlier_pts2d = guess_result->inliners_pts2d;

        LOG(INFO) << fmt::format("Guess Relative Pts inliers size {}", inlier_pts2d.size());

        Eigen::Matrix2Xd filtered_pts1 = pts1(Eigen::all, inlier_pts2d);
        Eigen::Matrix2Xd filtered_pts2 = pts2(Eigen::all, inlier_pts2d);
        CameraPose origin(Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity());

        Triangulation triangulation = TriangulatePts(intrinsics, origin, relative_pose, filtered_pts1, filtered_pts2);

        if (triangulation.pts3d.cols() == 0)
        {
            LOG(INFO) << fmt::format("Failed to triangulate pts of frame {} and frame {} with number of pts {}", id1, id2, pts1.cols());
            return std::nullopt;
        }

        LOG(INFO) << fmt::format("Passed Triangulation filter: {}/{}", triangulation.inliners.size(), filtered_pts1.cols());

        std::vector<size_t> final_inliers;
        final_inliers.reserve(triangulation.inliners.size());

        for (size_t local_idx : triangulation.inliners)
        {
            final_inliers.push_back(inlier_pts2d[local_idx]);
        }

        return TwoViewReconstruction{
            .relative_pose = std::move(relative_pose),
            .pts3d = std::move(triangulation.pts3d),
            .inlier_matches = std::move(final_inliers)};
    }
}
