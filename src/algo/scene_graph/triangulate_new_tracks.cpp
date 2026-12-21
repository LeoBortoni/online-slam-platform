#include "algo/scene_graph/triangulate_new_tracks.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/odometry/triangulator.h"

namespace algo
{
    namespace
    {
        Eigen::Matrix<double, 3, 4> ProjectionMatrix(const Intrinsics &intrinsics, const CameraPose &pose)
        {
            Eigen::Matrix<double, 3, 4> extrinsics;
            extrinsics.leftCols<3>() = pose.Rwc();
            extrinsics.rightCols<1>() = pose.Twc();
            return intrinsics.K() * extrinsics;
        }

        double MedianParallaxDeg(const CameraPose &pose1, const CameraPose &pose2, const Eigen::Matrix3Xd &pts3d)
        {
            if (pts3d.cols() == 0)
            {
                return 0.0;
            }

            const Eigen::Vector3d centre1 = pose1.CentreInWorld();
            const Eigen::Vector3d centre2 = pose2.CentreInWorld();
            std::vector<double> parallaxes_deg;
            parallaxes_deg.reserve(pts3d.cols());

            for (Eigen::Index i = 0; i < pts3d.cols(); ++i)
            {
                const Eigen::Vector3d ray1 = (pts3d.col(i) - centre1).normalized();
                const Eigen::Vector3d ray2 = (pts3d.col(i) - centre2).normalized();
                const double cosine = std::clamp(ray1.dot(ray2), -1.0, 1.0);
                parallaxes_deg.push_back(std::acos(cosine) * 180.0 / std::numbers::pi);
            }

            auto middle = parallaxes_deg.begin() + parallaxes_deg.size() / 2;
            std::nth_element(parallaxes_deg.begin(), middle, parallaxes_deg.end());
            return *middle;
        }
    }

    NewTracksStatistics TriangulateNewTracks(World &world, const Intrinsics &intrinsics, const FramesObsevationMatches &obs)
    {
        const Node &node1 = world.GetNode(obs.frame1_id);
        const Node &node2 = world.GetNode(obs.frame2_id);

        Triangulation result = TriangulatePts(intrinsics, node1.pose, node2.pose, obs.pts2d_1, obs.pts2d_2);

        std::vector<TrackID> new_tracks;
        new_tracks.reserve(result.inliners.size());

        for (Eigen::Index i = 0; size_t inlier : result.inliners)
        {
            FeatureCorrespondence correspondence = obs.MatchAt(inlier);
            Eigen::Vector3d pt3d = result.pts3d.col(i);
            Observation obs1{.id = correspondence.frame1_id,
                             .pt2d = correspondence.pt2d_1,
                             .descriptor = correspondence.descriptor_1};
            Observation obs2{.id = correspondence.frame2_id,
                             .pt2d = correspondence.pt2d_2,
                             .descriptor = correspondence.descriptor_2};
            new_tracks.push_back(world.RegisterTrack(pt3d, {obs1, obs2}));
            i++;
        }

        const Eigen::Matrix2Xd inlier_pts2d_1 = obs.pts2d_1(Eigen::all, result.inliners);
        const Eigen::Matrix2Xd inlier_pts2d_2 = obs.pts2d_2(Eigen::all, result.inliners);
        const ReprojErrorResult no_error{.mean = 0.0, .std = 0.0};

        NewTracksStatistics stats{
            .new_tracks = std::move(new_tracks),
            .reprojection_1 = ReprojectionError(inlier_pts2d_1, result.pts3d, ProjectionMatrix(intrinsics, node1.pose)).value_or(no_error),
            .reprojection_2 = ReprojectionError(inlier_pts2d_2, result.pts3d, ProjectionMatrix(intrinsics, node2.pose)).value_or(no_error),
            .median_parallax_deg = MedianParallaxDeg(node1.pose, node2.pose, result.pts3d)};

        LOG(INFO) << fmt::format("New tracks between Frame {} and Frame {}: {}/{} triangulated, Reprojection Error: Frame {} mean = {:.2f}, std = {:.2f}, Frame {} mean = {:.2f}, std = {:.2f}, median parallax = {:.2f} deg",
                                 obs.frame1_id, obs.frame2_id, stats.new_tracks.size(), obs.MatchCount(),
                                 obs.frame1_id, stats.reprojection_1.mean, stats.reprojection_1.std,
                                 obs.frame2_id, stats.reprojection_2.mean, stats.reprojection_2.std,
                                 stats.median_parallax_deg);

        return stats;
    }
}