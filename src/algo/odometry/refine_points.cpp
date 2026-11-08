#include "algo/odometry/refine_points.h"

#include <cassert>
#include <cmath>
#include <unordered_set>

#include <ceres/ceres.h>

namespace algo
{
    namespace
    {
        struct ReprojectionCostFunction
        {
            ReprojectionCostFunction(const Eigen::Vector2d &pt2d, const Intrinsics &intrinsics)
                : pt2d_(pt2d), intrinsics_(intrinsics) {}

            template <typename T>
            bool operator()(const T *camera_rot_ptr,
                            const T *camera_translation_ptr,
                            const T *pt3d_ptr,
                            T *residuals) const
            {
                Eigen::Map<const Eigen::Quaternion<T>> camera_rot(camera_rot_ptr);
                Eigen::Map<const Eigen::Vector3<T>> camera_translation(camera_translation_ptr);
                Eigen::Map<const Eigen::Vector3<T>> pt3d(pt3d_ptr);

                Eigen::Vector3<T> cam_point = camera_rot * pt3d + camera_translation;

                if (cam_point.z() <= T(1e-8))
                {
                    return false;
                }

                double fx = intrinsics_.K()(0, 0);
                double fy = intrinsics_.K()(1, 1);
                double cx = intrinsics_.K()(0, 2);
                double cy = intrinsics_.K()(1, 2);

                residuals[0] = (fx * cam_point.x() / cam_point.z() + cx) - pt2d_.x();
                residuals[1] = (fy * cam_point.y() / cam_point.z() + cy) - pt2d_.y();

                return true;
            }

        private:
            Eigen::Vector2d pt2d_;
            Intrinsics intrinsics_;
        };
    }

    std::optional<RefineResult> RefinePoints(std::span<Points> points, const Intrinsics &intrinsics)
    {
        assert(!points.empty());

        ceres::Problem ceres_problem;
        std::unordered_set<PoseVariable *> configured_poses;

        for (Points &point : points)
        {
            for (const PointObservation &observation : point.observations)
            {
                PoseVariable *pose = observation.pose;

                ceres_problem.AddResidualBlock(
                    new ceres::AutoDiffCostFunction<ReprojectionCostFunction, 2, 4, 3, 3>(
                        new ReprojectionCostFunction(observation.pt2d, intrinsics)),
                    nullptr,
                    pose->rotation.coeffs().data(),
                    pose->translation.data(),
                    point.pt3d.data());

                bool is_pose_already_in_set = !configured_poses.insert(pose).second;

                if (is_pose_already_in_set)
                {
                    continue;
                }

                if (pose->refine)
                {
                    ceres_problem.SetManifold(pose->rotation.coeffs().data(), new ceres::EigenQuaternionManifold());
                }
                else
                {
                    ceres_problem.SetParameterBlockConstant(pose->rotation.coeffs().data());
                    ceres_problem.SetParameterBlockConstant(pose->translation.data());
                }
            }
        }

        ceres::Solver::Options options;
        options.linear_solver_type = ceres::DENSE_SCHUR;
        constexpr int kMaxIterations = 100;
        options.max_num_iterations = kMaxIterations;
        options.logging_type = ceres::SILENT;

        ceres::Solver::Summary summary;
        ceres::Solve(options, &ceres_problem, &summary);

        if (summary.termination_type != ceres::CONVERGENCE)
        {
            return std::nullopt;
        }

        return RefineResult{std::sqrt(summary.initial_cost / summary.num_residuals),
                            std::sqrt(summary.final_cost / summary.num_residuals)};
    }
}
