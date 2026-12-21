#include "algo/scene_graph/localizer.h"

#include <Eigen/Core>
#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/odometry/pnp.h"

namespace algo
{
    std::optional<Localization> Localize(const Intrinsics &intrinsics, const LocalizationProblem &problem)
    {
        Eigen::Matrix2Xd pts2d(2, problem.items.size());
        Eigen::Matrix3Xd pts3d(3, problem.items.size());

        for (Eigen::Index i = 0; const auto &item : problem.items)
        {
            pts2d.col(i) = item.pt2d;
            pts3d.col(i) = item.pt3d;
            ++i;
        }

        std::optional<PnPSolution> pnp_solution = SolvePnP(intrinsics, pts2d, pts3d);

        if (!pnp_solution.has_value())
        {
            return std::nullopt;
        }

        LOG(INFO) << fmt::format("Localization PnP solution: {}/{} inliers, Reprojection Error: mean = {:.2f}, std = {:.2f}",
                                 pnp_solution->inliers.size(), problem.items.size(), pnp_solution->mean_err, pnp_solution->std_err);

        std::map<TrackID, Observation> observations;
        for (size_t inlier : pnp_solution->inliers)
        {
            const LocalizationProblem::Item &item = problem.items[inlier];
            Observation obs{.id = problem.frame_id, .pt2d = item.pt2d, .descriptor = item.descriptor};
            observations.insert_or_assign(item.track_id, std::move(obs));
        }

        LOG(INFO) << fmt::format("Localization Node {}: {} tracks observed",
                                 problem.frame_id, observations.size());

        CameraPose pose(pnp_solution->T, pnp_solution->R);
        return Localization{.pose = pose, .observations = observations};
    }
}