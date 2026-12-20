#include "algo/scene_graph/relocalizer.h"

#include <algorithm>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/odometry/pnp.h"

namespace algo
{
    namespace
    {
        std::vector<FrameID> TakeNBefore(std::vector<FrameID> ids, FrameID target_id, int n)
        {
            std::sort(ids.begin(), ids.end());
            auto first_not_smaller = std::ranges::lower_bound(ids, target_id);
            return std::ranges::subrange(ids.begin(), first_not_smaller) |
                   std::views::reverse |
                   std::views::take(n) |
                   std::ranges::to<std::vector<FrameID>>();
        }

        ImageFeatures FromTracks(const std::map<TrackID, Observation> &obs, const std::vector<TrackID> &track_ids)
        {
            ImageFeatures imf;
            imf.feature_pts.reserve(track_ids.size());
            imf.descriptors.reserve(track_ids.size());

            for (auto id : track_ids)
            {
                imf.feature_pts.push_back(FeaturePoint{.x = obs.at(id).pt2d.x(), .y = obs.at(id).pt2d.y()});
                imf.descriptors.push_back(obs.at(id).descriptor);
            }

            return imf;
        }

        struct Problem
        {
            struct Item
            {
                TrackID track_id;
                Eigen::Vector2d pt2d;
                Eigen::Vector3d pt3d;
                Descriptor descriptor;
            };
            std::vector<Item> items;
        };

        Problem BuildPnPProblem(const ImageFeatures &ref_if,
                                const World &world,
                                const std::vector<FrameID> &n_previous,
                                const IFeaturesMatcher &matcher)
        {
            Problem problem;

            for (FrameID prev_id : n_previous)
            {
                Node prev = world.GetNode(prev_id);
                auto track_ids = prev.observations | std::views::keys | std::ranges::to<std::vector<TrackID>>();
                ImageFeatures prev_if = FromTracks(prev.observations, track_ids);
                Tracks prev_tracks = world.GetTracks(track_ids);
                std::vector<FeatureMatch> matches = matcher.GetMatch(ref_if, prev_if);

                for (const FeatureMatch &match : matches)
                {
                    FeaturePoint fp = ref_if.feature_pts[match.feature_1_idx];
                    TrackID track_id = track_ids[match.feature_2_idx];
                    problem.items.push_back({.track_id = track_id,
                                             .pt2d = Eigen::Vector2d(fp.x, fp.y),
                                             .pt3d = prev_tracks.at(track_id).pt3d,
                                             .descriptor = ref_if.DescriptorAt(match.feature_1_idx)});
                }

                LOG(INFO) << fmt::format("Relocalization against Node {}: {} matches over {} tracks", prev_id, matches.size(), track_ids.size());
            }

            LOG(INFO) << fmt::format("Relocalization problem: {} 3D-2D pairs from {} nodes", problem.items.size(), n_previous.size());

            return problem;
        }

        std::optional<PnPSolution> SolvePnPProblem(const Intrinsics &intrinsics, const Problem &pnp_problem)
        {
            Eigen::Matrix2Xd pts2d(2, pnp_problem.items.size());
            Eigen::Matrix3Xd pts3d(3, pnp_problem.items.size());

            for (Eigen::Index i = 0; const auto &item : pnp_problem.items)
            {
                pts2d.col(i) = item.pt2d;
                pts3d.col(i) = item.pt3d;
                ++i;
            }

            std::optional<PnPSolution> pnp_solution = SolvePnP(intrinsics, pts2d, pts3d);

            if (pnp_solution.has_value())
            {
                LOG(INFO) << fmt::format("Relocalization PnP solution: {}/{} inliers, Reprojection Error: mean = {:.2f}, std = {:.2f}",
                                         pnp_solution->inliers.size(), pnp_problem.items.size(), pnp_solution->mean_err, pnp_solution->std_err);
            }

            return pnp_solution;
        }

        Node BuildNode(FrameID frame_id, const Problem &pnp_problem, const PnPSolution &pnp_solution)
        {
            Node node{.id = frame_id, .pose = CameraPose(pnp_solution.T, pnp_solution.R), .observations = {}};

            for (size_t inlier : pnp_solution.inliers)
            {
                const Problem::Item &item = pnp_problem.items[inlier];
                Observation obs{.id = frame_id, .pt2d = item.pt2d, .descriptor = item.descriptor};
                node.observations.insert_or_assign(item.track_id, std::move(obs));
            }

            const Eigen::Vector3d centre = node.pose.CentreInWorld();
            LOG(INFO) << fmt::format("Relocalization Node {}: {} tracks observed, centre ({:.2f}, {:.2f}, {:.2f})",
                                     node.id, node.observations.size(), centre.x(), centre.y(), centre.z());

            return node;
        }
    }

    Relocalizer::Relocalizer(const Intrinsics &intrinsics, IFeaturesMatcher &matcher, GraphNodeRefiner &node_refiner, size_t min_new_obs)
        : min_new_obs_(min_new_obs), intrinsics_(intrinsics), matcher_(matcher), node_refiner_(node_refiner) {}

    bool Relocalizer::Relocalize(World &world, const FrameData &reference, const FrameData &candidate)
    {
        constexpr int kNeightbours = 4;
        std::vector<FrameID> n_previous = TakeNBefore(world.ListAllNodes(), candidate.id, kNeightbours);

        Problem pnp_problem = BuildPnPProblem(candidate.frame_features, world, n_previous, matcher_);
        std::optional<PnPSolution> pnp_solution = SolvePnPProblem(intrinsics_, pnp_problem);

        if (!pnp_solution.has_value())
        {
            LOG(INFO) << fmt::format("Relocalization failed at Frame {}: no PnP solution", candidate.id);
            return false;
        }

        Node new_node = BuildNode(candidate.id, pnp_problem, *pnp_solution);

        // The same track can be matched from several nodes, so the inliers are more than the observations.
        if (new_node.observations.size() < min_new_obs_)
        {
            LOG(INFO) << fmt::format("Relocalization failed at Frame {}: less than {} tracks observed", candidate.id, min_new_obs_);
            return false;
        }

        world.AddNode(new_node);
        node_refiner_.RefineGraphNode(world, candidate.id);

        return true;
    }
}
