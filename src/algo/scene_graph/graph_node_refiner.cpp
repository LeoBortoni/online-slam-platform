#include "algo/scene_graph/graph_node_refiner.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <vector>

#include <glog/logging.h>
#include <fmt/format.h>

namespace algo
{
    namespace
    {
        Nodes GetNodeAnchors(const World &world, const Tracks &tracks, FrameID node_id)
        {
            std::vector<FrameID> anchor_ids;
            for (const auto &[track_id, track] : tracks)
            {
                // copy all that are not the current node
                std::ranges::copy_if(track.observers, std::back_inserter(anchor_ids), [&](FrameID frame_id)
                                     { return frame_id != node_id; });
            }
            return world.GetNodes(anchor_ids);
        }

        struct RefinementProblem
        {
            std::map<FrameID, PoseVariable> poses;
            std::vector<TrackID> track_ids;
            std::vector<Points> points;
        };

        RefinementProblem BuildRefinementProblem(const Node &node, const Tracks &tracks, const Nodes &anchors)
        {
            RefinementProblem problem;
            auto pt2d_from = [&anchors](FrameID node_id, TrackID track_id) -> Eigen::Vector2d
            {
                return anchors.at(node_id).observations.at(track_id).pt2d;
            };

            auto add_poses = [&]()
            {
                problem.poses.try_emplace(node.id, node.pose, true);
                for (const auto &[anchor_id, anchor] : anchors)
                {
                    problem.poses.try_emplace(anchor_id, anchor.pose, false);
                }
            };

            auto anchor_observations = [&](const Track &track) -> std::vector<PointObservation>
            {
                std::vector<PointObservation> observations;
                for (FrameID frame_id : track.observers)
                {
                    if (frame_id == node.id)
                    {
                        continue;
                    }

                    observations.push_back({&problem.poses.at(frame_id), pt2d_from(frame_id, track.id)});
                }
                return observations;
            };

            auto add_points = [&]()
            {
                for (const auto &[track_id, node_obs] : node.observations)
                {
                    const Track &track = tracks.at(track_id);
                    Points point{track.pt3d, {}};
                    point.observations.push_back({&problem.poses.at(node.id), node_obs.pt2d});
                    point.observations.append_range(anchor_observations(track));

                    problem.track_ids.push_back(track_id);
                    problem.points.push_back(std::move(point));
                }
            };

            add_poses();
            add_points();
            return problem;
        }

        void CommitNode(World &world, const Node &node, const PoseVariable &node_pose)
        {
            Node refined_node = node;
            refined_node.pose = node_pose.Pose();
            world.UpdateNode(refined_node);
        }

        void CommitTracks(World &world, const std::vector<TrackID> &track_ids, const std::vector<Points> &points)
        {
            for (const auto &[track_id, point] : std::views::zip(track_ids, points))
            {
                Track track = world.GetTrack(track_id);
                track.pt3d = point.pt3d;
                world.UpdateTrack(track);
            }
        }

        void LogRefinement(const std::vector<Points> &points, const RefineResult &result)
        {
            LOG(INFO) << fmt::format("Local BA: {} pts, {} obs | rms {:.3f} -> {:.3f}",
                                     points.size(),
                                     std::ranges::fold_left(points, size_t{0}, [](size_t total, const Points &point)
                                                            { return total + point.observations.size(); }),
                                     result.initial_rms, result.final_rms);
        }
    }

    void GraphNodeRefiner::RefineGraphNode(World &world, FrameID node_id)
    {
        const Node node = world.GetNode(node_id);
        const Tracks tracks = world.GetTracksForNodes({node_id});
        const Nodes node_anchors = GetNodeAnchors(world, tracks, node_id);
        RefinementProblem problem = BuildRefinementProblem(node, tracks, node_anchors);

        std::optional<RefineResult> result = RefinePoints(problem.points, intrinsics_);
        if (!result)
        {
            LOG(WARNING) << fmt::format("Local refinement failed at Frame {}", node_id);
            return;
        }

        CommitNode(world, node, problem.poses.at(node_id));
        CommitTracks(world, problem.track_ids, problem.points);
        LogRefinement(problem.points, *result);
    }
}
