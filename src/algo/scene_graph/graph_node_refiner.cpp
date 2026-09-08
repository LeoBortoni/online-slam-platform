#include "algo/scene_graph/graph_node_refiner.h"

#include <algorithm>
#include <deque>
#include <optional>
#include <ranges>
#include <vector>

#include <glog/logging.h>
#include <fmt/format.h>

namespace algo
{
    void GraphNodeRefiner::RefineGraphNode(SceneGraph *graph, const SceneNode &node)
    {
        PoseVariable node_pose{node.camera_pose, true};
        std::deque<PoseVariable> anchor_poses;

        std::vector<TrackID> track_ids;
        std::vector<Points> points;
        points.reserve(node.GetObservations().size());

        for (const FeatureObservation &node_obs : node.GetObservations())
        {
            Points point{track_services_.GetTrack(node_obs.track_id).pt3d, {}};
            point.observations.push_back({&node_pose, node_obs.pt2d});

            for (FrameID frame_id : graph->GetObservingFrames(node_obs.track_id))
            {
                if (frame_id == node.Id())
                {
                    continue;
                }

                const std::vector<FeatureObservation> &observations = graph->GetNode(frame_id).GetObservations();
                auto it = std::ranges::find(observations, node_obs.track_id, &FeatureObservation::track_id);

                if (it != observations.end())
                {
                    anchor_poses.emplace_back(graph->GetNode(frame_id).camera_pose, false);
                    point.observations.push_back({&anchor_poses.back(), it->pt2d});
                }
            }

            track_ids.push_back(node_obs.track_id);
            points.push_back(std::move(point));
        }

        std::optional<RefineResult> result = RefinePoints(points, intrinsics_);

        if (!result)
        {
            LOG(WARNING) << fmt::format("Local refinement failed at Frame {}", node.Id());
            return;
        }

        graph->UpdateNodePose(node.Id(), node_pose.Pose());

        for (size_t i = 0; i < track_ids.size(); ++i)
        {
            Track track = track_services_.GetTrack(track_ids[i]);
            track.pt3d = points[i].pt3d;
            track_services_.Update(track);
        }

        LOG(INFO) << fmt::format("Local BA: {} pts, {} obs | rms {:.3f} -> {:.3f}",
                                 points.size(),
                                 std::ranges::fold_left(points, size_t{0}, [](size_t total, const auto &point)
                                                        { return total + point.observations.size(); }),
                                 result->initial_rms, result->final_rms);
    }
}
