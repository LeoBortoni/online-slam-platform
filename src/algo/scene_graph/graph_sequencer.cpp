#include "algo/scene_graph/graph_sequencer.h"

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/log_node_error.h"

namespace algo
{
    bool GraphSequencer::Extend(World &world, const FramesObsevationMatches &obs)
    {
        FrameID id_1 = obs.frame1_id;
        FrameID id_2 = obs.frame2_id;

        LOG(INFO) << fmt::format("Preparing sequence from Frame {} to Frame {}", id_1, id_2);

        const Node node_1 = world.GetNode(id_1);
        const Tracks node_1_tracks = world.GetTracksForNodes({id_1});

        std::optional<NodeSequenceComputer::NextResult> node_2_result = node_sequence_computer_.Next(node_1, node_1_tracks, obs);

        if (!node_2_result)
        {
            LOG(INFO) << fmt::format("Tracking lost at Frame {}", id_2);
            return false;
        }

        world.AddNode(node_2_result->node2);

        for (NovelTrack &novel_track : node_2_result->novel_tracks)
        {
            world.RegisterTrack(novel_track.pt3d, std::move(novel_track.observations));
        }

        if (local_refinement_enabled_)
        {
            graph_node_refiner_.RefineGraphNode(world, id_2);
        }

        const Node node_2 = world.GetNode(id_2);

        LOG(INFO) << fmt::format("--- Frame {} ---", id_2);
        LOG(INFO) << fmt::format("Tracks Observed: {}", node_2.observations.size());

        LogNodeReprojectionError(intrinsics_, node_2, world.GetTracksForNodes({id_2}));

        return true;
    }
}
