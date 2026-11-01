#include "algo/scene_graph/scene_graph_builder.h"

#include <optional>
#include <utility>

namespace algo
{
    SceneGraphBuilder::SceneGraphBuilder(const Intrinsics &intrinsics,
                                         FirstNodeComputer &first_node_computer,
                                         GraphSequencer &graph_sequencer)
        : intrinsics_(intrinsics),
          first_node_computer_(first_node_computer),
          graph_sequencer_(graph_sequencer)
    {
    }

    bool SceneGraphBuilder::Add(World &world, const FramesObsevationMatches &match)
    {
        if (!world.Empty())
        {
            return graph_sequencer_.Extend(world, match);
        }

        std::optional<FirstNodeComputer::InitialNodes> initial_nodes = first_node_computer_.ComputeNodes(intrinsics_, match);

        if (!initial_nodes)
        {
            return false;
        }

        world.AddNode(initial_nodes->node1);
        world.AddNode(initial_nodes->node2);

        for (NovelTrack &track : initial_nodes->tracks)
        {
            world.RegisterTrack(track.pt3d, std::move(track.observations));
        }

        return true;
    }
}
