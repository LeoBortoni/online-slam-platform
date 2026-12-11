#include "algo/scene_graph/scene_graph_builder.h"

#include <optional>
#include <utility>

namespace algo
{
    SceneGraphBuilder::SceneGraphBuilder(const Intrinsics &intrinsics,
                                         GraphSequencer &graph_sequencer)
        : intrinsics_(intrinsics),
          graph_sequencer_(graph_sequencer)
    {
    }

    bool SceneGraphBuilder::Add(World &world, const FramesObsevationMatches &match)
    {
        if (!world.Empty())
        {
            return graph_sequencer_.Extend(world, match);
        }

        std::optional<InitialNodes> initial_nodes = ComputeFirstNodes(intrinsics_, match);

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
