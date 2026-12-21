#include "algo/scene_graph/world_sequence_builder.h"

#include <optional>
#include <utility>

namespace algo
{
    WorldSequenceBuilder::WorldSequenceBuilder(const Intrinsics &intrinsics,
                                               NodeSequenceLocalizer &node_sequence_localizer)
        : intrinsics_(intrinsics),
          node_sequence_localizer_(node_sequence_localizer)
    {
    }

    bool WorldSequenceBuilder::Add(World &world, const FramesObsevationMatches &match)
    {
        if (!world.Empty())
        {
            return node_sequence_localizer_.LocalizeSequence(world, match);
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
