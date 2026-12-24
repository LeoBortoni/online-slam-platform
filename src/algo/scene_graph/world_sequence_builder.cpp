#include "algo/scene_graph/world_sequence_builder.h"

#include <optional>
#include <utility>

namespace algo
{
    WorldSequenceBuilder::WorldSequenceBuilder(const Intrinsics &intrinsics,
                                               NodeSequenceLocalizer &node_sequence_localizer,
                                               size_t world_min_init_tracks)
        : world_min_init_tracks_(world_min_init_tracks),
          intrinsics_(intrinsics),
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

        if (!initial_nodes || initial_nodes->tracks.size() < world_min_init_tracks_)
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
