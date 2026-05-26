#pragma once

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/track/track_repository.h"

namespace algo
{
    class GraphSequencer
    {
    public:
        struct SequenceResult
        {
            std::span<const FrameMatch>::iterator stopped_it;
            bool completed;
        };

        GraphSequencer(const Intrinsics &intrinsics, NodeSequenceComputer &node_sequence_computer, TrackRepository &track_repo)
            : node_sequence_computer_(node_sequence_computer),
              intrinsics_(intrinsics),
              track_repo_(track_repo) {}

        SequenceResult BuildGraphSequence(std::span<const FrameMatch> matches,
                                          std::span<const FrameData> frames_data,
                                          SceneGraph *graph);

    private:
        const Intrinsics intrinsics_;
        NodeSequenceComputer &node_sequence_computer_;
        TrackRepository &track_repo_;
    };
}