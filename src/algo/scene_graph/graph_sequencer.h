#pragma once

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/scene_graph/node_sequence_computer.h"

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

        GraphSequencer(const Intrinsics &intrinsics, NodeSequenceComputer &node_sequence_computer)
            : node_sequence_computer_(node_sequence_computer),
              intrinsics_(intrinsics) {}

        SequenceResult BuildGraphSequence(std::span<const FrameMatch> matches,
                                          std::span<const FrameData> frames_data,
                                          SceneGraph *graph);

    private:
        NodeSequenceComputer &node_sequence_computer_;
        const Intrinsics intrinsics_;
    };
}