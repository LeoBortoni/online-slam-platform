#pragma once

#include <expected>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/first_node_computer.h"
#include "algo/scene_graph/graph_sequencer.h"

namespace algo
{
    class VideoReconstructor
    {
    public:
        enum class Error
        {
            kLostTrack,
            KImpossibleToInitialize,
            kInternal
        };

        VideoReconstructor(FirstNodeComputer &first_node_computer, GraphSequencer &graph_sequencer) : first_node_computer_(first_node_computer), graph_sequencer_(graph_sequencer) {}

        std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error> Reconstruct(const Intrinsics &intrinsics,
                                                                                          const std::vector<FrameData> &frames_data,
                                                                                          const std::vector<FrameMatch> &frames_match);

    private:
        FirstNodeComputer &first_node_computer_;
        GraphSequencer &graph_sequencer_;
    };
}