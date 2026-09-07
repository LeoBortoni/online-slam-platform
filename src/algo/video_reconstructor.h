#pragma once

#include <expected>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/first_node_computer.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "algo/core.h"
#include "algo/frames_observation.h"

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

        VideoReconstructor(FirstNodeComputer &first_node_computer,
                           GraphSequencer &graph_sequencer,
                           SceneGraphFactory &graph_factory,
                           TrackServices &track_services) : first_node_computer_(first_node_computer),
                                                          graph_sequencer_(graph_sequencer),
                                                          graph_factory_(graph_factory),
                                                          track_services_(track_services) {}

        std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error> Reconstruct(const Intrinsics &intrinsics,
                                                                                          const std::vector<FramesObsevationMatches> &observations);

    private:
        FirstNodeComputer &first_node_computer_;
        GraphSequencer &graph_sequencer_;
        SceneGraphFactory &graph_factory_;
        TrackServices &track_services_;
    };
}