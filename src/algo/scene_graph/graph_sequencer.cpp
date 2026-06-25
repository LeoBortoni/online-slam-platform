#include "algo/scene_graph/graph_sequencer.h"

#include <cassert>
#include <ranges>
#include <iostream>
#include <fmt/format.h>

#include "algo/log_node_error.h"

namespace algo
{
    GraphSequencer::SequenceResult GraphSequencer::BuildGraphSequence(
        std::span<const FramesObsevation> observations,
        SceneGraph *graph)
    {
        for (std::span<const FramesObsevation>::iterator it = observations.begin(); it != observations.end(); ++it)
        {
            const FramesObsevation &obs = *it;
            FrameID id_1 = obs.frame1_id;
            FrameID id_2 = obs.frame2_id;

            const SceneNode &node_1 = graph->GetNode(id_1);

            std::cout << fmt::format("[GraphSequencer] Preparing sequence from Frame {} to Frame {}", id_1, id_2) << std::endl;
            std::cout << fmt::format("[GraphSequencer] Input Match Feature Count: {}", obs.pts2d_1.cols()) << std::endl;

            std::optional<SceneNode> node_2_result = node_sequence_computer_.Next(
                node_1,
                obs);

            if (!node_2_result)
            {
                std::cout << fmt::format("[GraphSequencer] Tracking lost at Frame {}", id_2) << std::endl;
                return SequenceResult{it, false};
            }

            SceneNode node2 = std::move(node_2_result.value());

            graph->AddNode(node2);
            graph->AddCovisibilityEdge(node_1.Id(), node2.Id());

            std::cout << fmt::format("[GraphSequencer] --- Frame {} ---", id_2) << std::endl;
            std::cout << fmt::format("[GraphSequencer] Tracks Observed: {}", node2.GetObservations().size()) << std::endl;

            LogNodeReprojectionError(intrinsics_, node2, &track_repo_);
        }

        return SequenceResult{observations.end(), true};
    }
}