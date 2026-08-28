#include "algo/scene_graph/graph_sequencer.h"

#include <cassert>
#include <ranges>
#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/log_node_error.h"

namespace algo
{
    GraphSequencer::SequenceResult GraphSequencer::BuildGraphSequence(
        std::span<const FramesObsevationMatches> observations,
        SceneGraph *graph)
    {
        for (std::span<const FramesObsevationMatches>::iterator it = observations.begin(); it != observations.end(); ++it)
        {
            const FramesObsevationMatches &obs = *it;
            FrameID id_1 = obs.frame1_id;
            FrameID id_2 = obs.frame2_id;

            const SceneNode &node_1 = graph->GetNode(id_1);

            LOG(INFO) << fmt::format("Preparing sequence from Frame {} to Frame {}", id_1, id_2);

            std::optional<SceneNode> node_2_result = node_sequence_computer_.Next(node_1, obs);

            if (!node_2_result)
            {
                LOG(INFO) << fmt::format("Tracking lost at Frame {}", id_2);
                return SequenceResult{it, false};
            }

            SceneNode node2 = std::move(node_2_result.value());

            graph->AddNode(node2);
            graph->AddCovisibilityEdge(node_1.Id(), node2.Id());

            LOG(INFO) << fmt::format("--- Frame {} ---", id_2);
            LOG(INFO) << fmt::format("Tracks Observed: {}", node2.GetObservations().size());

            LogNodeReprojectionError(intrinsics_, node2, &track_repo_);
        }

        return SequenceResult{observations.end(), true};
    }
}