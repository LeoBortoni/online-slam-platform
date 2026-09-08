#include "algo/scene_graph/graph_sequencer.h"

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/log_node_error.h"

namespace algo
{
    void GraphSequencer::ApplyDescriptorUpdate(const SceneGraph &graph, const SceneNode &node)
    {
        for (const FeatureObservation &obs : node.GetObservations())
        {
            Track track = track_services_.GetTrack(obs.track_id);
            track.representative_descriptor = descriptor_updater_.UpdateDescriptor(graph, track);
            track_services_.Update(track);
        }
    }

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

            std::optional<NodeSequenceComputer::NextResult> node_2_result = node_sequence_computer_.Next(node_1, obs);

            if (!node_2_result)
            {
                LOG(INFO) << fmt::format("Tracking lost at Frame {}", id_2);
                return SequenceResult{it, false};
            }

            NodeSequenceComputer::NextResult result = std::move(node_2_result.value());
            SceneNode node2 = std::move(result.node2);

            graph->AddNode(node2);

            for (const FeatureObservation &node1_obs : result.node1_new_observations)
            {
                graph->AddObservation(id_1, node1_obs);
            }

            ApplyDescriptorUpdate(*graph, node2);

            std::vector<CovisibilityEdge> covisibility_edges = ComputeEdges(*graph, node2);
            graph->AddCovisibilityEdges(node2.Id(), covisibility_edges);

            if (local_refinement_enabled_)
            {
                graph_node_refiner_.RefineGraphNode(graph, graph->GetNode(node2.Id()));
            }

            LOG(INFO) << fmt::format("--- Frame {} ---", id_2);
            LOG(INFO) << fmt::format("Tracks Observed: {}", node2.GetObservations().size());
            LOG(INFO) << fmt::format("Covisibility Edges: {}", covisibility_edges.size());

            LogNodeReprojectionError(intrinsics_, node2, &track_services_);
        }

        return SequenceResult{observations.end(), true};
    }
}