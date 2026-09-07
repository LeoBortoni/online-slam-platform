#include "algo/video_reconstructor.h"

#include <expected>
#include <ranges>
#include <algorithm>
#include <span>

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/scene_graph/scene_graph.h"
#include "algo/metrics/reproj_error.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "algo/log_node_error.h"
#include "algo/core.h"

namespace algo
{
    std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error>
    VideoReconstructor::Reconstruct(const Intrinsics &intrinsics,
                                    const std::vector<FramesObsevationMatches> &observations)
    {
        if (observations.empty())
        {
            LOG(INFO) << "Observations array is empty.";
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        auto initial_nodes_result = first_node_computer_.ComputeNodes(intrinsics, observations);

        if (!initial_nodes_result.has_value())
        {
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        const SceneNode &node1 = initial_nodes_result->node1;
        const SceneNode &node2 = initial_nodes_result->node2;

        auto graph = graph_factory_.Create();
        graph->AddNode(node1);
        graph->AddNode(node2);

        std::vector<CovisibilityEdge> covisibility_edges = ComputeEdges(*graph, node2);
        graph->AddCovisibilityEdges(node2.Id(), covisibility_edges);

        LogNodeReprojectionError(intrinsics, node1, &track_services_);
        LogNodeReprojectionError(intrinsics, node2, &track_services_);

        auto second_match_it = std::ranges::find(observations, node2.Id(), &FramesObsevationMatches::frame1_id);

        if (second_match_it == observations.end())
        {
            return std::move(graph);
        }

        auto remaining_matches = std::span<const FramesObsevationMatches>(second_match_it, observations.end());

        auto sequence_result = graph_sequencer_.BuildGraphSequence(
            remaining_matches,
            graph.get());

        if (!sequence_result.completed)
        {
            auto abort_index = static_cast<size_t>(std::distance(remaining_matches.begin(), sequence_result.stopped_it));
            auto failed_id1 = sequence_result.stopped_it->frame1_id;
            auto failed_id2 = sequence_result.stopped_it->frame2_id;

            LOG(INFO) << fmt::format("Warning: Graph sequence aborted prematurely at remaining match index {} (Frame1: {}, Frame2: {}).",
                                     abort_index, failed_id1, failed_id2);
        }

        return std::move(graph);
    }
}