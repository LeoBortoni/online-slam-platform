#include "algo/video_reconstructor.h"

#include <expected>
#include <iostream>
#include <ranges>
#include <algorithm>
#include <span>

#include <fmt/format.h>

#include "algo/atlas.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/metrics/reproj_error.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "algo/log_node_error.h"
#include "algo/core.h"

namespace algo
{
    std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error>
    VideoReconstructor::Reconstruct(const Intrinsics &intrinsics,
                                    const std::vector<FramesObsevation> &observations)
    {
        if (observations.empty())
        {
            std::cout << "[VideoReconstructor] Observations array is empty." << std::endl;
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        auto first_node_result = first_node_computer_.ComputeNode(intrinsics, observations);

        if (!first_node_result.has_value())
        {
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        auto graph = graph_factory_.Create();
        graph->AddNode(first_node_result.value());

        LogNodeReprojectionError(intrinsics, first_node_result.value(), &track_repo_);

        auto second_match_it = std::ranges::find(observations, first_node_result.value().Id(), &FramesObsevation::frame1_id);

        if (second_match_it == observations.end())
        {
            return std::move(graph);
        }

        auto remaining_matches = std::span<const FramesObsevation>(second_match_it, observations.end());

        auto sequence_result = graph_sequencer_.BuildGraphSequence(
            remaining_matches,
            graph.get());

        if (!sequence_result.completed)
        {
            auto abort_index = static_cast<size_t>(std::distance(remaining_matches.begin(), sequence_result.stopped_it));
            auto failed_id1 = sequence_result.stopped_it->frame1_id;
            auto failed_id2 = sequence_result.stopped_it->frame2_id;

            std::cout << fmt::format("[VideoReconstructor] Warning: Graph sequence aborted prematurely at remaining match index {} (Frame1: {}, Frame2: {}).",
                                     abort_index, failed_id1, failed_id2)
                      << std::endl;
        }

        return std::move(graph);
    }
}