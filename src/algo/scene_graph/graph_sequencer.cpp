#include "algo/scene_graph/graph_sequencer.h"

#include <ranges>
#include <algorithm>

#include <fmt/format.h>

#include <algo/scene_graph/scene_graph.h>
#include <algo/core.h>
#include <algo/fetch_image_features.h>

namespace algo
{

    namespace
    {
        std::pair<size_t, size_t> FrameDataIndicesFromMatch(const FrameMatch &match, std::span<const FrameData> fds)
        {
            auto it1 = std::ranges::find(fds, match.query_frame, &FrameData::id);
            assert(it1 != fds.end());
            auto it2 = std::ranges::find(std::next(it1), fds.end(), match.train_frame, &FrameData::id);
            assert(it2 != fds.end());
            return std::make_pair(std::distance(fds.begin(), it1), std::distance(fds.begin(), it2));
        }
    }

    GraphSequencer::SequenceResult GraphSequencer::BuildGraphSequence(
        std::vector<FrameMatch>::const_iterator match_begin,
        std::vector<FrameMatch>::const_iterator match_end,
        std::span<const FrameData> frames_data,
        SceneGraph *graph)
    {
        for (auto it = match_begin; it != match_end; ++it)
        {
            const auto &match = *it;
            auto [frame_idx1, frame_idx2] = FrameDataIndicesFromMatch(match, frames_data);

            const auto &fd_1 = frames_data[frame_idx1];
            const auto &fd_2 = frames_data[frame_idx2];
            const auto &node_1 = graph->GetNode(fd_1.id);

            auto node_1_tracks = std::vector<Track>();
            node_1_tracks.reserve(node_1.observations.size());

            for (const auto &obs : node_1.observations)
            {
                node_1_tracks.push_back(graph->GetTrack(obs.track_id));
            }

            auto node_2_result = node_sequence_computer_.Next(
                node_1,
                fd_1.frame_features,
                fd_2.frame_features,
                match,
                node_1_tracks);

            if (!node_2_result)
            {
                return SequenceResult{it, false};
            }

            graph->AddNode(node_2_result->node);

            for (const auto &[track_id, feature_idx] : node_2_result->tracked_inliers)
            {
                FeatureObservation obs;
                obs.frame_id = node_2_result->node.Id();
                obs.track_id = track_id;
                obs.frame_feature_idx = feature_idx;
                obs.pt2d = Eigen::Vector2d(fd_2.frame_features.feature_pts[feature_idx].x,
                                           fd_2.frame_features.feature_pts[feature_idx].y);

                graph->LinkObservationToNode(node_2_result->node.Id(), obs);
            }

            if (node_2_result->pts3d.cols() > 0)
            {
                auto opt_img_features = FetchImageFeatures(fd_2.id, frames_data, node_2_result->features_indexes);
                assert(opt_img_features.has_value());
                auto img_features = opt_img_features.value();

                InsertNodeAndGeometry(
                    node_2_result->node,
                    img_features.pts2d,
                    node_2_result->pts3d,
                    img_features.descriptors,
                    node_2_result->features_indexes,
                    graph);
            }

            graph->AddCovisibilityEdge(node_1.Id(), node_2_result->node.Id());

            LogNodeReprojectionError(intrinsics_, graph, node_2_result->node.Id());
        }

        return SequenceResult{match_end, true};
    }
}
