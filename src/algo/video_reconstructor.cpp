#include "algo/video_reconstructor.h"

#include <expected>
#include <iostream>
#include <ranges>
#include <algorithm>

#include <fmt/format.h>

#include "algo/atlas.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/metrics/reproj_error.h"
#include "algo/fetch_image_features.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "algo/log_node_error.h"

namespace algo
{
    namespace
    {
        void RegisterFirstNodeTracks(SceneNode &node,
                                     const Eigen::Matrix3Xd &pts3d,
                                     const std::vector<FeatureIdx> &inliers,
                                     const std::vector<FrameData> &frames_data,
                                     TrackRepository &track_repo)
        {
            ImgPointsAndDescriptors img_features = FetchImageFeatures(node.Id(), frames_data, inliers).value();
            std::vector<TrackID> track_ids = track_repo.RegisterTracks(pts3d, img_features.descriptors);

            for (size_t i = 0; i < track_ids.size(); i++)
            {
                FeatureObservation obs;
                obs.track_id = track_ids[i];
                obs.pt2d = img_features.pts2d.col(i);
                obs.frame_id = node.Id();
                obs.frame_feature_idx = inliers[i];
                node.AddObservation(obs);
            }
        }
    }

    std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error>
    VideoReconstructor::Reconstruct(const Intrinsics &intrinsics,
                                    const std::vector<FrameData> &frames_data,
                                    const std::vector<FrameMatch> &frames_match)
    {
        if (frames_data.size() < 2 || frames_match.size() < 2 || (frames_match.size() + 1) != frames_data.size())
        {
            std::cout << fmt::format("[VideoReconstructor] FrameData[] size: {}, FrameMatch[] size: {}", frames_data.size(), frames_match.size()) << std::endl;
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        auto first_node_result = first_node_computer_.ComputeNode(intrinsics, frames_data, frames_match);
        if (!first_node_result.has_value())
        {
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        RegisterFirstNodeTracks(first_node_result->node,
                                first_node_result->pts3d,
                                first_node_result->inliers_img_features,
                                frames_data,
                                track_repo_);

        std::unique_ptr<SceneGraph> graph = graph_factory_.Create();
        graph->AddNode(first_node_result->node);

        LogNodeReprojectionError(intrinsics, first_node_result->node, &track_repo_);

        auto second_match_it = std::ranges::find(frames_match, first_node_result->node.Id(), &FrameMatch::query_frame);
        if (second_match_it == frames_match.end())
        {
            return std::move(graph);
        }
        std::span<const FrameMatch> remaining_matches(second_match_it, frames_match.end());

        GraphSequencer::SequenceResult sequence_result = graph_sequencer_.BuildGraphSequence(
            remaining_matches,
            frames_data,
            graph.get());

        if (!sequence_result.completed)
        {
            size_t abort_index = static_cast<size_t>(std::distance(remaining_matches.begin(), sequence_result.stopped_it));
            FrameID failed_query_id = sequence_result.stopped_it->query_frame;
            FrameID failed_train_id = sequence_result.stopped_it->train_frame;

            std::cout << fmt::format("[VideoReconstructor] Warning: Graph sequence aborted prematurely at remaining match index {} (Query Frame: {}, Train Frame: {}).",
                                     abort_index, failed_query_id, failed_train_id)
                      << std::endl;
        }

        return std::move(graph);
    }
}