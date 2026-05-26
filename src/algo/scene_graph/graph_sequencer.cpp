#include "algo/scene_graph/graph_sequencer.h"

#include <cassert>

#include "algo/fetch_image_features.h"

namespace algo
{
    namespace
    {
        std::pair<FrameID, FrameID> FrameDataIndicesFromMatch(const FrameMatch &match, std::span<const FrameData> fds)
        {
            auto it1 = std::ranges::find(fds, match.query_frame, &FrameData::id);
            assert(it1 != fds.end());
            auto it2 = std::ranges::find(std::next(it1), fds.end(), match.train_frame, &FrameData::id);
            assert(it2 != fds.end());
            return std::make_pair(std::distance(fds.begin(), it1), std::distance(fds.begin(), it2));
        }
    }

    GraphSequencer::SequenceResult GraphSequencer::BuildGraphSequence(
        std::span<const FrameMatch> matches,
        std::span<const FrameData> frames_data,
        SceneGraph *graph)
    {
        for (std::span<const FrameMatch>::iterator it = matches.begin(); it != matches.end(); ++it)
        {
            const FrameMatch &match = *it;
            std::pair<FrameID, FrameID> indices = FrameDataIndicesFromMatch(match, frames_data);

            const FrameData &fd_1 = frames_data[indices.first];
            const FrameData &fd_2 = frames_data[indices.second];
            const SceneNode &node_1 = graph->GetNode(fd_1.id);

            std::vector<Track> node_1_tracks;
            node_1_tracks.reserve(node_1.observations.size());
            std::ranges::transform(node_1.observations, std::back_inserter(node_1_tracks), [&graph](const FeatureObservation &obs)
                                   { return graph->GetTrack(obs.track_id); });

            std::optional<NodeSequenceComputer::Result> node_2_result = node_sequence_computer_.Next(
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

            for (const FeatureObservation &obs : node_2_result->tracked_observations)
            {
                graph->LinkObservationToNode(node_2_result->node.Id(), obs);
            }

            if (node_2_result->pts3d.cols() > 0)
            {
                std::optional<ImgPointsAndDescriptors> opt_img_features = FetchImageFeatures(fd_2.id, frames_data, node_2_result->features_indexes);
                assert(opt_img_features.has_value());
                auto &[pts2d, descriptors] = opt_img_features.value();

                InsertNodeAndGeometry(
                    node_2_result->node,
                    pts2d,
                    node_2_result->pts3d,
                    descriptors,
                    node_2_result->features_indexes,
                    graph);
            }

            graph->AddCovisibilityEdge(node_1.Id(), node_2_result->node.Id());

            LogNodeReprojectionError(intrinsics_, graph, node_2_result->node.Id());
        }

        return SequenceResult{matches.end(), true};
    }
}