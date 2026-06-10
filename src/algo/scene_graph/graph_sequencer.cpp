#include "algo/scene_graph/graph_sequencer.h"

#include <cassert>
#include <ranges>
#include <iostream>
#include <fmt/format.h>

#include "algo/fetch_image_features.h"
#include "algo/log_node_error.h"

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
            node_1_tracks.reserve(node_1.GetObservations().size());
            std::ranges::transform(node_1.GetObservations(), std::back_inserter(node_1_tracks), [this](const FeatureObservation &obs)
                                   { return this->track_repo_.GetTrack(obs.track_id); });

            std::cout << fmt::format("[GraphSequencer] Preparing sequence from Frame {} to Frame {}", fd_1.id, fd_2.id) << std::endl;
            std::cout << fmt::format("[GraphSequencer] Node {} Track Capacity: {}", fd_1.id, node_1_tracks.size()) << std::endl;
            std::cout << fmt::format("[GraphSequencer] Input Match Feature Count: {}", match.features_match.size()) << std::endl;

            std::optional<NodeSequenceComputer::Result> node_2_result = node_sequence_computer_.Next(
                node_1,
                fd_1.frame_features,
                fd_2.frame_features,
                match,
                node_1_tracks);

            if (!node_2_result)
            {
                std::cout << fmt::format("[GraphSequencer] Tracking lost at Frame {}", fd_2.id) << std::endl;
                return SequenceResult{it, false};
            }

            SceneNode &node2 = node_2_result->node;
            std::vector<FeatureIdx> &feature_idxs2 = node_2_result->features_indexes;
            Eigen::Matrix3Xd &novel_pts3d = node_2_result->pts3d;

            if (novel_pts3d.cols() > 0)
            {
                const auto [pts2d, descriptors] = FetchImageFeatures(fd_2.id, frames_data, feature_idxs2).value();

                std::vector<TrackID> track_ids = track_repo_.RegisterTracks(novel_pts3d, descriptors);
                for (size_t i = 0; i < track_ids.size(); i++)
                {
                    FeatureObservation obs;
                    obs.track_id = track_ids[i];
                    obs.pt2d = pts2d.col(i);
                    obs.frame_id = node2.Id();
                    obs.frame_feature_idx = feature_idxs2[i];
                    node2.AddObservation(obs);
                }
            }

            graph->AddNode(node2);
            graph->AddCovisibilityEdge(node_1.Id(), node2.Id());

            std::cout << fmt::format("[GraphSequencer] --- Frame {} ---", fd_2.id) << std::endl;
            std::cout << fmt::format("[GraphSequencer] Tracks Observed: {}", node2.GetObservations().size()) << std::endl;
            std::cout << fmt::format("[GraphSequencer] Novel Tracks: {}", novel_pts3d.cols()) << std::endl;

            LogNodeReprojectionError(intrinsics_, node2, &track_repo_);
        }

        return SequenceResult{matches.end(), true};
    }
}