#include "algo/video_reconstructor.h"

#include <expected>
#include <iostream>
#include <ranges>

#include <fmt/format.h>

#include "algo/atlas.h"
#include "algo/scene_graph/scene_graph.h"

namespace algo
{
    namespace
    {
        std::vector<TrackID> RegisterTracks(const Eigen::Matrix3Xd &pts3d, const Descriptors &descriptors, SceneGraph *graph_ptr)
        {
            std::vector<TrackID> ids;
            ids.reserve(pts3d.cols());
            for (size_t i = 0; i < pts3d.cols(); i++)
            {
                TrackID id = graph_ptr->RegisterTrack(pts3d.col(i), descriptors.col(i).transpose());
                ids.push_back(id);
            }
            return ids;
        }

        void InsertNodeAndGeometry(const SceneNode &node,
                                   const Eigen::Matrix2Xd &pts2d,
                                   const Eigen::Matrix3Xd &pts3d,
                                   const Descriptors &descriptors,
                                   SceneGraph *graph_ptr)
        {
            graph_ptr->AddNode(node);
            std::vector<TrackID> track_ids = RegisterTracks(pts3d, descriptors, graph_ptr);
            for (size_t i = 0; i < track_ids.size(); i++)
            {
                graph_ptr->LinkObservation(node.Id(), track_ids[i], pts2d.col(i));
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

        std::unique_ptr<SceneGraph>
            graph = std::make_unique<SceneGraph>(std::make_unique<Atlas>());

        auto first_node_result = first_node_computer_.ComputeNode(intrinsics, frames_data, frames_match);
        if (!first_node_result.has_value())
        {
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        InsertNodeAndGeometry(first_node_result->node, first_node_result->pts2d, first_node_result->pts3d, first_node_result->descriptors, graph.get());

        return {};
    }

}