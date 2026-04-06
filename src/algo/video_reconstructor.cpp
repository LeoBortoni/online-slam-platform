#include "algo/video_reconstructor.h"

#include <expected>
#include <iostream>

#include <fmt/format.h>

#include "algo/atlas.h"
#include "algo/scene_graph/scene_graph.h"

namespace algo
{
    namespace
    {
        SceneNode &ComputeFirstNode()
        {
            int i = 0;
            do
            {
                FrameID curr = frames_data[i].id;
                FrameID next = frames_data[i + 1].id;
                FrameMatch match = frames_match[i];
                if (match.query_frame != curr || match.train_frame != next)
                {
                    std::cout << fmt::format("FrameIds mismatch: {} and {}, match is {} and {}", curr, next, match.query_frame, match.train_frame) << std::endl;
                }
                geometry_initializer_.EstimateRelativeGeometry(intrinsics, frames_data[i], frames_data[i + 1], );
            } while (i < frames_data.size());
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

        return {};
    }

}