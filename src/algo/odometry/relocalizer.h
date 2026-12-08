#pragma once

#include "algo/intrinsics.h"
#include "algo/scene_graph/world.h"
#include "algo/contracts/i_features_matcher.h"

namespace algo
{
    class Relocalizer
    {
    public:
        Relocalizer(const Intrinsics &intrinsics, IFeaturesMatcher &matcher);

        bool Relocalize(World &world, const FrameData &frame_data)
        {
            return false;
        }

    private:
        const Intrinsics &intrinsics_;
        IFeaturesMatcher &matcher_;
    };
}
