#pragma once

#include <optional>
#include <map>

#include "algo/core.h"
#include "algo/intrinsics.h"

namespace algo
{

    struct LocalizationProblem
    {
        struct Item
        {
            TrackID track_id;
            Eigen::Vector2d pt2d;
            Eigen::Vector3d pt3d;
            Descriptor descriptor;
        };
        FrameID frame_id;
        std::vector<Item> items;
    };

    struct Localization
    {
        CameraPose pose;
        std::map<TrackID, Observation> observations;
    };

    std::optional<Localization> Localize(const Intrinsics &intrinsics, const LocalizationProblem &problem);
}
