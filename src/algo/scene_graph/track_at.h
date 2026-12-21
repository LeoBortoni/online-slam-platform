#pragma once

#include <algorithm>
#include <optional>

#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{
    inline std::optional<TrackID> TrackAt(const Node &node, const Eigen::Vector2d &pt2d)
    {
        constexpr double kSamePointPx = 1e-6;
        auto it = std::ranges::find_if(node.observations, [&](const auto &entry)
                                       { return (entry.second.pt2d - pt2d).norm() < kSamePointPx; });

        if (it == node.observations.end())
        {
            return std::nullopt;
        }

        return it->first;
    }
}
