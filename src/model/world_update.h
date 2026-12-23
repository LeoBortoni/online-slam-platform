#pragma once

#include <map>
#include <vector>

#include <Eigen/Core>

#include "algo/core.h"
#include "algo/scene_graph/world.h"

namespace model
{
    // Camera-to-world: x_world = rotation * x_cam + center.
    struct Pose
    {
        Eigen::Vector3d center;
        Eigen::Matrix3d rotation;
    };

    struct WorldUpdate
    {
        std::map<algo::FrameID, Pose> poses;
        std::map<algo::TrackID, Eigen::Vector3d> points;
    };

    WorldUpdate TakeWorldUpdate(const algo::World &world, const std::vector<algo::FrameID> &node_ids);
}
