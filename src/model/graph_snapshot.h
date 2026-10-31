#pragma once

#include <map>
#include <vector>

#include <Eigen/Core>

#include "algo/camera_pose.h"
#include "algo/core.h"

namespace model
{
    struct ObservationSnapshot
    {
        algo::FrameID node_id;
        Eigen::Vector2d pt2d;
    };

    struct TrackSnapshot
    {
        Eigen::Vector3d pt3d;
        std::vector<ObservationSnapshot> observations;
    };

    struct GraphSnapshot
    {
        std::map<algo::FrameID, algo::CameraPose> poses;
        std::map<algo::TrackID, TrackSnapshot> tracks;
    };
}
