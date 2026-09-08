#pragma once

#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "algo/core.h"

namespace algo
{
    struct PoseVariable
    {
        PoseVariable(const CameraPose &camera_pose, bool refine)
            : rotation(camera_pose.R), translation(camera_pose.T), refine(refine) {}

        CameraPose Pose() const { return CameraPose{rotation.toRotationMatrix(), translation}; }

        Eigen::Quaterniond rotation;
        Eigen::Vector3d translation;
        bool refine;
    };

    struct PointObservation
    {
        PoseVariable *pose;
        Eigen::Vector2d pt2d;
    };

    struct Points
    {
        Eigen::Vector3d pt3d;
        std::vector<PointObservation> observations;
    };

    struct RefineResult
    {
        double initial_rms;
        double final_rms;
    };

    std::optional<RefineResult> RefinePoints(std::span<Points> points, const Intrinsics &intrinsics);
}
