#pragma once

#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "algo/camera_pose.h"
#include "algo/core.h"
#include "algo/intrinsics.h"

namespace algo
{
    struct PoseVariable
    {
        PoseVariable(const CameraPose &camera_pose, bool refine)
            : rotation(camera_pose.Rwc()), translation(camera_pose.Twc()), refine(refine) {}

        CameraPose Pose() const { return CameraPose(translation, rotation.toRotationMatrix()); }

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
