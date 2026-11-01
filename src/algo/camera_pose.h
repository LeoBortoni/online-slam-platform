#pragma once

#include <opencv2/opencv.hpp>
#include <Eigen/Core>

namespace algo
{

    class CameraPose
    {
    public:
        CameraPose(const Eigen::Vector3d &Twc, const Eigen::Matrix3d &Rwc) : Twc_(Twc), Rwc_(Rwc) {}

        Eigen::Vector3d CentreInWorld() const { return -Rwc_.transpose() * Twc_; }
        Eigen::Vector3d Twc() const { return Twc_; }
        Eigen::Matrix3d Rwc() const { return Rwc_; }

        bool operator==(const CameraPose &) const = default;

    private:
        // Rotation matrix from world to camera reference.
        Eigen::Matrix3d Rwc_;
        // Vector of camera centre to world origin.
        Eigen::Vector3d Twc_;
    };

}
