#include <numbers>

#include <gtest/gtest.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "algo/camera_pose.h"

TEST(CameraPose, CorrectBuild)
{
    const Eigen::Matrix3d Rwc = Eigen::AngleAxisd(0.3, Eigen::Vector3d(1.0, 2.0, 3.0).normalized()).toRotationMatrix();
    const Eigen::Vector3d Twc(0.5, -1.0, 2.0);

    const algo::CameraPose pose(Twc, Rwc);

    EXPECT_TRUE(pose.Twc().isApprox(Twc));
    EXPECT_TRUE(pose.Rwc().isApprox(Rwc));
}

TEST(CameraPose, CentreInWorldCorrect)
{
    const Eigen::Matrix3d Rwc = Eigen::AngleAxisd(0.5 * std::numbers::pi, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d centre_in_world(4.0, -2.0, 1.0);

    // The centre lands on the camera origin, Rwc * C + Twc = 0, so Twc = -Rwc * C.
    const algo::CameraPose pose(-Rwc * centre_in_world, Rwc);

    EXPECT_TRUE(pose.CentreInWorld().isApprox(centre_in_world));
}
