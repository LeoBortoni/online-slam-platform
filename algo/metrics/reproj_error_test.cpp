#include "reproj_error.h"
#include <gtest/gtest.h>

TEST(ReprojectionErrorTest, PerfectProjection)
{
    Eigen::Matrix<double, 3, 4> P;
    P << 1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0;

    Eigen::Matrix3Xd pts_3d(3, 2);
    pts_3d << 1, 2,
        2, 4,
        1, 2;

    Eigen::Matrix2Xd pts_2d(2, 2);
    pts_2d << 1, 1,
        2, 2;

    auto result = algo::ReprojectionError(pts_2d, pts_3d, P);

    ASSERT_TRUE(result.has_value());
    EXPECT_NEAR(result->mean, 0.0, 1e-6);
    EXPECT_NEAR(result->std, 0.0, 1e-6);
}

TEST(ReprojectionErrorTest, KnownErrorAndStd)
{
    Eigen::Matrix<double, 3, 4> P;
    P << 1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0;

    Eigen::Matrix3Xd pts_3d(3, 2);
    pts_3d << 1, 2,
        2, 4,
        1, 2;

    Eigen::Matrix2Xd pts_2d(2, 2);
    pts_2d << 1, 3,
        2, 2;

    auto result = algo::ReprojectionError(pts_2d, pts_3d, P);

    ASSERT_TRUE(result.has_value());
    EXPECT_NEAR(result->mean, 1.0, 1e-6);
    EXPECT_NEAR(result->std, 1.0, 1e-6);
}

TEST(ReprojectionErrorTest, ComplexProjectionZeroError)
{
    Eigen::Matrix<double, 3, 4> P;
    P << 2.0, 0.0, 1.0, 10.0,
        0.0, 3.0, 1.0, 5.0,
        0.0, 0.0, 1.0, 2.0;

    Eigen::Matrix3Xd pts_3d(3, 2);
    pts_3d << 1.0, 2.0,
        1.0, -1.0,
        1.0, 0.0;

    Eigen::Matrix2Xd pts_2d(2, 2);
    pts_2d << 13.0 / 3.0, 7.0,
        3.0, 1.0;

    auto result = algo::ReprojectionError(pts_2d, pts_3d, P);

    ASSERT_TRUE(result.has_value());
    EXPECT_NEAR(result->mean, 0.0, 1e-6);
    EXPECT_NEAR(result->std, 0.0, 1e-6);
}

TEST(ReprojectionErrorTest, ComplexProjectionKnownError)
{
    Eigen::Matrix<double, 3, 4> P;
    P << 2.0, 0.0, 1.0, 10.0,
        0.0, 3.0, 1.0, 5.0,
        0.0, 0.0, 1.0, 2.0;

    Eigen::Matrix3Xd pts_3d(3, 2);
    pts_3d << 1.0, 2.0,
        1.0, -1.0,
        1.0, 0.0;

    Eigen::Matrix2Xd pts_2d(2, 2);
    pts_2d << (13.0 / 3.0) + 2.0, 7.0,
        3.0, 1.0 + 4.0;

    auto result = algo::ReprojectionError(pts_2d, pts_3d, P);

    ASSERT_TRUE(result.has_value());
    EXPECT_NEAR(result->mean, 3.0, 1e-6);
    EXPECT_NEAR(result->std, 1.0, 1e-6);
}

TEST(ReprojectionErrorTest, SizeMismatch)
{
    Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Identity();
    Eigen::Matrix3Xd pts_3d(3, 2);
    Eigen::Matrix2Xd pts_2d(2, 3);

    auto result = algo::ReprojectionError(pts_2d, pts_3d, P);

    EXPECT_FALSE(result.has_value());
}
