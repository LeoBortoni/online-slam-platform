#include <vector>
#include <optional>
#include <expected>
#include <ranges>

#include <opencv2/opencv.hpp>

#include "core.h"
#include "tracker.h"

namespace algo
{
    BaselineResult ComputeBaseline(const Camera &camera, const std::pair<FrameData, FrameData> &frame_pair, const FramePairMatches &matches)
    {
        const auto &[query_frame_data, train_frame_data] = frame_pair;

        std::vector<cv::Point2f> points1;
        std::vector<cv::Point2f> points2;
        points1.reserve(matches.keypoint_matches.size());
        points2.reserve(matches.keypoint_matches.size());

        for (const auto &match : matches.keypoint_matches)
        {
            points1.push_back(query_frame_data.keypoints[match.queryIdx].pt);
            points2.push_back(train_frame_data.keypoints[match.trainIdx].pt);
        }

        cv::Mat inlier_mask;
        cv::Mat E = cv::findEssentialMat(
            points1, points2, camera.k, cv::RANSAC, 0.999, 1.0, inlier_mask);

        cv::Mat R, t;
        cv::recoverPose(E, points1, points2, camera.k, R, t, inlier_mask);

        cv::Mat P1;
        cv::hconcat(cv::Mat::eye(3, 3, CV_64F), cv::Mat::zeros(3, 1, CV_64F), P1);
        P1 = camera.k * P1;

        cv::Mat P2;
        cv::hconcat(R, t, P2);
        P2 = camera.k * P2;

        cv::Mat points4D;
        cv::triangulatePoints(P1, P2, points1, points2, points4D);

        BaselineResult result;
        result.pose = {.rot = R, .t = t};

        std::vector<cv::Point3f> all_points_3d;
        cv::convertPointsFromHomogeneous(points4D.t(), all_points_3d);

        for (int i = 0; i < points4D.cols; ++i)
        {
            if (inlier_mask.at<uchar>(i))
            {
                double w = points4D.at<double>(3, i);
                auto from_homogeneous = [w](double v)
                { return static_cast<float>(v / w); };
                cv::Point3f p3d(from_homogeneous(points4D.at<double>(0, i)),
                                from_homogeneous(points4D.at<double>(1, i)),
                                from_homogeneous(points4D.at<double>(2, i)));

                result.points_3d.push_back(p3d);
                result.inlier_matches.push_back(matches.keypoint_matches[i]);
            }
        }

        return result;
    }

    std::expected<ReconstructionMap, TrackerError> BuildReconstruction(
        const Camera &camera,
        const VideoFrameData &frames,
        const VideoDescriptorsMatches &descriptor_matches)
    {
        return std::unexpected(TrackerError::kTooFewDescriptors);
    }

}