#include <vector>
#include <optional>
#include <expected>
#include <ranges>
#include <map>
#include <iostream>

#include <opencv2/opencv.hpp>
#include <fmt/format.h>

#include "core.h"
#include "tracker.h"

namespace algo
{
    namespace
    {
        std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> GetMatched2DPts(
            const FrameData &query_frame_data,
            const FrameData &train_frame_data,
            const FramePairMatches &matches)
        {
            std::vector<cv::Point2f> points1;
            std::vector<cv::Point2f> points2;
            points1.reserve(matches.keypoint_matches.size());
            points2.reserve(matches.keypoint_matches.size());

            for (const auto &match : matches.keypoint_matches)
            {
                points1.push_back(query_frame_data.keypoints[match.queryIdx].pt);
                points2.push_back(train_frame_data.keypoints[match.trainIdx].pt);
            }

            return {points1, points2};
        }

        std::vector<cv::Point3f> Get3Dpts(const CameraPose &camera_pose,
                                          const Camera &camera,
                                          const std::vector<cv::Point2f> &pts1,
                                          const std::vector<cv::Point2f> &pts2)
        {
            cv::Mat P1;
            cv::hconcat(cv::Mat::eye(3, 3, CV_64F), cv::Mat::zeros(3, 1, CV_64F), P1);
            P1 = camera.k * P1;

            cv::Mat P2;
            cv::hconcat(camera_pose.rot, camera_pose.t, P2);
            P2 = camera.k * P2;

            cv::Mat points4D;
            cv::triangulatePoints(P1, P2, pts1, pts2, points4D);

            std::vector<cv::Point3f> all_points_3d;
            cv::convertPointsFromHomogeneous(points4D.t(), all_points_3d);
            return all_points_3d;
        }

        std::expected<void, TrackerError> MapContainsMatchedFrames(const std::map<FrameID, const FrameData *const> &map, const FramePairMatches &match)
        {
            if (!(map.contains(match.query_frame) && map.contains(match.train_frame)))
            {
                std::cout << std::format("[BuildReconstruction] query frame {} or train frame {} does not exist in VideoFrameData", match.query_frame, match.train_frame) << std::endl;

                return std::unexpected(TrackerError::kFrameMismatch);
            }
            return {};
        };

    }

    ChainLink ComputeInitialChainLink(const Camera &camera,
                                      const FrameData &query_frame_data,
                                      const FrameData &train_frame_data,
                                      const FramePairMatches &matches)
    {
        const auto &[pts1, pts2] = GetMatched2DPts(query_frame_data, train_frame_data, matches);

        cv::Mat inlier_mask;
        cv::Mat E = cv::findEssentialMat(
            pts1, pts2, camera.k, cv::RANSAC, 0.999, 1.0, inlier_mask);

        auto only_epipolar_points = [&inlier_mask](const std::vector<cv::Point2f> &v)
        {
            // clang-format off
            return std::views::iota(size_t{0}, inlier_mask.total()) 
                   | std::views::filter([&inlier_mask](size_t i){ return inlier_mask.at<uchar>(i) == 1; })
                   | std::views::transform([&v](size_t i){return v[i];}) 
                   | std::ranges::to<std::vector<cv::Point2f>>();
            // clang-format on
        };

        std::vector<cv::Point2f> filtered_pts1 = only_epipolar_points(pts1);
        std::vector<cv::Point2f> filtered_pts2 = only_epipolar_points(pts2);

        CameraPose camera_pose;
        cv::recoverPose(E, filtered_pts1, filtered_pts2, camera.k, camera_pose.rot, camera_pose.t);

        std::vector<cv::Point3f> all_points_3d = Get3Dpts(camera_pose, camera, filtered_pts1, filtered_pts2);

        // clang-format off
        auto tracks = std::views::iota(size_t{0}, all_points_3d.size())
                     | std::views::transform([&all_points_3d, 
                                       &query_frame_data, 
                                       &train_frame_data,
                                       &matches](size_t i){
                        auto query_frame = std::make_pair(query_frame_data.id, 
                                                          static_cast<size_t>(matches.keypoint_matches[i].queryIdx));
                        auto train_frame = std::make_pair(train_frame_data.id, 
                                                         static_cast<size_t>(matches.keypoint_matches[i].trainIdx));
                        return Track{.pt_3d=all_points_3d[i], .observations={query_frame, train_frame}};
                     })
                     | std::ranges::to<std::vector<Track>>();
        // clang-format on

        return {.pose = std::move(camera_pose), .tracks = std::move(tracks)};
    }

    std::expected<ReconstructionMap, TrackerError> BuildReconstruction(
        const Camera &camera,
        const VideoFrameData &frames,
        const VideoDescriptorsMatches &descriptor_matches)
    {
        // clang-format off
        std::map<FrameID, const FrameData * const> frame_data_map = frames 
        | std::views::transform([](const FrameData &fd){ return std::make_pair(fd.id, &fd); }) 
        | std::ranges::to<std::map<FrameID, const FrameData * const>>();
        // clang-format on

        // clang-format off
        std::vector<const FramePairMatches*> valid_matches = descriptor_matches.matches
                            | std::views::filter([](const auto &v){ return v.has_value(); })
                            | std::views::transform([](const auto &v){return &(v.value());})
                            | std::ranges::to<std::vector<const FramePairMatches*>>();
        // clang-format on

        if (valid_matches.size() < 3)
        {
            return std::unexpected(TrackerError::kTooFewDescriptors);
        }

        auto first_match = valid_matches.front();
        if (auto res = MapContainsMatchedFrames(frame_data_map, *first_match); !res)
            return std::unexpected(res.error());

        auto ptr_query_frame = frame_data_map[first_match->query_frame];
        auto ptr_train_frame = frame_data_map[first_match->train_frame];

        ChainLink first_link = std::move(ComputeInitialChainLink(camera, *ptr_query_frame, *ptr_train_frame, *first_match));

        std::cout << first_link.pose.t << std::endl;
        std::cout << first_link.pose.rot << std::endl;

        return std::unexpected(TrackerError::kTooFewDescriptors);
    }

}