#include <Eigen/Dense> // MUST be included before OpenCV Eigen bridge
#include <vector>
#include <optional>
#include <expected>
#include <ranges>
#include <map>
#include <iostream>

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <fmt/format.h>

#include "core.h"
#include "tracker.h"
#include "metrics/reproj_error.h"

namespace algo
{
    namespace
    {
        using FrameDataMap = std::map<FrameID, const FrameData *const>;

        struct View
        {
            const FrameData &frame_data;
            const CameraPose &pose;
        };

        struct MatchRecognition
        {
            std::vector<cv::DMatch> tracked;
            std::vector<cv::DMatch> untracked;
        };

        std::expected<void, TrackerError> MapContainsMatchedFrames(const std::map<FrameID, const FrameData *const> &map, const FramePairMatches &match)
        {
            if (!(map.contains(match.query_frame) && map.contains(match.train_frame)))
            {
                std::cout << std::format("[BuildReconstruction] query frame {} or train frame {} does not exist in VideoFrameData", match.query_frame, match.train_frame) << std::endl;

                return std::unexpected(TrackerError::kFrameMismatch);
            }
            return {};
        };

        std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> GetMatched2DPts(
            const FrameData &query_frame,
            const FrameData &train_frame,
            const std::vector<cv::DMatch> &matches)
        {
            std::vector<cv::Point2f> points1;
            std::vector<cv::Point2f> points2;
            points1.reserve(matches.size());
            points2.reserve(matches.size());

            for (const auto &match : matches)
            {
                points1.emplace_back(query_frame.feature_pts[match.queryIdx].x, query_frame.feature_pts[match.queryIdx].y);
                points2.emplace_back(train_frame.feature_pts[match.trainIdx].x, train_frame.feature_pts[match.trainIdx].y);
            }

            return {points1, points2};
        }

        std::pair<std::vector<cv::Point3f>, std::vector<bool>> TriangulatePts(
            const CameraPose &pose1,
            const CameraPose &pose2,
            const Intrinsics &intrinsics,
            const std::vector<cv::Point2f> &pts1,
            const std::vector<cv::Point2f> &pts2)
        {
            // 1. Force intrinsics to CV_64F (Eigen matrices are already double precision CV_64F when converted)
            cv::Mat k_mat;
            cv::eigen2cv(intrinsics.K, k_mat);
            cv::Mat k_64f;
            k_mat.convertTo(k_64f, CV_64F);

            cv::Mat r1_64f, t1_64f, r2_64f, t2_64f;
            cv::eigen2cv(pose1.R, r1_64f);
            cv::eigen2cv(pose1.T, t1_64f);
            cv::eigen2cv(pose2.R, r2_64f);
            cv::eigen2cv(pose2.T, t2_64f);

            cv::Mat P1, P2;
            cv::hconcat(r1_64f, t1_64f, P1);
            cv::hconcat(r2_64f, t2_64f, P2);

            cv::Mat points4D;
            cv::triangulatePoints(k_64f * P1, k_64f * P2, pts1, pts2, points4D);

            std::vector<cv::Point3f> all_points_3d;
            cv::convertPointsFromHomogeneous(points4D.t(), all_points_3d);

            // 2. Build the Validity Mask (Cheirality and Error bounds)
            std::vector<bool> valid_mask(all_points_3d.size(), false);
            const double MAX_REPROJ_ERR = 3.0; // Drop points worse than 3 pixels
            const double MIN_DEPTH = 0.05;     // Drop points closer than 5cm to lens

            for (size_t i = 0; i < all_points_3d.size(); ++i)
            {
                cv::Mat pt_3d = (cv::Mat_<double>(3, 1) << all_points_3d[i].x, all_points_3d[i].y, all_points_3d[i].z);

                // --- CAMERA 1 CHECK ---
                cv::Mat pt_local1 = r1_64f * pt_3d + t1_64f;
                double z1 = pt_local1.at<double>(2, 0);
                if (z1 < MIN_DEPTH)
                    continue;

                cv::Mat proj1 = k_64f * pt_local1;
                double u1 = proj1.at<double>(0, 0) / z1;
                double v1 = proj1.at<double>(1, 0) / z1;
                if (std::hypot(u1 - pts1[i].x, v1 - pts1[i].y) > MAX_REPROJ_ERR)
                    continue;

                // --- CAMERA 2 CHECK ---
                cv::Mat pt_local2 = r2_64f * pt_3d + t2_64f;
                double z2 = pt_local2.at<double>(2, 0);
                if (z2 < MIN_DEPTH)
                    continue;

                cv::Mat proj2 = k_64f * pt_local2;
                double u2 = proj2.at<double>(0, 0) / z2;
                double v2 = proj2.at<double>(1, 0) / z2;
                if (std::hypot(u2 - pts2[i].x, v2 - pts2[i].y) > MAX_REPROJ_ERR)
                    continue;

                // Passed all geometry and error tests
                valid_mask[i] = true;
            }

            return {all_points_3d, valid_mask};
        }

        MatchRecognition RecognizeKnownFeatures(const FramePairMatches &match, const ReconstructionMap &recon_map)
        {
            MatchRecognition recognition;

            for (const auto &kp_match : match.keypoint_matches)
            {
                if (recon_map.GetTrackID(match.query_frame, kp_match.queryIdx).has_value())
                {
                    recognition.tracked.push_back(kp_match);
                }
                else
                {
                    recognition.untracked.push_back(kp_match);
                }
            }
            return recognition;
        }

        std::pair<std::vector<cv::Point3f>, std::vector<cv::Point2f>> RetriveTrackedPnP(const std::vector<cv::DMatch> &tracked_matches, FrameID frame_query_id, const FrameData &train_frame, const ReconstructionMap &recon_map)
        {
            std::vector<cv::Point3f> obj_pts;
            std::vector<cv::Point2f> img_pts;

            obj_pts.reserve(tracked_matches.size());
            img_pts.reserve(tracked_matches.size());

            for (const auto &kp_match : tracked_matches)
            {
                TrackID tid = recon_map.GetTrackID(frame_query_id, kp_match.queryIdx).value();
                obj_pts.push_back(recon_map.GetTrack(tid).pt_3d);
                img_pts.emplace_back(train_frame.feature_pts[kp_match.trainIdx].x, train_frame.feature_pts[kp_match.trainIdx].y);
            }
            return {std::move(obj_pts), std::move(img_pts)};
        }

        std::optional<std::pair<CameraPose, std::vector<int>>> EstimateCameraPose(const std::vector<cv::Point3f> &pts_3d,
                                                                                  const std::vector<cv::Point2f> &pts_2d,
                                                                                  const Intrinsics &intrinsics)
        {
            if (pts_3d.size() < 6)
            {
                return std::nullopt;
            }

            std::vector<int> inliers;
            cv::Mat rvec, tvec;

            cv::Mat k_mat;
            cv::eigen2cv(intrinsics.K, k_mat);

            cv::solvePnPRansac(pts_3d, pts_2d, k_mat, cv::noArray(),
                               rvec, tvec, false, 100, 8.0f, 0.99, inliers);

            cv::Mat R_cv;
            cv::Rodrigues(rvec, R_cv);

            Eigen::Matrix3d R_eigen;
            Eigen::Vector3d T_eigen;
            cv::cv2eigen(R_cv, R_eigen);
            cv::cv2eigen(tvec, T_eigen);

            return std::make_pair(std::move(CameraPose{R_eigen, T_eigen}), std::move(inliers));
        }

        std::vector<Track> TriangulateNewTracks(const Intrinsics &intrinsics, const View &query, const View &train, const std::vector<cv::DMatch> &untracked)
        {
            const auto &[pts1, pts2] = GetMatched2DPts(query.frame_data, train.frame_data, untracked);

            if (pts1.empty())
            {
                return {};
            }

            auto [points_3d, valid_mask] = TriangulatePts(query.pose, train.pose, intrinsics, pts1, pts2);
            std::vector<Track> tracks;

            for (size_t i = 0; i < points_3d.size(); ++i)
            {
                if (valid_mask[i])
                {
                    auto q_obs = std::make_pair(query.frame_data.id, static_cast<size_t>(untracked[i].queryIdx));
                    auto t_obs = std::make_pair(train.frame_data.id, static_cast<size_t>(untracked[i].trainIdx));
                    tracks.push_back(Track{.pt_3d = points_3d[i], .observations = {q_obs, t_obs}});
                }
            }
            return tracks;
        }
    }

    ChainLink ComputeInitialChainLink(const Intrinsics &intrinsics,
                                      const FrameData &query_frame_data,
                                      const FrameData &train_frame_data,
                                      const FramePairMatches &matches)
    {
        auto [pts1, pts2] = GetMatched2DPts(query_frame_data, train_frame_data, matches.keypoint_matches);

        cv::Mat k_mat;
        cv::eigen2cv(intrinsics.K, k_mat);

        cv::Mat inlier_mask;
        cv::Mat E = cv::findEssentialMat(pts1, pts2, k_mat, cv::RANSAC, 0.999, 1.0, inlier_mask);

        cv::Mat R_cv, t_cv;
        cv::recoverPose(E, pts1, pts2, k_mat, R_cv, t_cv, inlier_mask);

        CameraPose camera_pose;
        cv::cv2eigen(R_cv, camera_pose.R);
        cv::cv2eigen(t_cv, camera_pose.T);

        CameraPose initial_pose{Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()};

        auto [all_points_3d, valid_mask] = TriangulatePts(initial_pose, camera_pose, intrinsics, pts1, pts2);

        std::vector<Track> tracks;
        for (size_t i = 0; i < all_points_3d.size(); ++i)
        {
            // Point must pass both OpenCV's RANSAC and our rigid geometry checks
            if (inlier_mask.at<uchar>(i) == 1 && valid_mask[i])
            {
                auto query_frame = std::make_pair(query_frame_data.id, static_cast<size_t>(matches.keypoint_matches[i].queryIdx));
                auto train_frame = std::make_pair(train_frame_data.id, static_cast<size_t>(matches.keypoint_matches[i].trainIdx));
                tracks.push_back(Track{.pt_3d = all_points_3d[i], .observations = {query_frame, train_frame}});
            }
        }

        return {
            .query_frame = query_frame_data.id,
            .train_frame = train_frame_data.id,
            .train_pose = std::move(camera_pose),
            .known_matches = {},
            .new_tracks = std::move(tracks)};
    }

    ReprojErrorResult ComputeChainLinkError(const ChainLink &link,
                                            const Intrinsics &intrinsics,
                                            const FrameData &train_frame)
    {
        if (link.new_tracks.empty())
        {
            return {0.0, 0.0};
        }

        Eigen::Matrix<double, 3, 4> extrinsics;
        extrinsics.block<3, 3>(0, 0) = link.train_pose.R;
        extrinsics.col(3) = link.train_pose.T;
        Eigen::Matrix<double, 3, 4> P = intrinsics.K * extrinsics;

        std::vector<Eigen::Vector2d> valid_2d;
        std::vector<Eigen::Vector3d> valid_3d;
        valid_2d.reserve(link.new_tracks.size());
        valid_3d.reserve(link.new_tracks.size());

        for (const auto &track : link.new_tracks)
        {
            auto obs_it = track.observations.find(link.train_frame);
            if (obs_it != track.observations.end())
            {
                KeyPointID kp_id = obs_it->second;
                const auto &fp = train_frame.feature_pts[kp_id];

                valid_2d.emplace_back(fp.x, fp.y);
                valid_3d.emplace_back(track.pt_3d.x, track.pt_3d.y, track.pt_3d.z);
            }
        }

        if (valid_2d.empty())
        {
            return {0.0, 0.0};
        }

        Eigen::Matrix2Xd pts_2d(2, valid_2d.size());
        Eigen::Matrix3Xd pts_3d(3, valid_3d.size());

        for (size_t i = 0; i < valid_2d.size(); ++i)
        {
            pts_2d.col(i) = valid_2d[i];
            pts_3d.col(i) = valid_3d[i];
        }

        std::optional<ReprojErrorResult> result = ReprojectionError(pts_2d, pts_3d, P);

        if (result.has_value())
        {
            return result.value();
        }

        return {-1.0, -1.0};
    }

    std::expected<ReconstructionMap, TrackerError> ReconstructScene(const Intrinsics &intrinsics,
                                                                    const ChainLink &initial_link,
                                                                    const FrameDataMap &frame_map,
                                                                    const std::span<const FramePairMatches *const> &valid_matches)
    {
        ReconstructionMap recon_map(initial_link.query_frame, {Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()});
        recon_map.AddChainLink(initial_link);

        for (size_t i = 1; i < valid_matches.size(); ++i)
        {
            const FramePairMatches *match = valid_matches[i];
            if (auto res = MapContainsMatchedFrames(frame_map, *match); !res)
            {
                return std::unexpected(res.error());
            }

            const FrameData &query_frame = *frame_map.at(match->query_frame);
            const FrameData &train_frame = *frame_map.at(match->train_frame);

            MatchRecognition matches_recongnition = RecognizeKnownFeatures(*match, recon_map);
            const auto &[tracked_3d_pts, train_2d_pts] = RetriveTrackedPnP(matches_recongnition.tracked, query_frame.id, train_frame, recon_map);
            auto pose_result_opt = EstimateCameraPose(tracked_3d_pts, train_2d_pts, intrinsics);

            if (!pose_result_opt)
            {
                std::cout << std::format("Lost tracking at frame: {}", query_frame.id) << std::endl;
                break;
            }

            const auto &[train_pose, pnp_inliers] = pose_result_opt.value();

            std::vector<cv::DMatch> known_matches;
            for (int idx : pnp_inliers)
            {
                known_matches.push_back(matches_recongnition.tracked[idx]);
            }

            View query_view{query_frame, recon_map.GetPose(query_frame.id)};
            View train_view{train_frame, train_pose};

            std::vector<Track> new_tracks = TriangulateNewTracks(intrinsics, query_view, train_view, matches_recongnition.untracked);

            ChainLink link{.query_frame = match->query_frame,
                           .train_frame = match->train_frame,
                           .train_pose = train_view.pose,
                           .known_matches = std::move(known_matches),
                           .new_tracks = std::move(new_tracks)};

            ReprojErrorResult error = ComputeChainLinkError(link, intrinsics, *frame_map.at(link.train_frame));
            std::cout << std::format("Reprojection Error: {:.2f} px (std: {:.2f} px)", error.mean, error.std) << std::endl;

            recon_map.AddChainLink(link);
        }

        return recon_map;
    }

    std::expected<ReconstructionMap, TrackerError> BuildReconstruction(
        const Intrinsics &intrinsics,
        const VideoFrameData &frames,
        const VideoDescriptorsMatches &descriptor_matches)
    {
        std::map<FrameID, const FrameData *const> frame_data_map;
        for (const auto &fd : frames.video_frame_data)
        {
            frame_data_map.insert({fd.id, &fd});
        }

        std::vector<const FramePairMatches *> valid_matches;
        for (const auto &m : descriptor_matches.matches)
        {
            if (m.has_value())
            {
                valid_matches.push_back(&m.value());
            }
        }

        if (valid_matches.size() < 3)
        {
            return std::unexpected(TrackerError::kTooFewDescriptors);
        }

        size_t idx = 0;
        const FramePairMatches *first_match = valid_matches[idx];

        if (auto res = MapContainsMatchedFrames(frame_data_map, *first_match); !res)
        {
            return std::unexpected(res.error());
        }

        ChainLink initial_link = ComputeInitialChainLink(intrinsics, *frame_data_map[first_match->query_frame], *frame_data_map[first_match->train_frame], *first_match);

        ReprojErrorResult error = ComputeChainLinkError(initial_link, intrinsics, *frame_data_map[initial_link.train_frame]);
        std::cout << std::format("Initial Reprojection Error: {:.2f} px (std: {:.2f} px)", error.mean, error.std) << std::endl;

        std::cout << "Initial chainlink: " << std::endl;
        std::cout << initial_link.train_pose.T << std::endl;
        std::cout << initial_link.train_pose.R << std::endl;

        return ReconstructScene(intrinsics, initial_link, frame_data_map, std::span(valid_matches).subspan(idx));
    }
}