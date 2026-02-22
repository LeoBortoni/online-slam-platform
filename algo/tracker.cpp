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

            return {std::move(points1), std::move(points2)};
        }

        std::vector<cv::Point3f> TriangulatePts(const CameraPose &camera_pose1,
                                                const CameraPose &camera_pose2,
                                                const Camera &camera,
                                                const std::vector<cv::Point2f> &pts1,
                                                const std::vector<cv::Point2f> &pts2)
        {
            cv::Mat P1;
            cv::hconcat(camera_pose1.rot, camera_pose1.t, P1);
            P1 = camera.k * P1;

            cv::Mat P2;
            cv::hconcat(camera_pose2.rot, camera_pose2.t, P2);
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

        using FrameDataMap = std::map<FrameID, const FrameData *const>;
        using TrackMap = std::map<std::pair<FrameID, KeyPointID>, TrackID>;
        using TrackingCanditates = std::vector<std::pair<TrackID, KeyPointID>>;

        std::tuple<std::vector<cv::Point3f>, std::vector<cv::Point2f>, TrackingCanditates> GetPoints3d2dFromMatch(const FrameData &train_frame_data, const FramePairMatches &match, const TrackMap &track_map, const ReconstructionMap &recon_map)
        {
            std::vector<cv::Point3f> object_points_3d;
            std::vector<cv::Point2f> image_points_2d;
            std::vector<std::pair<TrackID, KeyPointID>> tracking_candidates;

            for (const auto &kp_match : match.keypoint_matches)
            {

                KeyPointID query_kp = kp_match.queryIdx;
                KeyPointID train_kp = kp_match.trainIdx;
                std::pair<FrameID, KeyPointID> matched_kp{match.query_frame, query_kp};

                if (track_map.contains(matched_kp))
                {
                    TrackID track_id = track_map.at(matched_kp);
                    object_points_3d.push_back(recon_map.tracks.at(track_id).pt_3d);
                    image_points_2d.push_back(train_frame_data.keypoints.at(train_kp).pt);
                    tracking_candidates.push_back({track_id, train_kp});
                }
            }

            return {std::move(object_points_3d), std::move(image_points_2d), std::move(tracking_candidates)};
        }

        std::expected<ReconstructionMap, TrackerError> ReconstructScene(const Camera &camera, const ChainLink &initial_link, const FrameDataMap &frame_data_map, const std::span<const FramePairMatches *> &valid_matches)
        {
            ReconstructionMap recon_map;
            auto initial_match = valid_matches.front();
            recon_map.camera_poses[initial_match->query_frame] = {cv::Mat::eye(3, 3, CV_64F), cv::Mat::zeros(3, 1, CV_64F)};
            recon_map.camera_poses[initial_match->train_frame] = initial_link.pose;

            TrackID next_track_id = 0;
            TrackMap track_map;
            auto fill_track_map = [&track_map](const Track &track, TrackID id)
            {
                for (const auto &frame_id_kp_pair : track.observations)
                {
                    track_map[frame_id_kp_pair] = id;
                }
            };

            for (const Track &track : initial_link.tracks)
            {
                recon_map.tracks[next_track_id] = track;
                fill_track_map(track, next_track_id);
                next_track_id++;
            }

            for (size_t i = 1; i < valid_matches.size(); ++i)
            {
                const FramePairMatches *match = valid_matches[i];
                if (auto res = MapContainsMatchedFrames(frame_data_map, *match); !res)
                {
                    return std::unexpected(res.error());
                }

                const FrameData *const query_frame_data = frame_data_map.at(match->query_frame);
                const FrameData *const train_frame_data = frame_data_map.at(match->train_frame);

                const auto &[obj_3d_pts, img_2d_pts, tracking_candiates] = GetPoints3d2dFromMatch(*train_frame_data, *match, track_map, recon_map);

                if (obj_3d_pts.size() < 6)
                {
                    std::cout << std::format("Lost tracking at frame: {}", query_frame_data->id) << std::endl;
                    break;
                }

                cv::Mat rvec, tvec;
                std::vector<int> pnp_inliers;
                cv::solvePnPRansac(obj_3d_pts, img_2d_pts, camera.k, cv::noArray(),
                                   rvec, tvec, false, 100, 8.0f, 0.99, pnp_inliers);

                cv::Mat R;
                cv::Rodrigues(rvec, R);

                recon_map.camera_poses[train_frame_data->id] = {R, tvec};

                for (int inlier_idx : pnp_inliers)
                {
                    const auto &[track_id, train_kp] = tracking_candiates[inlier_idx];
                    recon_map.tracks[track_id].observations[train_frame_data->id] = train_kp;
                    track_map[{train_frame_data->id, train_kp}] = track_id;
                }

                // Todos os pontos de train frame data que não foram linkados na etapa acima
                // deverão ser triangulados, novos tracks sao entao criados
                        }

            return recon_map;
        }

    }

    // TODO: validate recoverPose result -> too propicius for bugs
    ChainLink ComputeInitialChainLink(const Camera &camera,
                                      const FrameData &query_frame_data,
                                      const FrameData &train_frame_data,
                                      const FramePairMatches &matches)
    {
        const auto &[pts1, pts2] = GetMatched2DPts(query_frame_data, train_frame_data, matches);

        cv::Mat inlier_mask;
        cv::Mat E = cv::findEssentialMat(pts1, pts2, camera.k, cv::RANSAC, 0.999, 1.0, inlier_mask);

        CameraPose camera_pose;
        cv::recoverPose(E, pts1, pts2, camera.k, camera_pose.rot, camera_pose.t, inlier_mask);

        CameraPose initial_pose{cv::Mat::eye(3, 3, CV_64F), cv::Mat::zeros(3, 1, CV_64F)};
        std::vector<cv::Point3f> all_points_3d = TriangulatePts(initial_pose, camera_pose, camera, pts1, pts2);

        std::vector<Track> tracks;
        tracks.reserve(all_points_3d.size());

        for (size_t i = 0; i < all_points_3d.size(); ++i)
        {
            if (inlier_mask.at<uchar>(i) == 0)
            {
                continue;
            }

            auto query_frame = std::make_pair(query_frame_data.id, static_cast<size_t>(matches.keypoint_matches[i].queryIdx));
            auto train_frame = std::make_pair(train_frame_data.id, static_cast<size_t>(matches.keypoint_matches[i].trainIdx));
            tracks.push_back(Track{.pt_3d = all_points_3d[i], .observations = {query_frame, train_frame}});
        }

        return {.pose = std::move(camera_pose), .tracks = std::move(tracks)};
    }

    // TODO: ComputeInitialChainLink can result in error initial poses. We should iterate through
    // all matches until find a good starting match that provides a good initial chainlink.
    // TODO: reconstruction map should consider all the valid frames, not just from E->forth.
    std::expected<ReconstructionMap, TrackerError> BuildReconstruction(
        const Camera &camera,
        const VideoFrameData &frames,
        const VideoDescriptorsMatches &descriptor_matches)
    {
        // clang-format off
        FrameDataMap frame_data_map = frames 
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

        size_t idx = 39;
        auto first_match = valid_matches[idx];
        if (auto res = MapContainsMatchedFrames(frame_data_map, *first_match); !res)
            return std::unexpected(res.error());

        auto ptr_query_frame = frame_data_map[first_match->query_frame];
        auto ptr_train_frame = frame_data_map[first_match->train_frame];

        ChainLink first_link = std::move(ComputeInitialChainLink(camera, *ptr_query_frame, *ptr_train_frame, *first_match));

        std::cout << "Initial chainlink: " << std::endl;
        std::cout << first_link.pose.t << std::endl;
        std::cout << first_link.pose.rot << std::endl;

        auto recon_map = std::move(ReconstructScene(camera, first_link, frame_data_map, std::span(valid_matches).subspan(idx)));

        return recon_map;
    }

}