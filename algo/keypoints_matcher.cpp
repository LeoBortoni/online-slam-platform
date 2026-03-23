#include <Eigen/Dense>
#include <vector>
#include <ranges>
#include <iostream>
#include <assert.h>
#include <numeric>

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <fmt/format.h>

#include "core.h"

namespace algo
{
    namespace
    {
        void LogStatistics(const VideoFrameData &video_frame_data, const VideoDescriptorsMatches &video_matches)
        {
            const auto &matches = video_matches.matches;
            std::cout << fmt::format("[MatchVideoKeypoints]: Total of descriptors: {}", video_frame_data.video_frame_data.size()) << std::endl;
            size_t not_null = std::count_if(matches.begin(), matches.end(), [](const auto &m)
                                            { return m.has_value(); });
            std::cout
                << fmt::format("[MatchVideoKeypoints]: Matches among the descriptors: {}", not_null) << std::endl;

            // clang-format off
            auto sizes_view = matches 
                            | std::views::filter([](const auto vector_of_optionals){ return vector_of_optionals.has_value(); })
                            | std::views::transform([](const auto &vector) -> double { return static_cast<double>(vector->keypoint_matches.size()); })
                            | std::ranges::to<std::vector<double>>();
            double mean = std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0) / sizes_view.size();
            double std = std::sqrt(
                std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0 , 
                [mean](const double & curr_value, const double & view_value){
                return std::pow(view_value - mean, 2);})
                / (sizes_view.size() - 1.0));
            // clang-format on

            size_t n_features_per_descriptor = video_frame_data.video_frame_data.front().descriptors.descriptors.rows();
            std::cout
                << fmt::format("[MatchVideoKeypoints]: Mean Features matched: {:.2f}+-{:.2f} (from {} features per descriptor)", mean, std, n_features_per_descriptor) << std::endl;
        }
    }

    VideoDescriptorsMatches MatchVideoKeypoints(const VideoFrameData &video_frame_data, const float matching_thres_ratio)
    {
        auto matcher = cv::BFMatcher::create(cv::NORM_HAMMING, false);

        VideoDescriptorsMatches video_matches;
        video_matches.matches.reserve(video_frame_data.video_frame_data.size());

        for (int i = 0; i < video_frame_data.video_frame_data.size() - 1; i++)
        {
            auto frame_i = video_frame_data.video_frame_data[i];
            auto frame_i_plus_1 = video_frame_data.video_frame_data[i + 1];

            // FIX: Check the inner Eigen matrix size
            if (frame_i.descriptors.descriptors.size() == 0 || frame_i_plus_1.descriptors.descriptors.size() == 0)
            {
                video_matches.matches.emplace_back(std::nullopt);
                continue;
            }

            // FIX: Convert Eigen descriptors back to cv::Mat temporarily for the BFMatcher
            cv::Mat desc_i, desc_i_plus_1;
            cv::eigen2cv(frame_i.descriptors.descriptors, desc_i);
            cv::eigen2cv(frame_i_plus_1.descriptors.descriptors, desc_i_plus_1);

            // The knn matches.
            using KnnMatches = std::vector<cv::DMatch>;
            // for each descriptor, the knn matches.
            std::vector<KnnMatches> matches; // KNN = 2
            matches.reserve(desc_i.rows);
            matcher->knnMatch(desc_i, desc_i_plus_1, matches, 2);

            // clang-format off
            auto frame_good_matches = matches 
                | std::views::filter(
                    [thres = matching_thres_ratio](const KnnMatches &matches){
                    assert(matches.size() == 2);
                    const float quality_ratio = matches.front().distance / matches.back().distance; 
                    return quality_ratio <= thres; })
                | std::views::transform([](const KnnMatches &matches) -> cv::DMatch { return matches.front();})
                | std::ranges::to<std::vector<cv::DMatch>>();
            // clang-format on
            FramePairMatches frame_pair_matches{.query_frame = frame_i.id,
                                                .train_frame = frame_i_plus_1.id,
                                                .keypoint_matches = frame_good_matches};

            if (!frame_pair_matches.keypoint_matches.empty())
            {
                video_matches.matches.emplace_back(frame_pair_matches);
            }
            else
            {
                video_matches.matches.emplace_back(std::nullopt);
            }
        }

        LogStatistics(video_frame_data, video_matches);

        return video_matches;
    }

    void VisualizeVideoMatches(const VideoFrameData &frames,
                               const VideoDescriptorsMatches &video_matches,
                               int delay_ms)
    {
        const auto &matches = video_matches.matches;
        const std::string win_name = "Match Visualization";
        cv::namedWindow(win_name, cv::WINDOW_AUTOSIZE);

        // FIX: Access the inner vector
        size_t loop_count = std::min(matches.size(), frames.video_frame_data.size() - 1);

        for (size_t i = 0; i < loop_count; ++i)
        {
            const auto &data_curr = frames.video_frame_data[i];
            const auto &data_next = frames.video_frame_data[i + 1];
            const auto &match_opt = matches[i];

            cv::Mat canvas;

            if (match_opt.has_value())
            {
                // FIX: Convert your custom FeaturePoints back to cv::KeyPoints for the visualizer
                std::vector<cv::KeyPoint> kp_curr, kp_next;
                kp_curr.reserve(data_curr.feature_pts.size());
                kp_next.reserve(data_next.feature_pts.size());

                for (const auto &fp : data_curr.feature_pts)
                    kp_curr.emplace_back(fp.x, fp.y, fp.size, fp.angle, fp.response, fp.octave, fp.class_id);

                for (const auto &fp : data_next.feature_pts)
                    kp_next.emplace_back(fp.x, fp.y, fp.size, fp.angle, fp.response, fp.octave, fp.class_id);

                cv::drawMatches(data_curr.frame, kp_curr,
                                data_next.frame, kp_next,
                                match_opt->keypoint_matches, canvas,
                                cv::Scalar(0, 255, 0),
                                cv::Scalar::all(-1),
                                std::vector<char>(),
                                cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

                std::string info = fmt::format("Frame {} -> {} | Matches: {}", i, i + 1, match_opt->keypoint_matches.size());
                cv::putText(canvas, info, cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
            }
            else
            {
                if (data_curr.frame.size() == data_next.frame.size() &&
                    data_curr.frame.type() == data_next.frame.type())
                {
                    cv::hconcat(data_curr.frame, data_next.frame, canvas);
                }
                else
                {
                    canvas = data_curr.frame.clone();
                }

                cv::putText(canvas, "TRACKING LOST / NO MATCHES", cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
            }

            cv::imshow(win_name, canvas);

            char key = (char)cv::waitKey(delay_ms);
            if (key == 27)
                break;
            if (key == 32)
                cv::waitKey(0);
        }

        cv::destroyWindow(win_name);
    }
}