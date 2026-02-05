#include <vector>
#include <ranges>
#include <iostream>
#include <assert.h>
#include <numeric>

#include <opencv2/opencv.hpp>
#include <fmt/format.h>

#include <algo/core.h>

namespace algo
{
    namespace
    {
        void LogStatistics(const std::vector<cv::Mat> &video_descriptors, const VideoDescriptorsMatches &video_matches)
        {
            std::cout << fmt::format("[MatchVideoKeypoints]: Total of descriptors: {}", video_descriptors.size()) << std::endl;
            std::cout << fmt::format("[MatchVideoKeypoints]: Matches among the descriptors: {}", video_matches.size()) << std::endl;
            // TODO: Mean and std for how many matches per framepair
            // clang-format off
            auto sizes_view = video_matches 
                            | std::views::filter([](const auto vector_of_optionals){ return vector_of_optionals.has_value(); })
                            | std::views::transform([](const auto &vector) -> double { return static_cast<double>(vector->size()); })
                            | std::ranges::to<std::vector<double>>();
            double mean = std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0) / sizes_view.size();
            double std = std::sqrt(
                std::accumulate(sizes_view.begin(), sizes_view.end(), 0.0 , 
                [mean](const double & curr_value, const double & view_value){
                return std::pow(view_value - mean, 2);})
                / (sizes_view.size() - 1.0));
            // clang-format on
            size_t n_features_per_descriptor = video_descriptors.front().size().height;
            std::cout
                << fmt::format("[MatchVideoKeypoints]: Mean Features matched: {:.2f}+-{:.2f} (from {} features per descriptor)", mean, std, n_features_per_descriptor) << std::endl;
        }
    }

    // The knn matches.
    using KnnMatches = std::vector<cv::DMatch>;

    // TODO: loop closure
    // TODO: Because ORB is the detector, the matcher must be NORM_HAMMING (?)
    VideoDescriptorsMatches MatchVideoKeypoints(const VideoFrameData &video_frame_data, const float matching_thres_ratio = 0.1f)
    {
        auto matcher = cv::BFMatcher::create(cv::NORM_HAMMING, false);

        // clang-format off
        auto video_descriptors = video_frame_data 
                                | std::views::transform([](const FrameData &frame_data) { return frame_data.descriptors; })
                                | std::ranges::to<std::vector<cv::Mat>>();
        // clang-format on

        VideoDescriptorsMatches video_matches;
        video_matches.reserve(video_descriptors.size());

        for (int i = 0; i < video_descriptors.size() - 1; i++)
        {
            auto frame_i = video_descriptors[i];
            auto frame_i_plus_1 = video_descriptors[i + 1];

            if (frame_i.empty() || frame_i_plus_1.empty())
            {
                video_matches.emplace_back(std::nullopt);
                continue;
            }

            // for each keypoint, the knn matches.
            std::vector<KnnMatches> matches; // KNN = 2
            matches.reserve(frame_i.size().height);
            matcher->knnMatch(frame_i, frame_i_plus_1, matches, 2);

            // clang-format off
            auto frame_good_matches = matches 
                                    | std::views::filter(
                                        [thres = matching_thres_ratio](const KnnMatches &matches){
                                        assert(matches.size() == 2);
                                        const float quality_ratio = matches.front().distance / matches.back().distance; 
                                        return quality_ratio <= thres; })
                                    | std::views::transform([](const KnnMatches &matches) -> cv::DMatch { return matches.front();})
                                    | std::ranges::to<FramePairMatches>();
            // clang-format on

            if (!frame_good_matches.empty())
            {
                video_matches.emplace_back(frame_good_matches);
            }
            else
            {
                video_matches.emplace_back(std::nullopt);
            }
        }

        LogStatistics(video_descriptors, video_matches);

        return video_matches;
    }

    void VisualizeVideoMatches(const VideoFrameData &frames,
                               const VideoDescriptorsMatches &matches,
                               int delay_ms)
    {
        const std::string win_name = "Match Visualization";
        cv::namedWindow(win_name, cv::WINDOW_AUTOSIZE);

        size_t loop_count = std::min(matches.size(), frames.size() - 1);

        for (size_t i = 0; i < loop_count; ++i)
        {
            const auto &data_curr = frames[i];
            const auto &data_next = frames[i + 1];
            const auto &match_opt = matches[i];

            cv::Mat canvas;

            if (match_opt.has_value())
            {
                cv::drawMatches(data_curr.frame, data_curr.keypoints,
                                data_next.frame, data_next.keypoints,
                                match_opt.value(), canvas,
                                cv::Scalar(0, 255, 0),
                                cv::Scalar::all(-1),
                                std::vector<char>(),
                                cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

                std::string info = fmt::format("Frame {} -> {} | Matches: {}", i, i + 1, match_opt->size());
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