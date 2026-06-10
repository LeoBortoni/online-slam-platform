#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <opencv2/opencv.hpp>
#include <fmt/core.h>

#include "algo/core.h"
#include "algo/converters.h"

namespace visualizer
{
    void VisualizeVideoMatches(const std::vector<algo::FrameMatch> &frames_match,
                               const std::vector<algo::FrameData> &frames_data,
                               int n_features_shown,
                               int delay_ms = 30)
    {
        const std::string win_name = "Match Visualization";
        cv::namedWindow(win_name, cv::WINDOW_NORMAL);

        bool window_resized = false;

        for (size_t i = 0; i < frames_match.size(); ++i)
        {
            const auto &match_data = frames_match[i];

            if (match_data.query_frame >= frames_data.size() || match_data.train_frame >= frames_data.size())
            {
                std::cerr << "[Error] Frame indices out of bounds for match " << i << std::endl;
                continue;
            }

            const auto &data_curr = frames_data[match_data.query_frame];
            const auto &data_next = frames_data[match_data.train_frame];

            if (!window_resized)
            {
                cv::resizeWindow(win_name, data_curr.frame.cols, data_curr.frame.rows);
                window_resized = true;
            }

            cv::Mat canvas;

            if (!match_data.features_match.empty())
            {
                std::vector<cv::KeyPoint> kp_curr, kp_next;
                kp_curr.reserve(data_curr.frame_features.feature_pts.size());
                kp_next.reserve(data_next.frame_features.feature_pts.size());

                for (const auto &fp : data_curr.frame_features.feature_pts)
                {
                    kp_curr.emplace_back(algo::ToCv(fp));
                }

                for (const auto &fp : data_next.frame_features.feature_pts)
                {
                    kp_next.emplace_back(algo::ToCv(fp));
                }

                size_t display_limit = std::min(match_data.features_match.size(), static_cast<size_t>(n_features_shown));
                std::vector<cv::DMatch> cv_matches;
                cv_matches.reserve(display_limit);

                for (size_t j = 0; j < display_limit; ++j)
                {
                    const auto &m = match_data.features_match[j];
                    cv_matches.emplace_back(m.feature_query_idx, m.feature_train_idx, m.distance);
                }

                cv::drawMatches(data_curr.frame, kp_curr,
                                data_next.frame, kp_next,
                                cv_matches, canvas,
                                cv::Scalar::all(-1),
                                cv::Scalar::all(-1),
                                std::vector<char>(),
                                cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

                cv::line(canvas,
                         cv::Point(data_curr.frame.cols, 0),
                         cv::Point(data_curr.frame.cols, canvas.rows),
                         cv::Scalar(255, 255, 255),
                         2);

                std::string info = fmt::format("Frame {} -> {} | Matches: {} (Showing: {})",
                                               match_data.query_frame, match_data.train_frame,
                                               match_data.features_match.size(), display_limit);
                cv::putText(canvas, info, cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
            }
            else
            {
                if (data_curr.frame.size() == data_next.frame.size() &&
                    data_curr.frame.type() == data_next.frame.type())
                {
                    cv::hconcat(data_curr.frame, data_next.frame, canvas);
                    cv::line(canvas,
                             cv::Point(data_curr.frame.cols, 0),
                             cv::Point(data_curr.frame.cols, canvas.rows),
                             cv::Scalar(255, 255, 255),
                             2);
                }
                else
                {
                    canvas = data_curr.frame.clone();
                }

                cv::putText(canvas, "TRACKING LOST / NO MATCHES", cv::Point(10, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
            }

            cv::imshow(win_name, canvas);

            char key = static_cast<char>(cv::waitKey(delay_ms));
            if (key == 27)
                break;
            if (key == 32)
                cv::waitKey(0);
        }

        cv::destroyWindow(win_name);
    }
}