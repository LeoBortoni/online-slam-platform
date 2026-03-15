#pragma once

#include <string>
#include <expected>
#include <algorithm>

#include <opencv2/opencv.hpp>

#include "core.h"

namespace algo
{
    inline std::expected<Camera, int> GetDefaultCamera(std::string video_filepath)
    {
        cv::VideoCapture cap(video_filepath);

        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video." << std::endl;
            return std::unexpected(-1);
        }

        size_t width = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        size_t height = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

        double f = std::max(width, height) * 1.2;
        // clang-format off
        cv::Mat k = (cv::Mat_<double>(3,3) << f, 0, width/2.0,
                                             0, f, height/2.0,
                                             0, 0, 1);
        // clang-format on

        return Camera{k, cv::Size(width, height)};
    }

    // inline std::expected<Camera, int> GetDefaultCamera(std::string video_filepath)
    // {
    //     cv::VideoCapture cap(video_filepath);

    //     if (!cap.isOpened())
    //     {
    //         std::cerr << "Error: Could not open video." << std::endl;
    //         return std::unexpected(-1);
    //     }

    //     size_t width = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    //     size_t height = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    //     // clang-format off
    //     cv::Mat k = (cv::Mat_<double>(3,3) << 721.5377, 0, 609.5593,
    //                                          0, 721.5377, 172.854,
    //                                          0, 0, 1);
    //     // clang-format on

    //     return Camera{k, cv::Size(width, height)};
    // }
}