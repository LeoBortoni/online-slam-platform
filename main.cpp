
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <filesystem>
#include <windows.h>

#include "algo/video_processor.h"
#include "algo/keypoints_matcher.h"

std::filesystem::path GetExePath()
{
    wchar_t path[MAX_PATH] = {0};
    GetModuleFileNameW(NULL, path, MAX_PATH);
    return std::filesystem::path(path).parent_path();
}

int main(int argc, char *argv[])
{
    auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "sample.mp4").string();
    algo::VideoProcessor processor(3, 2000);

    algo::VideoFrameData video_frame_data = processor.ProcessVideo(video_file).value_or({});

    std::cout << video_frame_data.size() << std::endl;

    algo::VideoDescriptorsMatches video_descriptor_matches = algo::MatchVideoKeypoints(video_frame_data);
    algo::VisualizeVideoMatches(video_frame_data, video_descriptor_matches, 100);

    return 0;
}