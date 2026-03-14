
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <filesystem>
#include <windows.h>

#include "algo/video_processor.h"
#include "algo/keypoints_matcher.h"
#include "algo/camera_matrix.h"
#include "algo/tracker.h"
#include "algo/cloud_vizualizer.h"

std::filesystem::path GetExePath()
{
    wchar_t path[MAX_PATH] = {0};
    GetModuleFileNameW(NULL, path, MAX_PATH);
    return std::filesystem::path(path).parent_path();
}

int main(int argc, char *argv[])
{
    auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "sample.mp4").string();
    //  auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "sample2.mp4").string();
    // auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "video.mp4").string();
    // auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "video2.avi").string();
    algo::VideoProcessor processor(5, 2000);

    algo::VideoFrameData video_frame_data = processor.ProcessVideo(video_file).value();

    algo::VideoDescriptorsMatches video_descriptor_matches = algo::MatchVideoKeypoints(video_frame_data);
    // algo::VisualizeVideoMatches(video_frame_data, video_descriptor_matches, 1000);

    algo::Camera camera_matrix = algo::GetDefaultCamera(video_file).value();

    auto res = algo::BuildReconstruction(camera_matrix, video_frame_data, video_descriptor_matches);
    algo::vizualizer::PlotReconstruction(res.value(), camera_matrix);

    return 0;
}