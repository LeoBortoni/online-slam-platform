
#include <vector>
#include <iostream>
#include <filesystem>
#include <windows.h>

#include "algo/video_processor.h"
#include "algo/keypoints_matcher.h"
#include "algo/i_intrinsics_estimator.h"
#include "algo/tracker.h"
#include "visualizer/cloud_visualizer.h"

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

    algo::OrbFeauturesDetector features_detector(2000);
    algo::VideoProcessor video_processor(features_detector, 5);

    algo::VideoFrameData video_frame_data = video_processor.ProcessVideo(video_file, false).value();

    algo::VideoDescriptorsMatches video_descriptor_matches = algo::MatchVideoKeypoints(video_frame_data);
    // algo::VisualizeVideoMatches(video_frame_data, video_descriptor_matches, 1000);

    algo::Intrinsics intrinsics = algo::DefaultIntrinsics(video_file).GetIntrinsics().value();
    // algo::Camera camera_matrix = algo::GivenIntrinsics(video_file, 721.5377, 721.5377, 609.559, 172.854).GetIntrinsics().value();

    auto res = algo::BuildReconstruction(intrinsics, video_frame_data, video_descriptor_matches);
    visualizer::PlotReconstruction(res.value(), intrinsics);

    return 0;
}