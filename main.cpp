
#include <vector>
#include <iostream>
#include <filesystem>
#include <windows.h>

#include "algo/atlas.h"
#include "algo/features/features_detector.h"
#include "algo/features/features_matcher.h"
#include "algo/frame_processor.h"
#include "algo/intrinsics_estimator.h"
#include "algo/tracker.h"
#include "algo/video_features_matcher.h"
#include "algo/video_processor.h"
#include "algo/video_reconstructor.h"
#include "visualizer/cloud_visualizer.h"
#include "visualizer/cloud_visualizer_2.h"
#include "visualizer/video_matches.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "services/serializer.h"
#include "algo/load_simulator.h"

std::filesystem::path GetExePath()
{
    wchar_t path[MAX_PATH] = {0};
    GetModuleFileNameW(NULL, path, MAX_PATH);
    return std::filesystem::path(path).parent_path();
}

int main(int argc, char *argv[])
{
    auto video_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "trajectory_simulation.mp4").string();
    // auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "sample.mp4").string();
    //  auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "sample2.mp4").string();
    // auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "video.mp4").string();
    // auto video_file = (GetExePath() / ".." / ".." / ".." / "assets" / "video2.avi").string();

    auto video_gt_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "camera_intrinsics.json").string();
    auto sim_features = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "perfect_tracks.json").string();

    algo::OrbFeauturesDetector features_detector(2000);
    algo::FrameProcessor frame_processor(features_detector, false);
    algo::VideoProcessor video_processor(frame_processor, 3);
    algo::FeaturesMatcher features_matcher;
    algo::VideoFeaturesMatcher video_features_matcher(features_matcher);

    std::vector<algo::FrameData> video_frame_data = video_processor.ProcessVideo(video_file).value();

    std::vector<algo::FrameMatch> video_frames_match = video_features_matcher.MatchesFromVideo(video_frame_data);
    visualizer::VisualizeVideoMatches(video_frames_match, video_frame_data, 4, 1000);

    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(video_gt_file).value();
    // algo::Intrinsics intrinsics = algo::DefaultIntrinsics(video_file).GetIntrinsics().value();
    // algo::Intrinsics intrinsics = algo::IntrinsicsEstimator(video_file, 721.5377, 721.5377, 609.559, 172.854).GetIntrinsics().value();

    auto res = algo::BuildReconstruction(intrinsics, video_frame_data, video_frames_match);
    visualizer::PlotReconstruction(res.value(), intrinsics);
    algo::PoseGuesser pose_guesser;
    algo::Triangulator triangulator;
    algo::ConsistenceTriangulationFilter triangulation_filter;
    algo::GeometryInitializer geometry_initializer(pose_guesser, triangulator, triangulation_filter);
    algo::FirstNodeComputer first_node_computer(geometry_initializer);
    algo::PnPSolver pnp_solver;
    algo::NodeSequenceComputer node_sequence_computer(intrinsics, pnp_solver, triangulator, triangulation_filter);
    std::unique_ptr<algo::Atlas> atlas_ptr = std::make_unique<algo::Atlas>();
    algo::TrackRepository track_repo(atlas_ptr.get());
    algo::SceneGraphFactory graph_factory(atlas_ptr.get());
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, track_repo);

    std::cout
        << "Enter" << std::endl;
    algo::VideoReconstructor video_reconstructor(first_node_computer, graph_sequencer, graph_factory, track_repo);
    auto [sim_frame_data, sim_frames_match] = algo::LoadSimulatorData(sim_features, 3);
    auto res2 = video_reconstructor.Reconstruct(intrinsics, video_frame_data, video_frames_match);
    std::cout << "Out" << std::endl;
    visualizer::PlotReconstruction2(res2.value().get(), &track_repo, intrinsics);

    auto output_graph = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "graph_result.json").string();
    auto output_features_match = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "matchs_result.json").string();
    auto output_features_detected = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "detected_features.json").string();
    services::SerializeGraph(res2.value().get(), output_graph);
    services::SerializeMatchedFeatures(video_frame_data, video_frames_match, output_features_match);
    services::SerializeDetectedFeatures(video_frame_data, output_features_detected);

    return 0;
}