#include <vector>
#include <iostream>
#include <filesystem>
#include <windows.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <fstream>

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
#include "algo/metrics/epipolar_error.h"

std::filesystem::path GetExePath()
{
    wchar_t path[MAX_PATH] = {0};
    GetModuleFileNameW(NULL, path, MAX_PATH);
    return std::filesystem::path(path).parent_path();
}

std::vector<std::pair<algo::FrameID, algo::CameraPose>> LoadGroundTruthTrajectory(const std::string &filepath)
{
    std::ifstream f(filepath);
    nlohmann::json data = nlohmann::json::parse(f);
    std::vector<std::pair<algo::FrameID, algo::CameraPose>> path;

    for (const auto &node : data["trajectory"])
    {
        algo::FrameID id = node["frame_id"];
        algo::CameraPose pose;

        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                pose.R(i, j) = node["R_cw"][i][j];
            }
            pose.T(i) = node["t_cw"][i][0];
        }
        path.emplace_back(id, pose);
    }
    return path;
}

void PrintMatchingErrors(algo::MatchesEpipolarError epi_stats)
{
    std::cout << "\n=========================================\n";
    std::cout << "       EPIPOLAR MATCHING ERROR EVAL       \n";
    std::cout << "=========================================\n";
    std::cout << fmt::format("Mean Distance   : {:.4f} px\n", epi_stats.mean);
    std::cout << fmt::format("Median Distance : {:.4f} px\n", epi_stats.median);
    std::cout << fmt::format("Max Distance    : {:.4f} px\n", epi_stats.max);
    std::cout << fmt::format("Std Deviation   : {:.4f} px\n", epi_stats.std);
    std::cout << "=========================================\n\n";
}

int main(int argc, char *argv[])
{
    auto video_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "trajectory_simulation.mp4").string();
    auto video_gt_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "camera_intrinsics.json").string();
    auto sim_features = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "perfect_tracks.json").string();

    algo::OrbFeauturesDetector features_detector(2000);
    algo::FrameProcessor frame_processor(features_detector, false);
    algo::VideoProcessor video_processor(frame_processor, 7);
    algo::FeaturesMatcher features_matcher;
    algo::VideoFeaturesMatcher video_features_matcher(features_matcher);

    std::vector<algo::FrameData> video_frame_data = video_processor.ProcessVideo(video_file).value();
    std::vector<algo::FrameMatch> video_frames_match = video_features_matcher.MatchesFromVideo(video_frame_data);
    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(video_gt_file).value();

    std::vector<std::pair<algo::FrameID, algo::CameraPose>> gt_path = LoadGroundTruthTrajectory(video_gt_file);
    algo::MatchesEpipolarError epi_stats = algo::EvaluateMatches(video_frames_match, video_frame_data, gt_path, intrinsics.K);
    PrintMatchingErrors(epi_stats);

    // visualizer::VisualizeVideoMatches(video_frames_match, video_frame_data, 4, 1000);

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

    std::cout << "Enter" << std::endl;
    algo::VideoReconstructor video_reconstructor(first_node_computer, graph_sequencer, graph_factory, track_repo);
    auto [sim_frame_data, sim_frames_match] = algo::LoadSimulatorData(sim_features, 5);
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