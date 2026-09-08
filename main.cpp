#include <vector>
#include <filesystem>
#include <windows.h>
#include <glog/logging.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <fstream>

#include "algo/atlas.h"
#include "algo/repositories/frame_features_repository.h"
#include "algo/services/feature_services.h"
#include "algo/services/track_services.h"
#include "algo/scene_graph/graph_descriptor_updater.h"
#include "algo/features/features_detector.h"
#include "algo/features/features_matcher.h"
#include "algo/frame_processor.h"
#include "algo/intrinsics_estimator.h"
#include "core/logging_init.h"
#include "algo/video_features_matcher.h"
#include "algo/video_processor.h"
#include "algo/video_reconstructor.h"
#include "visualizer/cloud_visualizer.h"
#include "visualizer/video_matches.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "services/serializer.h"
#include "services/deserializer.h"
#include "algo/metrics/epipolar_error.h"
#include "algo/frames_observation.h"

std::filesystem::path GetExePath()
{
    wchar_t path[MAX_PATH] = {0};
    GetModuleFileNameW(NULL, path, MAX_PATH);
    return std::filesystem::path(path).parent_path();
}

int main(int argc, char *argv[])
{
    constexpr bool kLocalRefinementEnabled = true;

    core::InitLogging(argv[0], GetExePath() / ".." / ".." / ".." / "logs");

    auto video_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "trajectory_simulation.mp4").string();
    auto intrinsics_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "camera_intrinsics.json").string();
    auto sim_fobs_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "f_obs_matches_nominal.json").string();

    algo::OrbFeauturesDetector features_detector(2000);
    algo::FrameProcessor frame_processor(features_detector, false);
    algo::VideoProcessor video_processor(frame_processor, 5);
    algo::FeaturesMatcher features_matcher;
    algo::VideoFeaturesMatcher video_features_matcher(features_matcher);

    std::vector<algo::FrameData> video_frame_data = video_processor.ProcessVideo(video_file).value();
    std::vector<algo::FrameMatch> video_frames_match = video_features_matcher.MatchesFromVideo(video_frame_data);
    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(intrinsics_file).value();

    // visualizer::VisualizeVideoMatches(video_frames_match, video_frame_data, 4, 1000);

    algo::PoseGuesser pose_guesser;
    algo::Triangulator triangulator;
    algo::ConsistenceTriangulationFilter triangulation_filter;
    algo::GeometryInitializer geometry_initializer(pose_guesser, triangulator, triangulation_filter);
    std::unique_ptr<algo::Atlas> atlas_ptr = std::make_unique<algo::Atlas>();
    algo::FrameFeaturesRepository frame_features_repo;
    algo::TrackRepository track_repo(atlas_ptr.get());
    algo::FeatureServices feature_services(&frame_features_repo);
    algo::TrackServices track_services(track_repo);
    for (const algo::FrameData &fd : video_frame_data)
    {
        feature_services.Add(fd.id, fd.frame_features);
    }
    algo::HammingDescriptorComputer descriptor_computer;
    algo::GraphDescriptorUpdater descriptor_updater(feature_services, descriptor_computer, track_services);
    algo::FirstNodeComputer first_node_computer(geometry_initializer, track_services, feature_services);
    algo::PnPSolver pnp_solver;
    algo::NodeSequenceComputer node_sequence_computer(intrinsics, pnp_solver, triangulator, triangulation_filter, track_services, feature_services);
    algo::SceneGraphFactory graph_factory(atlas_ptr.get());
    algo::GraphNodeRefiner graph_node_refiner(intrinsics, track_services);
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, track_services, descriptor_updater, graph_node_refiner, kLocalRefinementEnabled);

    algo::VideoReconstructor video_reconstructor(first_node_computer, graph_sequencer, graph_factory, track_services);
    std::vector<algo::FramesObsevationMatches> simulator_fobs = services::DeserializeFramesObservationMatches(sim_fobs_file);
    std::vector<algo::FramesObsevationMatches> frames_observations = algo::ToFramesObservationMatches(video_frame_data, video_frames_match);

    try
    {
        LOG(INFO) << "Starts reconstruction";
        auto res2 = video_reconstructor.Reconstruct(intrinsics, frames_observations);
        LOG(INFO) << "Ends reconstruction";
        visualizer::PlotReconstruction(res2.value().get(), &track_services, intrinsics);

        auto output_graph = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "graph_result.json").string();
        auto output_frames_observation = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "frames_observation_result.json").string();
        services::SerializeGraph(res2.value().get(), output_graph);
        services::SerializeFramesObservationMatches(frames_observations, output_frames_observation);
    }
    catch (std::exception e)
    {
        LOG(INFO) << std::format("Exception: {}", e.what());
    }

    return 0;
}