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

void Reconstruct(algo::Intrinsics intrinsics, std::string fbs_nominal, rerun::RecordingStream *rec_ptr)
{

    constexpr bool kLocalRefinementEnabled = true;

    algo::PoseGuesser pose_guesser;
    algo::Triangulator triangulator;
    algo::ConsistenceTriangulationFilter triangulation_filter;
    algo::GeometryInitializer geometry_initializer(pose_guesser, triangulator, triangulation_filter);
    std::unique_ptr<algo::Atlas> atlas_ptr = std::make_unique<algo::Atlas>();
    algo::TrackRepository track_repo(atlas_ptr.get());
    algo::FeatureServices feature_services(nullptr);
    algo::TrackServices track_services(track_repo);
    algo::HammingDescriptorComputer descriptor_computer;
    algo::GraphDescriptorUpdater descriptor_updater(feature_services, descriptor_computer, track_services);
    algo::FirstNodeComputer first_node_computer(geometry_initializer, track_services, feature_services);
    algo::PnPSolver pnp_solver;
    algo::NodeSequenceComputer node_sequence_computer(intrinsics, pnp_solver, triangulator, triangulation_filter, track_services, feature_services);
    algo::SceneGraphFactory graph_factory(atlas_ptr.get());
    algo::GraphNodeRefiner graph_node_refiner(intrinsics, track_services);
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, track_services, descriptor_updater, graph_node_refiner, kLocalRefinementEnabled);

    algo::VideoReconstructor video_reconstructor(first_node_computer, graph_sequencer, graph_factory, track_services);
    std::vector<algo::FramesObsevationMatches> simulator_fobs = services::DeserializeFramesObservationMatches(fbs_nominal);
    LOG(INFO) << "Starts reconstruction";
    auto res2 = video_reconstructor.Reconstruct(intrinsics, simulator_fobs);
    LOG(INFO) << "Ends reconstruction";
    visualizer::PlotReconstruction(res2.value().get(), &track_services, intrinsics, rec_ptr);
}

int main(int argc, char *argv[])
{
    core::InitLogging(argv[0], GetExePath() / ".." / ".." / ".." / "logs");

    auto intrinsics_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "camera_intrinsics.json").string();
    auto sim_fobs_file2 = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "f_obs_matches_nominal.json").string();
    // auto sim_fobs_file = (GetExePath() / ".." / ".." / ".." / "simulator" / "out" / "frames_observation_nominal_tilted.json").string();

    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(intrinsics_file).value();
    rerun::RecordingStream rec("Reconstruction");
    auto err = rec.spawn();
    // Reconstruct(intrinsics, sim_fobs_file, &rec);
    Reconstruct(intrinsics, sim_fobs_file2, &rec);

    return 0;
}