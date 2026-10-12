#include <vector>
#include <filesystem>
#include <windows.h>
#include <glog/logging.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <fstream>

#include "app/command_parser.h"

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

void Reconstruct(algo::Intrinsics intrinsics, std::string fbs_nominal, bool refine_enabled, rerun::RecordingStream *rec_ptr)
{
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
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, track_services, descriptor_updater, graph_node_refiner, refine_enabled);

    algo::VideoReconstructor video_reconstructor(first_node_computer, graph_sequencer, graph_factory, track_services);
    std::vector<algo::FramesObsevationMatches> simulator_fobs = services::DeserializeFramesObservationMatches(fbs_nominal);
    LOG(INFO) << "Starts reconstruction";
    auto res2 = video_reconstructor.Reconstruct(intrinsics, simulator_fobs);
    LOG(INFO) << "Ends reconstruction";
    auto output_graph = (std::filesystem::path(PROJECT_ROOT_DIR) / "simulator" / "out" / "graph_result.json").string();
    services::SerializeGraph(res2.value().get(), output_graph);
    visualizer::PlotReconstruction(res2.value().get(), &track_services, intrinsics, rec_ptr);
}

int main(int argc, char *argv[])
{
    core::InitLogging(argv[0], std::filesystem::path(PROJECT_ROOT_DIR) / "logs");

    std::expected<app::CommandLineOptions, std::string> parsed_options = app::ParseCommandLine(argc, argv);

    if (!parsed_options)
    {
        LOG(ERROR) << parsed_options.error();
        return 1;
    }

    const app::CommandLineOptions &options = parsed_options.value();

    auto sim_fobs_file2 = options.nominal_filepath;

    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(options.intrinsics_filepath).value();
    rerun::RecordingStream rec("Reconstruction");
    auto err = rec.spawn();
    Reconstruct(intrinsics, sim_fobs_file2, options.refine_enabled, &rec);

    return 0;
}