#include <expected>
#include <filesystem>
#include <string>

#include <asio/strand.hpp>
#include <asio/thread_pool.hpp>
#include <fmt/format.h>
#include <glog/logging.h>

#include "app/command_parser.h"
#include "core/logging_init.h"
#include "algo/atlas.h"
#include "algo/features/features_detector.h"
#include "algo/features/features_matcher.h"
#include "algo/frame_processor.h"
#include "algo/intrinsics_estimator.h"
#include "algo/key_match_selector.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/odometry/pnp.h"
#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"
#include "algo/repositories/frame_features_repository.h"
#include "algo/repositories/track_repository.h"
#include "algo/scene_graph/first_node_computer.h"
#include "algo/scene_graph/graph_descriptor_updater.h"
#include "algo/scene_graph/graph_node_refiner.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_graph_builder.h"
#include "algo/services/feature_services.h"
#include "algo/services/track_services.h"
#include "model/online_slam_model.h"
#include "services/video_frame_provider.h"
#include "visualizer/online_slam_visualizer.h"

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

    LOG(INFO) << fmt::format("Online SLAM parameters: video={}, intrinsics={}, refine={}, features={}, min_homography_error_px={}, max_track_loss={}",
                             options.video_filepath, options.intrinsics_filepath,
                             options.refine_enabled, options.detector_features, options.min_homography_error_px,
                             options.max_track_loss ? fmt::format("{}", *options.max_track_loss) : std::string("off"));

    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(options.intrinsics_filepath).value();

    services::VideoFrameProvider frame_provider(options.video_filepath);
    algo::OrbFeauturesDetector features_detector(options.detector_features);
    algo::FrameProcessor frame_processor(features_detector, intrinsics, false);
    algo::FeaturesMatcher features_matcher;
    algo::KeyMatchSelector key_match_selector(
        features_matcher,
        algo::KeyFrameCriteria{.min_homography_error_px = options.min_homography_error_px},
        options.max_track_loss);

    algo::Atlas atlas;
    algo::FrameFeaturesRepository frame_features_repo;
    algo::TrackRepository track_repo(&atlas);
    algo::FeatureServices feature_services(&frame_features_repo);
    algo::TrackServices track_services(track_repo);

    algo::PoseGuesser pose_guesser;
    algo::Triangulator triangulator;
    algo::ConsistenceTriangulationFilter triangulation_filter;
    algo::GeometryInitializer geometry_initializer(pose_guesser, triangulator, triangulation_filter);
    algo::FirstNodeComputer first_node_computer(geometry_initializer, track_services, feature_services);

    algo::PnPSolver pnp_solver;
    algo::NodeSequenceComputer node_sequence_computer(intrinsics, pnp_solver, triangulator, triangulation_filter, track_services, feature_services);
    algo::HammingDescriptorComputer descriptor_computer;
    algo::GraphDescriptorUpdater descriptor_updater(feature_services, descriptor_computer, track_services);
    algo::GraphNodeRefiner graph_node_refiner(intrinsics, track_services);
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, track_services, descriptor_updater, graph_node_refiner, options.refine_enabled);

    algo::SceneGraphBuilder scene_graph_builder(intrinsics, first_node_computer, graph_sequencer);
    algo::SceneGraphFactory graph_factory(&atlas);

    asio::thread_pool pool(1);
    model::OnlineSlamModel online_slam_model(frame_provider, frame_processor, key_match_selector,
                                             feature_services, scene_graph_builder, graph_factory);
    visualizer::OnlineSlamVisualizer online_slam_visualizer(intrinsics);

    online_slam_model.Subscribe(asio::make_strand(pool), [&online_slam_visualizer](const model::SlamSnapshot &snapshot)
                                { online_slam_visualizer.Show(snapshot); });

    online_slam_model.Run();
    pool.join();

    return 0;
}
