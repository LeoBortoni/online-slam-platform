#include <expected>
#include <filesystem>
#include <string>

#include <asio/strand.hpp>
#include <asio/thread_pool.hpp>
#include <fmt/format.h>
#include <glog/logging.h>

#include "app/command_parser.h"
#include "core/logging_init.h"
#include "algo/features/features_detector.h"
#include "algo/features/features_matcher.h"
#include "algo/frame_processor.h"
#include "algo/intrinsics_estimator.h"
#include "algo/key_match_selector.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/odometry/pnp.h"
#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"
#include "algo/scene_graph/first_node_computer.h"
#include "algo/scene_graph/graph_node_refiner.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/scene_graph/scene_graph_builder.h"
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

    algo::PoseGuesser pose_guesser;
    algo::Triangulator triangulator;
    algo::ConsistenceTriangulationFilter triangulation_filter;
    algo::GeometryInitializer geometry_initializer(pose_guesser, triangulator, triangulation_filter);
    algo::FirstNodeComputer first_node_computer(geometry_initializer);

    algo::PnPSolver pnp_solver;
    algo::NodeSequenceComputer node_sequence_computer(intrinsics, pnp_solver, triangulator, triangulation_filter);
    algo::GraphNodeRefiner graph_node_refiner(intrinsics);
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, graph_node_refiner, options.refine_enabled);

    algo::SceneGraphBuilder scene_graph_builder(intrinsics, first_node_computer, graph_sequencer);

    asio::thread_pool pool(1);
    model::OnlineSlamModel online_slam_model(frame_provider, frame_processor, key_match_selector, scene_graph_builder);
    visualizer::OnlineSlamVisualizer online_slam_visualizer(intrinsics);

    online_slam_model.Subscribe(asio::make_strand(pool), [&online_slam_visualizer](const model::SlamSnapshot &snapshot)
                                { online_slam_visualizer.Show(snapshot); });

    online_slam_model.Run();
    pool.join();

    return 0;
}
