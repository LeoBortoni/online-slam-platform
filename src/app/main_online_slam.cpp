#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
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
#include "algo/intrinsics.h"
#include "algo/key_match_selector.h"
#include "algo/scene_graph/relocalizer.h"
#include "algo/scene_graph/graph_node_refiner.h"
#include "algo/scene_graph/node_sequence_localizer.h"
#include "algo/scene_graph/world_sequence_builder.h"
#include "controller/keyframe_controller.h"
#include "model/online_slam_model.h"
#include "services/video_frame_provider.h"
#include "visualizer/online_slam_visualizer.h"
#include "visualizer/scene.h"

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

    std::ifstream config_file(options.config_filepath);
    LOG(INFO) << fmt::format("Config file {}:\n{}", options.config_filepath,
                             std::string(std::istreambuf_iterator<char>(config_file), std::istreambuf_iterator<char>()));

    LOG(INFO) << fmt::format("Online SLAM parameters: video={}, intrinsics={}, refine={}, features={}, min_homography_error_px={}, max_track_loss={}",
                             options.video_filepath, options.intrinsics_filepath,
                             options.refine_enabled, options.detector_features, options.min_homography_error_px,
                             options.max_track_loss ? fmt::format("{}", *options.max_track_loss) : std::string("off"));

    algo::Intrinsics intrinsics = algo::Intrinsics::FromJsonFile(options.intrinsics_filepath).value();

    services::VideoFrameProvider frame_provider(options.video_filepath);
    algo::OrbFeauturesDetector features_detector(options.detector_features);
    algo::FrameProcessor frame_processor(features_detector, intrinsics, false);
    algo::FeaturesMatcher features_matcher;
    algo::KeyMatchSelector key_match_selector(
        features_matcher,
        algo::KeyFrameCriteria{.min_homography_error_px = options.min_homography_error_px},
        options.max_track_loss);
    controller::KeyFrameController keyframe_controller(key_match_selector);

    algo::GraphNodeRefiner graph_node_refiner(intrinsics);
    algo::NodeSequenceLocalizer node_sequence_localizer(intrinsics, graph_node_refiner, options.refine_enabled);

    algo::WorldSequenceBuilder world_sequence_builder(intrinsics, node_sequence_localizer);
    algo::Relocalizer relocalizer(intrinsics, features_matcher, graph_node_refiner);

    asio::thread_pool pool(1);
    model::OnlineSlamModel online_slam_model(frame_provider, frame_processor, keyframe_controller,
                                             world_sequence_builder, relocalizer);
    visualizer::OnlineSlamVisualizer online_slam_visualizer(
        visualizer::CameraIntrinsics{.matrix = intrinsics.K().cast<float>(),
                                     .width = static_cast<int>(intrinsics.Width()),
                                     .height = static_cast<int>(intrinsics.Height())});

    online_slam_model.Subscribe(asio::make_strand(pool), [&online_slam_visualizer](const model::SlamSnapshot &snapshot)
                                { online_slam_visualizer.Show(snapshot); });

    online_slam_model.Run();
    pool.join();

    return 0;
}
