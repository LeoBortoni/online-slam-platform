#include <expected>
#include <optional>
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
#include "algo/odometry/keyframe_selector.h"
#include "algo/frame_processor.h"
#include "algo/intrinsics_estimator.h"
#include "core/logging_init.h"
#include "algo/key_match_selector.h"
#include "algo/video_processor.h"
#include "algo/video_reconstructor.h"
#include "visualizer/cloud_visualizer.h"
#include "visualizer/video_matches.h"
#include "algo/scene_graph/graph_sequencer.h"
#include "services/serializer.h"
#include "services/deserializer.h"
#include "algo/metrics/epipolar_error.h"
#include "algo/frames_observation.h"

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

    LOG(INFO) << fmt::format("Parameters: video={}, intrinsics={}, refine={}, features={}, min_homography_error_px={}, max_track_loss={}",
                             options.video_filepath, options.intrinsics_filepath,
                             options.refine_enabled, options.detector_features, options.min_homography_error_px,
                             options.max_track_loss ? fmt::format("{}", *options.max_track_loss) : std::string("off"));

    algo::OrbFeauturesDetector features_detector(options.detector_features);
    algo::FrameProcessor frame_processor(features_detector, false);
    algo::VideoProcessor video_processor(frame_processor, 1);
    algo::FeaturesMatcher features_matcher;
    algo::KeyMatchSelector key_match_selector(
        features_matcher,
        algo::KeyFrameCriteria{.min_homography_error_px = options.min_homography_error_px},
        options.max_track_loss);

    std::vector<algo::FrameData> video_frame_data = video_processor.ProcessVideo(options.video_filepath).value();
    std::vector<algo::FrameMatch> video_frames_match;
    for (const algo::FrameData &frame_data : video_frame_data)
    {
        if (std::optional<algo::FrameMatch> keyframe = key_match_selector.Append(frame_data))
        {
            video_frames_match.push_back(std::move(*keyframe));
        }
    }
    LOG(INFO) << fmt::format("Keyframes selected: {} from {} frames", video_frames_match.size(), video_frame_data.size());
    algo::Intrinsics intrinsics = algo::IntrinsicsEstimator::FromJsonFile(options.intrinsics_filepath).value();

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
    algo::GraphSequencer graph_sequencer(intrinsics, node_sequence_computer, track_services, descriptor_updater, graph_node_refiner, options.refine_enabled);

    algo::VideoReconstructor video_reconstructor(first_node_computer, graph_sequencer, graph_factory, track_services);
    std::vector<algo::FramesObsevationMatches> frames_observations = algo::ToFramesObservationMatches(video_frame_data, video_frames_match);

    try
    {
        LOG(INFO) << "Starts reconstruction";
        auto res2 = video_reconstructor.Reconstruct(intrinsics, frames_observations);
        LOG(INFO) << "Ends reconstruction";

        auto output_graph = (std::filesystem::path(PROJECT_ROOT_DIR) / "simulator" / "out" / "graph_result.json").string();
        services::SerializeGraph(res2.value().get(), output_graph);

        visualizer::PlotReconstruction(res2.value().get(), &track_services, intrinsics);
    }
    catch (std::exception e)
    {
        LOG(INFO) << std::format("Exception: {}", e.what());
    }

    return 0;
}
