#include "algo/scene_graph/node_sequence_localizer.h"

#include <optional>
#include <utility>
#include <vector>

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/log_node_error.h"
#include "algo/scene_graph/localizer.h"
#include "algo/scene_graph/track_at.h"
#include "algo/scene_graph/triangulate_new_tracks.h"

namespace algo
{
    namespace
    {
        struct SequenceProblem
        {
            LocalizationProblem localization;
            FramesObsevationMatches triangulation;
        };

        FramesObsevationMatches Select(const FramesObsevationMatches &obs, const std::vector<size_t> &idxs)
        {
            FramesObsevationMatches selected{.frame1_id = obs.frame1_id,
                                             .frame2_id = obs.frame2_id,
                                             .pts2d_1 = obs.pts2d_1(Eigen::all, idxs),
                                             .pts2d_2 = obs.pts2d_2(Eigen::all, idxs),
                                             .descriptors_1 = {},
                                             .descriptors_2 = {}};

            for (size_t idx : idxs)
            {
                selected.descriptors_1.push_back(obs.descriptors_1[idx]);
                selected.descriptors_2.push_back(obs.descriptors_2[idx]);
            }

            return selected;
        }

        SequenceProblem BuildSequenceProblem(const Node &node_1, const Tracks &node_1_tracks, const FramesObsevationMatches &obs)
        {
            LocalizationProblem localization{.frame_id = obs.frame2_id, .items = {}};
            std::vector<size_t> untracked_idxs;

            for (size_t i = 0; i < obs.MatchCount(); ++i)
            {
                FeatureCorrespondence match = obs.MatchAt(i);
                std::optional<TrackID> track_id = TrackAt(node_1, match.pt2d_1);

                if (!track_id)
                {
                    untracked_idxs.push_back(i);
                    continue;
                }

                localization.items.push_back({.track_id = *track_id,
                                              .pt2d = match.pt2d_2,
                                              .pt3d = node_1_tracks.at(*track_id).pt3d,
                                              .descriptor = match.descriptor_2});
            }

            return SequenceProblem{.localization = std::move(localization),
                                   .triangulation = Select(obs, untracked_idxs)};
        }
    }

    bool NodeSequenceLocalizer::LocalizeSequence(World &world, const FramesObsevationMatches &obs)
    {
        FrameID id_1 = obs.frame1_id;
        FrameID id_2 = obs.frame2_id;

        LOG(INFO) << fmt::format("Preparing sequence from Frame {} to Frame {}", id_1, id_2);

        const Node node_1 = world.GetNode(id_1);
        const Tracks node_1_tracks = world.GetTracksForNodes({id_1});
        const SequenceProblem problem = BuildSequenceProblem(node_1, node_1_tracks, obs);

        LOG(INFO) << fmt::format("Sequence problem: {} matches, {} 3D-2D pairs over the {} tracks of Node {}, {} untracked",
                                 obs.MatchCount(), problem.localization.items.size(), node_1.observations.size(), id_1,
                                 problem.triangulation.MatchCount());

        std::optional<Localization> localization = Localize(intrinsics_, problem.localization);

        if (!localization)
        {
            LOG(INFO) << fmt::format("Tracking lost at Frame {}: no PnP solution from {} 3D-2D pairs",
                                     id_2, problem.localization.items.size());
            return false;
        }

        world.AddNode(Node{.id = id_2, .pose = localization->pose, .observations = std::move(localization->observations)});

        TriangulateNewTracks(world, intrinsics_, problem.triangulation);

        if (local_refinement_enabled_)
        {
            graph_node_refiner_.RefineGraphNode(world, id_2);
        }

        const Node node_2 = world.GetNode(id_2);

        LOG(INFO) << fmt::format("--- Frame {} ---", id_2);
        LOG(INFO) << fmt::format("Tracks Observed: {}", node_2.observations.size());

        LogNodeReprojectionError(intrinsics_, node_2, world.GetTracksForNodes({id_2}));

        return true;
    }
}
