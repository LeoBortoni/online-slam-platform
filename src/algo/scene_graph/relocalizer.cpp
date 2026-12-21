#include "algo/scene_graph/relocalizer.h"

#include <algorithm>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/scene_graph/localizer.h"
#include "algo/scene_graph/track_at.h"
#include "algo/scene_graph/triangulate_new_tracks.h"
#include "algo/frames_observation.h"

namespace algo
{
    namespace
    {
        std::vector<FrameID> TakeNBefore(std::vector<FrameID> ids, FrameID target_id, int n)
        {
            std::sort(ids.begin(), ids.end());
            auto first_not_smaller = std::ranges::lower_bound(ids, target_id);
            return std::ranges::subrange(ids.begin(), first_not_smaller) |
                   std::views::reverse |
                   std::views::take(n) |
                   std::ranges::to<std::vector<FrameID>>();
        }

        ImageFeatures FromTracks(const std::map<TrackID, Observation> &obs, const std::vector<TrackID> &track_ids)
        {
            ImageFeatures imf;
            imf.feature_pts.reserve(track_ids.size());
            imf.descriptors.reserve(track_ids.size());

            for (auto id : track_ids)
            {
                imf.feature_pts.push_back(FeaturePoint{.x = obs.at(id).pt2d.x(), .y = obs.at(id).pt2d.y()});
                imf.descriptors.push_back(obs.at(id).descriptor);
            }

            return imf;
        }

        LocalizationProblem BuildPnPProblem(FrameID frame_id,
                                            const ImageFeatures &ref_if,
                                            const World &world,
                                            const std::vector<FrameID> &n_previous,
                                            const IFeaturesMatcher &matcher)
        {
            LocalizationProblem problem{.frame_id = frame_id, .items = {}};

            for (FrameID prev_id : n_previous)
            {
                Node prev = world.GetNode(prev_id);
                auto track_ids = prev.observations | std::views::keys | std::ranges::to<std::vector<TrackID>>();
                ImageFeatures prev_if = FromTracks(prev.observations, track_ids);
                Tracks prev_tracks = world.GetTracks(track_ids);
                std::vector<FeatureMatch> matches = matcher.GetMatch(ref_if, prev_if);

                for (const FeatureMatch &match : matches)
                {
                    FeaturePoint fp = ref_if.feature_pts[match.feature_1_idx];
                    TrackID track_id = track_ids[match.feature_2_idx];
                    problem.items.push_back({.track_id = track_id,
                                             .pt2d = Eigen::Vector2d(fp.x, fp.y),
                                             .pt3d = prev_tracks.at(track_id).pt3d,
                                             .descriptor = ref_if.DescriptorAt(match.feature_1_idx)});
                }

                LOG(INFO) << fmt::format("Relocalization against Node {}: {} matches over {} tracks", prev_id, matches.size(), track_ids.size());
            }

            LOG(INFO) << fmt::format("Relocalization problem: {} 3D-2D pairs from {} nodes", problem.items.size(), n_previous.size());

            return problem;
        }
    }

    Relocalizer::Relocalizer(const Intrinsics &intrinsics, IFeaturesMatcher &matcher, GraphNodeRefiner &node_refiner, size_t min_new_obs)
        : min_new_obs_(min_new_obs), intrinsics_(intrinsics), matcher_(matcher), node_refiner_(node_refiner) {}

    void Relocalizer::Triangulate(World &world, const FrameData &reference, const FrameData &candidate) const
    {
        const Node reference_node = world.GetNode(reference.id);
        const Node candidate_node = world.GetNode(candidate.id);

        auto is_tracked = [&](const FeatureMatch &match)
        {
            const FeaturePoint &pt1 = reference.frame_features.feature_pts[match.feature_1_idx];
            const FeaturePoint &pt2 = candidate.frame_features.feature_pts[match.feature_2_idx];
            return TrackAt(reference_node, Eigen::Vector2d(pt1.x, pt1.y)) || TrackAt(candidate_node, Eigen::Vector2d(pt2.x, pt2.y));
        };

        FrameMatch frame_matches{.frame1 = reference.id,
                                 .frame2 = candidate.id,
                                 .features_match = matcher_.GetMatch(
                                     reference.frame_features,
                                     candidate.frame_features)};
        const size_t match_count = frame_matches.features_match.size();
        std::erase_if(frame_matches.features_match, is_tracked);

        LOG(INFO) << fmt::format("Relocalization triangulation against Node {}: {} matches, {} untracked",
                                 reference.id, match_count, frame_matches.features_match.size());

        TriangulateNewTracks(world,
                             intrinsics_,
                             ToFramesObservationMatches(frame_matches,
                                                        reference.frame_features,
                                                        candidate.frame_features));
    }

    bool Relocalizer::Relocalize(World &world, const FrameData &reference, const FrameData &candidate)
    {
        constexpr int kNeightbours = 4;
        std::vector<FrameID> n_previous = TakeNBefore(world.ListAllNodes(), candidate.id, kNeightbours);

        LocalizationProblem problem = BuildPnPProblem(candidate.id, candidate.frame_features, world, n_previous, matcher_);
        std::optional<Localization> localization = Localize(intrinsics_, problem);

        if (!localization.has_value())
        {
            LOG(INFO) << fmt::format("Relocalization failed at Frame {}: no PnP solution", candidate.id);
            return false;
        }

        Node new_node{.id = candidate.id, .pose = localization->pose, .observations = std::move(localization->observations)};

        // The same track can be matched from several nodes, so the inliers are more than the observations.
        if (new_node.observations.size() < min_new_obs_)
        {
            LOG(INFO) << fmt::format("Relocalization failed at Frame {}: less than {} tracks observed", candidate.id, min_new_obs_);
            return false;
        }

        world.AddNode(new_node);
        Triangulate(world, reference, candidate);
        node_refiner_.RefineGraphNode(world, candidate.id);

        return true;
    }
}
