#pragma once

#include <vector>
#include <optional>
#include <map>
#include <opencv2/opencv.hpp>
#include <expected>

#include "core.h"

namespace algo
{
    enum class TrackerError
    {
        kTooFewDescriptors,
        kFrameMismatch
    };

    struct Track
    {
        cv::Point3f pt_3d;
        std::map<FrameID, KeyPointID> observations;
    };

    struct ChainLink
    {
        FrameID query_frame;
        FrameID train_frame;
        CameraPose train_pose;
        std::vector<FeatureMatch> known_matches;
        std::vector<Track> new_tracks;
    };

    class ReconstructionMap
    {
    public:
        ReconstructionMap(FrameID origin_frame_id, const CameraPose &origin_pose)
        {
            poses_[origin_frame_id] = origin_pose;
        }

        void AddChainLink(const ChainLink &link)
        {
            poses_[link.train_frame] = link.train_pose;

            for (const FeatureMatch &match : link.known_matches)
            {
                auto it = point_to_track_.find({link.query_frame, static_cast<KeyPointID>(match.feature_query_idx)});
                if (it != point_to_track_.end())
                {
                    TrackID tid = it->second;
                    tracks_.at(tid).observations[link.train_frame] = static_cast<KeyPointID>(match.feature_train_idx);
                    point_to_track_[{link.train_frame, static_cast<KeyPointID>(match.feature_train_idx)}] = tid;
                }
            }

            for (const Track &track : link.new_tracks)
            {
                TrackID new_id = next_track_id_++;
                tracks_[new_id] = track;

                for (const auto &[fid, kpid] : track.observations)
                {
                    point_to_track_[{fid, kpid}] = new_id;
                }
            }
        }

        std::optional<TrackID> GetTrackID(FrameID frame_id, KeyPointID kp_id) const
        {
            auto it = point_to_track_.find({frame_id, kp_id});
            if (it != point_to_track_.end())
                return it->second;
            return std::nullopt;
        }

        const CameraPose &GetPose(FrameID id) const { return poses_.at(id); }
        const Track &GetTrack(TrackID id) const { return tracks_.at(id); }
        const std::map<FrameID, CameraPose> &GetAllPoses() const { return poses_; }
        const std::map<TrackID, Track> &GetAllTracks() const { return tracks_; }

    private:
        std::map<FrameID, CameraPose> poses_;
        std::map<TrackID, Track> tracks_;
        std::map<std::pair<FrameID, KeyPointID>, TrackID> point_to_track_;
        TrackID next_track_id_{0};
    };

    std::expected<ReconstructionMap, TrackerError> BuildReconstruction(
        const Intrinsics &intrinsics,
        const std::vector<FrameData> &frames,
        const std::vector<FrameMatch> &descriptor_matches);
}