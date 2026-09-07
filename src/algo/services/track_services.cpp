#include "algo/services/track_services.h"

namespace algo
{
    TrackServices::TrackServices(TrackRepository &track_repo)
        : track_repo_(track_repo)
    {
    }

    TrackServices::Observations TrackServices::RegisterCorrespondence(const FeatureCorrespondence &match,
                                                                      const Eigen::Vector3d &pt3d,
                                                                      const Descriptor &descriptor)
    {
        TrackID track_id = track_repo_.RegisterTrack(pt3d, descriptor);

        Observations novel_obs;

        novel_obs.node1_obs.frame_id = match.frame1_id;
        novel_obs.node1_obs.track_id = track_id;
        novel_obs.node1_obs.feature_idx = match.feature_idx_1;
        novel_obs.node1_obs.pt2d = match.pt2d_1;

        novel_obs.node2_obs.frame_id = match.frame2_id;
        novel_obs.node2_obs.track_id = track_id;
        novel_obs.node2_obs.feature_idx = match.feature_idx_2;
        novel_obs.node2_obs.pt2d = match.pt2d_2;

        return novel_obs;
    }

    TrackID TrackServices::RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        return track_repo_.RegisterTrack(pt3d, descriptor);
    }

    void TrackServices::Update(const Track &track)
    {
        track_repo_.Update(track);
    }

    const Track &TrackServices::GetTrack(TrackID id) const
    {
        return track_repo_.GetTrack(id);
    }

    std::span<const Track *const> TrackServices::GetAllTracks() const
    {
        return track_repo_.GetAllTracks();
    }
}
