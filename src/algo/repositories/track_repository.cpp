#include "algo/repositories/track_repository.h"

namespace algo
{
    TrackRepository::TrackRepository(Atlas *atlas) : atlas_(atlas)
    {
    }

    TrackID TrackRepository::RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        Track track = atlas_->CreateTrack(pt3d, descriptor);
        atlas_->AddTrack(track);
        return track.id;
    }

    void TrackRepository::Update(const Track &track)
    {
        atlas_->GetTrack(track.id) = track;
    }

    const Track &TrackRepository::GetTrack(TrackID id) const
    {
        return atlas_->GetTrack(id);
    }

    std::span<const Track *const> TrackRepository::GetAllTracks() const
    {
        return atlas_->GetAllTracks();
    }
}