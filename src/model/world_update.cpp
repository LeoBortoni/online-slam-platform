#include "model/world_update.h"

#include "algo/camera_pose.h"

namespace model
{
    WorldUpdate TakeWorldUpdate(const algo::World &world, const std::vector<algo::FrameID> &node_ids)
    {
        WorldUpdate update;

        for (algo::FrameID node_id : node_ids)
        {
            const algo::CameraPose pose = world.GetNode(node_id).pose;
            update.poses.insert_or_assign(node_id, Pose{.center = pose.CentreInWorld(), .rotation = pose.Rwc().transpose()});
        }

        for (const auto &[track_id, track] : world.GetTracksForNodes(node_ids))
        {
            update.points.insert_or_assign(track_id, track.pt3d);
        }

        return update;
    }
}
