#include "visualizer/online_slam_visualizer.h"

#include <string>

#include "model/slam_state.h"
#include "model/world_update.h"

namespace visualizer
{
    namespace
    {
        Status ToStatus(model::SlamState state)
        {
            return Status{.name = std::string(model::ToString(state)),
                          .is_warning = state == model::SlamState::kLost || state == model::SlamState::kLostBeyondRepair};
        }

        Camera ToCamera(const model::Pose &pose)
        {
            return Camera{.center = pose.center.cast<float>(), .axes = pose.rotation.cast<float>()};
        }

        Points ToPoints(const model::WorldUpdate &world_update)
        {
            Points points;
            points.reserve(world_update.points.size());

            for (const auto &[track_id, pt3d] : world_update.points)
            {
                points.push_back(pt3d.cast<float>());
            }

            return points;
        }

        void UpdateCameras(Cameras &cameras, const model::WorldUpdate &world_update)
        {
            for (const auto &[node_id, pose] : world_update.poses)
            {
                cameras.insert_or_assign(node_id, ToCamera(pose));
            }
        }
    }

    OnlineSlamVisualizer::OnlineSlamVisualizer(const CameraIntrinsics &intrinsics)
        : renderer_(intrinsics)
    {
    }

    void OnlineSlamVisualizer::Show(const model::SlamSnapshot &snapshot)
    {
        renderer_.SetFrame(snapshot.frame.id);

        if (!snapshot.world_update.poses.empty())
        {
            UpdateCameras(cameras_, snapshot.world_update);
            renderer_.DrawNewestNode(cameras_, ToPoints(snapshot.world_update));
        }

        if (const Status status = ToStatus(snapshot.state); status != shown_status_)
        {
            renderer_.DrawStatus(status, snapshot.frame.id);
            shown_status_ = status;
        }

        renderer_.DrawImage(snapshot.frame.image);
    }
}
