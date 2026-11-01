#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "algo/scene_graph/world.h"

namespace
{
    algo::Descriptor DescriptorOf(uint8_t value)
    {
        constexpr int kOrbDescriptorBytes = 32;
        return algo::Descriptor{.description = algo::Descriptor::Description::Constant(kOrbDescriptorBytes, value)};
    }

    algo::Observation AnyObservationBy(algo::FrameID id)
    {
        const Eigen::Vector2d any_pt2d(123.5, 456.5);
        constexpr uint8_t kAnyDescriptorValue = 77;
        return algo::Observation{.id = id, .pt2d = any_pt2d, .descriptor = DescriptorOf(kAnyDescriptorValue)};
    }

    algo::CameraPose PoseAt(const Eigen::Vector3d &twc)
    {
        constexpr double kAngleRad = 0.3;
        const Eigen::Vector3d axis = Eigen::Vector3d(1.0, 2.0, 3.0).normalized();
        const Eigen::Matrix3d rwc = Eigen::AngleAxisd(kAngleRad, axis).toRotationMatrix();
        return algo::CameraPose(twc, rwc);
    }

    algo::Node NodeAt(algo::FrameID id, const Eigen::Vector3d &twc)
    {
        return algo::Node{.id = id, .pose = PoseAt(twc), .observations = {}};
    }

    class WorldTest : public testing::Test
    {
    protected:
        void SetUp() override
        {
            world.AddNode(node1);
            world.AddNode(node2);
            world.AddNode(node3);
        }

        const algo::FrameID node_id1 = 1;
        const algo::FrameID node_id2 = 2;
        const algo::FrameID node_id3 = 3;
        const algo::Node node1 = NodeAt(node_id1, Eigen::Vector3d(1.0, 2.0, 3.0));
        const algo::Node node2 = NodeAt(node_id2, Eigen::Vector3d(4.0, 5.0, 6.0));
        const algo::Node node3 = NodeAt(node_id3, Eigen::Vector3d(7.0, 8.0, 9.0));
        algo::World world;
    };
}

TEST(World, StartsEmptyAndStoresAddedNode)
{
    const algo::FrameID node_id = 7;
    const algo::Node node = NodeAt(node_id, Eigen::Vector3d(1.5, 2.5, 3.5));
    algo::World world;
    EXPECT_TRUE(world.Empty());

    world.AddNode(node);

    EXPECT_FALSE(world.Empty());
    EXPECT_EQ(world.GetNode(node_id), node);
}

TEST_F(WorldTest, RegisterTracks_NodesAreUpdated)
{
    const Eigen::Vector3d pt3d(1.0, 2.0, 10.0);
    const algo::Observation observation1{.id = node_id1, .pt2d = Eigen::Vector2d(100.0, 200.0), .descriptor = DescriptorOf(11)};
    const algo::Observation observation2{.id = node_id2, .pt2d = Eigen::Vector2d(110.0, 220.0), .descriptor = DescriptorOf(22)};

    const algo::TrackID track_id = world.RegisterTrack(pt3d, {observation1, observation2});

    const algo::Track track{.id = track_id, .pt3d = pt3d, .observers = {node_id1, node_id2}};
    EXPECT_EQ(world.GetTrack(track_id), track);
    EXPECT_EQ(world.GetNode(node_id1).observations.at(track_id), observation1);
    EXPECT_EQ(world.GetNode(node_id2).observations.at(track_id), observation2);
    EXPECT_EQ(world.GetNode(node_id3), node3);
}

TEST_F(WorldTest, TracksHaveUniqueId)
{
    const algo::TrackID first_track_id = world.RegisterTrack(Eigen::Vector3d::Random(),
                                                             {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});
    const algo::TrackID second_track_id = world.RegisterTrack(Eigen::Vector3d::Random(),
                                                              {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});
    EXPECT_NE(first_track_id, second_track_id);
}

TEST_F(WorldTest, AddNode_UpdatesTrackObservers)
{
    const Eigen::Vector3d pt3d(1.0, 2.0, 10.0);
    const algo::TrackID track_id = world.RegisterTrack(pt3d, {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});

    const algo::FrameID node_id4 = 4;
    const algo::Node node4{.id = node_id4,
                           .pose = PoseAt(Eigen::Vector3d::Random()),
                           .observations = {{track_id, AnyObservationBy(node_id4)}}};
    world.AddNode(node4);

    const algo::Track track{.id = track_id, .pt3d = pt3d, .observers = {node_id1, node_id2, node_id4}};
    EXPECT_EQ(world.GetTrack(track_id), track);
}

TEST_F(WorldTest, UpdateNode_TracksAreUpdated)
{
    const Eigen::Vector3d kept_pt3d(1.0, 2.0, 10.0);
    const Eigen::Vector3d dropped_pt3d(3.0, 4.0, 12.0);
    const algo::TrackID kept_track_id = world.RegisterTrack(kept_pt3d, {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});
    const algo::TrackID dropped_track_id = world.RegisterTrack(dropped_pt3d, {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});

    algo::Node node = world.GetNode(node_id2);
    EXPECT_TRUE(node.observations.contains(kept_track_id));
    EXPECT_TRUE(node.observations.contains(dropped_track_id));
    EXPECT_EQ(world.GetTrack(kept_track_id).observers, (std::vector<algo::FrameID>{node_id1, node_id2}));
    EXPECT_EQ(world.GetTrack(dropped_track_id).observers, (std::vector<algo::FrameID>{node_id1, node_id2}));

    node.observations.erase(dropped_track_id);
    world.UpdateNode(node);

    node = world.GetNode(node_id2);
    EXPECT_TRUE(node.observations.contains(kept_track_id));
    EXPECT_FALSE(node.observations.contains(dropped_track_id));
    EXPECT_EQ(world.GetTrack(kept_track_id).observers, (std::vector<algo::FrameID>{node_id1, node_id2}));
    EXPECT_EQ(world.GetTrack(dropped_track_id).observers, (std::vector<algo::FrameID>{node_id1}));
}

TEST_F(WorldTest, UpdateTrack_UpdateConsistentNodes)
{
    const algo::TrackID track_id = world.RegisterTrack(Eigen::Vector3d::Random(), {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});

    algo::Track track = world.GetTrack(track_id);
    EXPECT_EQ(track.observers, (std::vector<algo::FrameID>{node_id1, node_id2}));

    std::erase(track.observers, node_id2);
    world.UpdateTrack(track);

    track = world.GetTrack(track_id);
    EXPECT_EQ(track.observers, (std::vector<algo::FrameID>{node_id1}));
    EXPECT_TRUE(world.GetNode(node_id1).observations.contains(track_id));
    EXPECT_FALSE(world.GetNode(node_id2).observations.contains(track_id));
}

TEST_F(WorldTest, NodeQueriesCorrect)
{
    EXPECT_EQ(world.GetNodes({node_id1, node_id3}), (algo::Nodes{{node_id1, node1}, {node_id3, node3}}));
    EXPECT_EQ(world.AllNodes(), (algo::Nodes{{node_id1, node1}, {node_id2, node2}, {node_id3, node3}}));
}

TEST_F(WorldTest, TrackQueriesCorrect)
{
    const Eigen::Vector3d pt3d_12(1.0, 2.0, 10.0);
    const Eigen::Vector3d pt3d_23(3.0, 4.0, 12.0);
    const algo::TrackID track_id_12 = world.RegisterTrack(pt3d_12, {AnyObservationBy(node_id1), AnyObservationBy(node_id2)});
    const algo::TrackID track_id_23 = world.RegisterTrack(pt3d_23, {AnyObservationBy(node_id2), AnyObservationBy(node_id3)});

    const algo::Track track_12{.id = track_id_12, .pt3d = pt3d_12, .observers = {node_id1, node_id2}};
    const algo::Track track_23{.id = track_id_23, .pt3d = pt3d_23, .observers = {node_id2, node_id3}};
    const algo::Tracks all_tracks{{track_id_12, track_12}, {track_id_23, track_23}};

    EXPECT_EQ(world.GetTracks({track_id_23}), (algo::Tracks{{track_id_23, track_23}}));
    EXPECT_EQ(world.GetTracksForNodes({node_id1}), (algo::Tracks{{track_id_12, track_12}}));
    EXPECT_EQ(world.GetTracksForNodes({node_id2}), all_tracks);
    EXPECT_EQ(world.GetTracksForNodes({node_id1, node_id3}), all_tracks);
    EXPECT_EQ(world.AllTracks(), all_tracks);
}
