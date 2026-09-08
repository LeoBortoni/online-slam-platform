#include "algo/scene_graph/graph_descriptor_updater.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>
#include <optional>

#include <fmt/format.h>
#include <glog/logging.h>

namespace algo
{
    namespace
    {
        size_t HammingDistance(const Descriptor &a, const Descriptor &b)
        {
            size_t distance = 0;
            for (int i = 0; i < a.description.cols(); ++i)
            {
                distance += static_cast<size_t>(std::popcount(static_cast<uint8_t>(a.description(i) ^ b.description(i))));
            }
            return distance;
        }

        size_t Median(std::vector<size_t> &values)
        {
            assert(!values.empty());

            size_t middle = values.size() / 2;
            std::nth_element(values.begin(), values.begin() + middle, values.end());

            return values[middle];
        }
    }

    Descriptor HammingDescriptorComputer::ComputeRepresentative(const std::vector<Descriptor> &descriptors) const
    {
        if (descriptors.empty())
        {
            return Descriptor();
        }

        if (descriptors.size() == 1)
        {
            return descriptors.front();
        }

        size_t best_idx = 0;
        size_t best_median = std::numeric_limits<size_t>::max();

        for (size_t i = 0; i < descriptors.size(); ++i)
        {
            std::vector<size_t> distances;
            distances.reserve(descriptors.size() - 1);

            for (size_t j = 0; j < descriptors.size(); ++j)
            {
                if (i != j)
                {
                    distances.push_back(HammingDistance(descriptors[i], descriptors[j]));
                }
            }

            size_t median = Median(distances);

            if (median < best_median)
            {
                best_median = median;
                best_idx = i;
            }
        }

        return descriptors[best_idx];
    }

    GraphDescriptorUpdater::GraphDescriptorUpdater(const FeatureServices &feature_services,
                                                   const IDescriptorComputerStrategy &descriptor_computer,
                                                   TrackServices &track_services)
        : feature_services_(feature_services), descriptor_computer_(descriptor_computer), track_services_(track_services)
    {
    }

    void GraphDescriptorUpdater::UpdateNodeDescriptor(SceneGraph *graph, const SceneNode &node)
    {
        for (const FeatureObservation &obs : node.GetObservations())
        {
            Track track = track_services_.GetTrack(obs.track_id);
            track.representative_descriptor = descriptor_computer_.ComputeRepresentative(GatherDescriptors(*graph, track));
            track_services_.Update(track);
        }
    }

    std::vector<Descriptor> GraphDescriptorUpdater::GatherDescriptors(const SceneGraph &graph, const Track &track) const
    {
        if (!feature_services_.HasFeatures())
        {
            return {};
        }

        std::span<const FrameID> frames = graph.GetObservingFrames(track.id);

        std::vector<Descriptor> descriptors;
        descriptors.reserve(frames.size());

        for (FrameID frame_id : frames)
        {
            const std::vector<FeatureObservation> &observations = graph.GetNode(frame_id).GetObservations();
            auto observation = std::ranges::find(observations, track.id, &FeatureObservation::track_id);

            if (observation == observations.end())
            {
                LOG(WARNING) << fmt::format("Track {} is indexed as observed by frame {}, but the frame has no observation of it", track.id, frame_id);
                continue;
            }

            std::optional<ImageFeatures> features = feature_services_.GetImageFeatures(frame_id);

            if (!features.has_value())
            {
                LOG(WARNING) << fmt::format("Frame {} has no registered features, but observed track {} at feature index {}", frame_id, track.id, observation->feature_idx);
                continue;
            }

            if (observation->feature_idx >= features->descriptors.size())
            {
                LOG(WARNING) << fmt::format("Track {} observation at frame {} has feature_idx {}, but frame only has {} features", track.id, frame_id, observation->feature_idx, features->descriptors.size());
                continue;
            }

            descriptors.push_back(features->DescriptorAt(observation->feature_idx));
        }

        return descriptors;
    }
}
