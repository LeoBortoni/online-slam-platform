#include "visualizer/outlier_filter.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

namespace visualizer
{
    namespace
    {
        float Quantile(std::vector<float> values, double quantile)
        {
            auto position = values.begin() + static_cast<std::ptrdiff_t>(quantile * static_cast<double>(values.size() - 1));
            std::nth_element(values.begin(), position, values.end());
            return *position;
        }

        Eigen::Vector3f MedianPosition(const std::vector<Eigen::Vector3f> &points)
        {
            Eigen::Vector3f median;

            for (Eigen::Index axis = 0; axis < 3; ++axis)
            {
                std::vector<float> coordinates;
                coordinates.reserve(points.size());

                for (const Eigen::Vector3f &point : points)
                {
                    coordinates.push_back(point[axis]);
                }

                median[axis] = Quantile(std::move(coordinates), 0.5);
            }

            return median;
        }
    }

    std::vector<Eigen::Vector3f> WithoutFarOutliers(const std::vector<Eigen::Vector3f> &points)
    {
        if (points.empty())
        {
            return {};
        }

        const Eigen::Vector3f median = MedianPosition(points);

        std::vector<float> distances;
        distances.reserve(points.size());

        for (const Eigen::Vector3f &point : points)
        {
            distances.push_back((point - median).norm());
        }

        constexpr double kTypicalDistanceQuantile = 0.9;
        constexpr float kFarOutlierFactor = 3.0f;
        const float max_distance = kFarOutlierFactor * Quantile(std::move(distances), kTypicalDistanceQuantile);

        std::vector<Eigen::Vector3f> near_points;
        near_points.reserve(points.size());

        std::ranges::copy_if(points, std::back_inserter(near_points), [&](const Eigen::Vector3f &point)
                             { return (point - median).norm() <= max_distance; });

        return near_points;
    }
}
