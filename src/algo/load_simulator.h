#include <fstream>
#include <vector>
#include <map>
#include <utility>
#include <string>
#include <nlohmann/json.hpp>

#include "algo/core.h"

namespace algo
{
    std::pair<std::vector<FrameData>, std::vector<FrameMatch>> LoadSimulatorData(const std::string &json_path, int skip_frames)
    {
        auto f = std::ifstream(json_path);
        auto j = nlohmann::json::parse(f);

        auto frames_data = std::vector<FrameData>();
        auto frames_match = std::vector<FrameMatch>();
        auto frame_track_maps = std::vector<std::map<int, size_t>>();

        auto i = 0;
        for (const auto &frame_json : j)
        {
            if ((i % skip_frames) != 0)
            {
                i++;
                continue;
            }
            i++;

            auto fd = FrameData();
            fd.id = frame_json["frame_id"].get<size_t>();
            fd.frame = cv::Mat::zeros(480, 640, CV_8UC3);

            auto current_track_map = std::map<int, size_t>();
            const auto &obs_json = frame_json["observations"];

            auto num_features = obs_json.size();
            fd.frame_features.descriptors = Descriptors::Zero(32, num_features);
            fd.frame_features.feature_pts.reserve(num_features);

            auto idx = size_t{0};
            for (const auto &obs : obs_json)
            {
                auto track_id = obs["id"].get<int>();

                auto pt = FeaturePoint();
                pt.x = obs["u"].get<double>();
                pt.y = obs["v"].get<double>();
                pt.size = 1.0;
                pt.angle = 0.0;
                pt.response = 1.0;
                pt.octave = 0;
                pt.class_id = -1;

                fd.frame_features.feature_pts.push_back(pt);
                current_track_map[track_id] = idx;
                idx++;
            }

            frames_data.push_back(std::move(fd));
            frame_track_maps.push_back(std::move(current_track_map));
        }

        for (auto k = size_t{0}; k + 1 < frames_data.size(); ++k)
        {
            auto fm = FrameMatch();
            fm.query_frame = frames_data[k].id;
            fm.train_frame = frames_data[k + 1].id;

            const auto &map_query = frame_track_maps[k];
            const auto &map_train = frame_track_maps[k + 1];

            for (const auto &pair : map_query)
            {
                auto track_id = pair.first;
                auto query_idx = pair.second;

                auto it = map_train.find(track_id);
                if (it != map_train.end())
                {
                    auto m = FeatureMatch();
                    m.feature_query_idx = static_cast<int>(query_idx);
                    m.feature_train_idx = static_cast<int>(it->second);
                    m.distance = 0.0f;
                    fm.features_match.push_back(m);
                }
            }
            frames_match.push_back(std::move(fm));
        }

        return std::make_pair(std::move(frames_data), std::move(frames_match));
    }
}