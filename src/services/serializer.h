#pragma once

#include <string>
#include "algo/scene_graph/scene_graph.h"
#include "algo/core.h"

namespace services
{
    void SerializeGraph(const algo::SceneGraph *graph, const std::string &output_filepath);

    void SerializeMatchedFeatures(const std::vector<algo::FrameData> &frame_datas, const std::vector<algo::FrameMatch> &matches, const std::string &output_filepath);

    void SerializeDetectedFeatures(const std::vector<algo::FrameData> &frame_datas, const std::string &output_filepath);
}