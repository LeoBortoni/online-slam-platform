#pragma once

#include <string>
#include "algo/scene_graph/scene_graph.h"
#include "algo/core.h"
#include "algo/frames_observation.h"

namespace services
{
    void SerializeGraph(const algo::SceneGraph *graph, const std::string &output_filepath);

    void SerializeFramesObservationMatches(const std::vector<algo::FramesObsevationMatches> &fobs, const std::string &filepath);
}