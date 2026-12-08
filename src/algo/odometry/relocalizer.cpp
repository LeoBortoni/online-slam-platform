#include "algo/odometry/relocalizer.h"

namespace algo
{
    Relocalizer::Relocalizer(const Intrinsics &intrinsics, IFeaturesMatcher &matcher)
        : intrinsics_(intrinsics), matcher_(matcher)
    {
    }
}
