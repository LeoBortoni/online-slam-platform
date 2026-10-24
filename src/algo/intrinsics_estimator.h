#pragma once

#include <string>
#include <expected>

#include "core.h"

namespace algo
{
    class IntrinsicsEstimator
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        static std::expected<Intrinsics, Error> FromJsonFile(const std::string &filepath);
    };
}