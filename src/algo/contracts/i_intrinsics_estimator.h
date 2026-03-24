#pragma once

#include <string>
#include <expected>

#include "core.h"

namespace algo
{
    class IIntrinsicsEstimator
    {
    public:
        virtual ~IIntrinsicsEstimator() = default;

        enum class Error
        {
            kNotOpenFile
        };

        virtual std::expected<Intrinsics, Error> GetIntrinsics() = 0;
    };
}