#pragma once

namespace controller
{
    class IController
    {
    public:
        virtual ~IController() = default;
        virtual bool IsBroken() = 0;
    };
}
