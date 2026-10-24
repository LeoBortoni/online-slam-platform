#pragma once

#include <functional>
#include <utility>
#include <vector>

#include <asio/any_io_executor.hpp>
#include <asio/post.hpp>

namespace core
{
    template <typename T>
    class Observable
    {
    public:
        void Subscribe(asio::any_io_executor executor, std::function<void(T &&)> on_next)
        {
            subscribers_.push_back(Subscriber{.executor = std::move(executor), .on_next = std::move(on_next)});
        }

        void Publish(T &&value)
        {
            for (const Subscriber &subscriber : subscribers_)
            {
                asio::post(subscriber.executor, [on_next = subscriber.on_next, value]() mutable
                           { on_next(std::move(value)); });
            }
        }

    private:
        struct Subscriber
        {
            asio::any_io_executor executor;
            std::function<void(T &&)> on_next;
        };

        std::vector<Subscriber> subscribers_;
    };
}
