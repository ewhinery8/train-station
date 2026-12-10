// A prepared trajectory owns its decoded state across the warm boundary.
#pragma once

#include <ATen/ATen.h>

#include <coroutine>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

namespace workload {

class WorkloadTask {
  public:
    struct Completed {
        at::Tensor output;
    };
    struct promise_type;
    using Handle = std::coroutine_handle<promise_type>;

    struct promise_type {
        at::Tensor output;
        std::vector<at::Tensor> parameters;
        std::exception_ptr failure;
        bool capture = false;
        bool completed = false;

        WorkloadTask get_return_object() { return WorkloadTask(Handle::from_promise(*this)); }
        std::suspend_never initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void unhandled_exception() noexcept { failure = std::current_exception(); }
        void return_value(at::Tensor value) noexcept { output = std::move(value); }

        struct Ready {
            promise_type& promise;
            bool await_ready() const noexcept { return false; }
            void await_suspend(Handle) const noexcept {}
            bool await_resume() const noexcept { return promise.capture; }
        };

        std::suspend_always yield_value(Completed value) noexcept {
            output = std::move(value.output);
            completed = true;
            return {};
        }

        Ready yield_value(std::vector<at::Tensor> values) {
            parameters = std::move(values);
            return Ready{*this};
        }
    };

    explicit WorkloadTask(Handle handle) noexcept : handle_(handle) {}
    WorkloadTask(WorkloadTask const&) = delete;
    WorkloadTask& operator=(WorkloadTask const&) = delete;
    WorkloadTask(WorkloadTask&& other) noexcept : handle_(std::exchange(other.handle_, {})) {}
    WorkloadTask& operator=(WorkloadTask&& other) noexcept {
        if (this != &other) {
            if (handle_) {
                handle_.destroy();
            }
            handle_ = std::exchange(other.handle_, {});
        }
        return *this;
    }
    ~WorkloadTask() {
        if (handle_) {
            handle_.destroy();
        }
    }

    void check_prepared() const {
        if (handle_.promise().failure) {
            std::rethrow_exception(handle_.promise().failure);
        }
        if (handle_.done() || handle_.promise().completed) {
            throw std::invalid_argument("prepared workload has already completed");
        }
    }

    void invoke(bool capture) {
        check_prepared();
        handle_.promise().capture = capture;
        handle_.resume();
        if (handle_.promise().failure) {
            std::rethrow_exception(handle_.promise().failure);
        }
    }

    at::Tensor observe() const {
        auto const& output = handle_.promise().output;
        if (!handle_.promise().completed || !output.defined()) {
            throw std::invalid_argument("workload observation requires captured completion");
        }
        return output;
    }

    std::vector<at::Tensor> publications() const { return handle_.promise().parameters; }

  private:
    Handle handle_;
};

} // namespace workload
