#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <vector>

/// Mutable invocation state. A fresh owner is reset before the warm compute boundary.
class StatefulRecipe {
  public:
    virtual ~StatefulRecipe() = default;
    virtual void reset() {}
    virtual void invoke(bool capture) = 0;
    virtual at::Tensor observe() const = 0;
    virtual std::vector<at::Tensor> publications() const = 0;
};

namespace recipes {
std::unique_ptr<StatefulRecipe> prepare_functional(std::vector<at::Tensor> const& inputs,
                                                   std::vector<uint8_t> const& attributes);
std::unique_ptr<StatefulRecipe> prepare_practical(std::vector<at::Tensor> const& inputs,
                                                  std::vector<uint8_t> const& attributes);
std::unique_ptr<StatefulRecipe> prepare_adamw(std::vector<at::Tensor> const& inputs,
                                              std::vector<uint8_t> const& attributes);
} // namespace recipes

std::unique_ptr<StatefulRecipe> prepare_mlp(std::vector<at::Tensor> const& inputs,
                                            std::vector<uint8_t> const& attributes);

std::unique_ptr<StatefulRecipe> prepare_workload(std::vector<at::Tensor> const& inputs,
                                                 std::vector<uint8_t> const& attributes);
