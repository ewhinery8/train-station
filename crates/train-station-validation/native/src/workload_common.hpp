// Shared plumbing of the workload recipes (graph probe opcode 19).
//
// Every workload kind is composed in its own translation unit from ATen operations and
// torch::optim; this header holds only the wire reader, the run header and the packing helpers.
#pragma once

#include "recipes.hpp"
#include "workload_task.hpp"

#include <torch/optim.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace workload {

constexpr uint32_t kOpcode = 19;
constexpr uint32_t kAbi = 15;
constexpr uint32_t kKindPing = 0;
constexpr uint32_t kKindMlp = 1;
constexpr uint32_t kKindClassLoss = 2;
constexpr uint32_t kKindCnn = 3;
constexpr uint32_t kKindNorm = 4;
constexpr uint32_t kKindTransformer = 5;
constexpr uint32_t kKindRegression = 6;
constexpr uint32_t kKindBce = 7;
constexpr uint32_t kKindKl = 8;
constexpr uint32_t kKindEmbedding = 9;
constexpr uint32_t kKindGroupNorm = 10;
constexpr uint32_t kKindRnn = 11;
constexpr uint32_t kKindGru = 12;
constexpr uint32_t kKindLstm = 13;
constexpr uint32_t kKindMlpBatchSchedule = 14;
constexpr uint32_t kUnstableBce = 2097152;
constexpr uint32_t kRawZeroBeta = 1048576;
constexpr uint32_t kOptimizerSgd = 0;
constexpr uint32_t kOptimizerAdam = 1;
constexpr uint32_t kOptimizerAdamW = 2;
constexpr uint32_t kOptimizerRmsProp = 3;
constexpr uint32_t kOptimizerAdagrad = 4;
constexpr uint32_t kAmsgrad = 1;
constexpr uint32_t kNesterov = 2;
constexpr uint32_t kSkipZeroGrad = 4;
constexpr uint32_t kUnusedParameter = 8;
constexpr uint32_t kClassWeights = 16;
constexpr uint32_t kIgnoreIndex = 32;
constexpr uint32_t kBiasedVariance = 64;
constexpr uint32_t kEvalBatchStatistics = 128;
constexpr uint32_t kFlipMask = 256;
constexpr uint32_t kZeroGate = 512;
constexpr uint32_t kMaskAfterSoftmax = 1024;
constexpr uint32_t kOmitScale = 2048;
constexpr uint32_t kRmsNorm = 4096;
constexpr uint32_t kResidual = 8192;
constexpr uint32_t kZeroPadMax = 16384;
constexpr uint32_t kDropMaxCeil = 32768;
constexpr uint32_t kDropMaxDilation = 65536;
constexpr uint32_t kDropAvgCeil = 131072;
constexpr uint32_t kDropDivisorOverride = 262144;
constexpr uint32_t kAdagradClockOffset = 524288;
constexpr uint32_t kKnownFlags = 4194303;
// Timing scopes: the run stops after the forward pass or after the backward pass of each update
// and never steps the optimizer. Neither bit set is the complete update.
constexpr uint32_t kScopeForward = 4194304;
constexpr uint32_t kScopeForwardBackward = 8388608;
constexpr uint32_t kScopeFlags = kScopeForward | kScopeForwardBackward;
constexpr double kNormEpsilon = 1e-5;

[[noreturn]] inline void invalid(char const *message) { throw std::invalid_argument(message); }

struct Words {
  std::vector<uint8_t> const &bytes;
  size_t next = 0;

  uint32_t word() {
    size_t const offset = next * 4;
    if (bytes.size() < offset + 4) {
      invalid("workload attributes are truncated");
    }
    uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, 4);
    ++next;
    return value;
  }
  int64_t count() { return static_cast<int64_t>(word()); }
  double real() {
    uint32_t const bits = word();
    float value = 0.0f;
    std::memcpy(&value, &bits, 4);
    return static_cast<double>(value);
  }
  bool exhausted() const { return next * 4 == bytes.size(); }
};

struct Header {
  int64_t steps;
  at::ScalarType dtype;
  uint32_t flags;  // kind flags only; the scope bits are split off into `scope`
  uint32_t scope;  // 0, kScopeForward or kScopeForwardBackward
};

// Collects the values of every update in the order of the layout table.
struct Pack {
  at::ScalarType dtype;
  std::vector<at::Tensor> pieces;
  bool capture = true;

  void put(at::Tensor const &tensor) {
      if (!capture) {
          return;
      }
    pieces.push_back(tensor.detach().clone().reshape({-1}).to(dtype));
  }
  void put_all(std::vector<at::Tensor> const &tensors) {
    for (auto const &tensor : tensors) {
      put(tensor);
    }
  }
  at::Tensor finish() const { return capture ? at::cat(pieces, 0) : at::Tensor{}; }
};

inline at::Tensor leaf(at::Tensor const &value, at::ScalarType dtype) {
  auto copy = value.to(dtype).detach().clone();
  copy.set_requires_grad(true);
  return copy;
}

inline at::Tensor grad_or_zeros(at::Tensor const &parameter) {
  auto const &gradient = parameter.grad();
  return gradient.defined() ? gradient : at::zeros_like(parameter);
}

inline at::Tensor flag(bool value, at::ScalarType dtype) {
  return at::full({1}, value ? 1.0 : 0.0, at::TensorOptions().dtype(dtype));
}

template <typename Optimizer>
auto *state_of(Optimizer &optimizer, at::Tensor const &parameter) {
  auto found = optimizer.state().find(parameter.unsafeGetTensorImpl());
  return found == optimizer.state().end() ? nullptr : found->second.get();
}

// The flags of each segment group: 1 where the parameter had a gradient.
inline void put_flags(Pack &pack, std::vector<at::Tensor> const &parameters) {
  for (auto const &parameter : parameters) {
    pack.put(flag(parameter.grad().defined(), pack.dtype));
  }
}

// One kind per translation unit; each reads its own words after the common header.
WorkloadTask prepare_embedding(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_group_norm(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_lstm(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_gru(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_rnn(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_kl(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_bce(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_regression(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_cnn(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_norm(std::vector<at::Tensor> const& inputs, Words words, Header header);
WorkloadTask prepare_transformer(std::vector<at::Tensor> const& inputs, Words words, Header header,
                                 uint32_t optimizer);

}  // namespace workload
