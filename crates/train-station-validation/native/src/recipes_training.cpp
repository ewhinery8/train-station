#include "recipe_ids.hpp"
#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace recipes {

namespace {

// Stateless training primitives use the public native operators and their actual AD.
std::array<uint64_t, 3> training_words(std::vector<uint8_t> const &attributes) {
  if (attributes.size() != 24) {
    throw std::invalid_argument("training attributes require three words");
  }
  std::array<uint64_t, 3> words{};
  std::memcpy(words.data(), attributes.data(), 24);
  return words;
}

}  // namespace

at::Tensor training_primitive(RecipeId recipe, std::vector<at::Tensor> const &inputs,
                              std::vector<uint8_t> const &attributes) {
  auto const words = training_words(attributes);
  double scalar = 0;
  std::memcpy(&scalar, &words[2], 8);
  if (recipe == RecipeId::Attention) {
    // Word 0 matches AttentionWords: bits 0..2 are causal, explicit scale and
    // enable_gqa; bits 32..63 are the binary32 dropout probability. Payloads
    // whose first word is 0..=3 stay dropout 0 and grouped-query off.
    uint64_t const flags = words[0] & 0xffffffffULL;
    if ((flags & ~uint64_t{7}) != 0 || words[1] > 2 || inputs.size() != 3 + (words[1] != 0)) {
      throw std::invalid_argument("attention flags or operand count");
    }
    std::optional<at::Tensor> mask = words[1] != 0 ? std::optional(inputs[3]) : std::nullopt;
    std::optional<double> scale = (flags & 2U) != 0 ? std::optional(scalar) : std::nullopt;
    uint32_t const dropout_bits = static_cast<uint32_t>(words[0] >> 32);
    float dropout_p = 0.0f;
    std::memcpy(&dropout_p, &dropout_bits, sizeof(dropout_p));
    bool const enable_gqa = (flags & 4U) != 0;
    return at::scaled_dot_product_attention(
        inputs[0], inputs[1], inputs[2], mask, static_cast<double>(dropout_p), (flags & 1U) != 0,
        scale, enable_gqa);
  }
  if (recipe == RecipeId::CrossEntropy) {
    if (inputs.size() < 2 || inputs.size() > 3) {
      throw std::invalid_argument("cross_entropy operand count");
    }
    if (words[0] > 2) {
      throw std::invalid_argument("unknown cross entropy reduction");
    }
    std::optional<at::Tensor> weight =
        inputs.size() == 3 ? std::optional<at::Tensor>(inputs[2]) : std::nullopt;
    return at::cross_entropy_loss(inputs[0], inputs[1], weight, static_cast<int64_t>(words[0]),
                                  static_cast<int64_t>(words[1]), scalar);
  }
  if (inputs.empty() || words[0] == 0 || words[0] > static_cast<uint64_t>(inputs[0].dim())) {
    reject_kind(REFERENCE_KIND_SHAPE, "normalized rank is outside the input");
  }
  size_t const count = 1 + ((words[1] & 1) != 0) + ((words[1] & 2) != 0);
  if (words[1] > (recipe == RecipeId::LayerNorm ? 3u : 1u) || inputs.size() != count) {
    throw std::invalid_argument("normalization affine arity");
  }
  auto const shape = inputs[0].sizes().slice(inputs[0].sizes().size() - static_cast<size_t>(words[0]));
  std::optional<at::Tensor> weight = words[1] & 1 ? std::optional(inputs[1]) : std::nullopt;
  if (recipe == RecipeId::RmsNorm) {
    return at::rms_norm(inputs[0], shape, weight, scalar);
  }
  std::optional<at::Tensor> bias = words[1] & 2
      ? std::optional(inputs[1 + ((words[1] & 1) != 0)]) : std::nullopt;
  return at::layer_norm(inputs[0], shape, weight, bias, scalar, false);
}

}  // namespace recipes
