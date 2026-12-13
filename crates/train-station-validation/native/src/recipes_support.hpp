// Helpers shared by the recipe translation units (`recipes.cpp`, `recipes_select.cpp`,
// `recipes_int.cpp`, `recipes_{view,conv,training,optimizer,graph,reduce}.cpp`,
// `recipes_{elementwise,reduction,view_index}.cpp` and the fragments `recipes.cpp` includes).
// Internal: not part of the C ABI.
#pragma once

#include "recipes.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

/// Records `kind` for the ABI error buffer, then throws a `c10::Error` with `message`.
[[noreturn]] inline void reject_kind(uint32_t kind, char const *message) {
  note_kind(kind);
  TORCH_CHECK(false, message);
}

/// Throws `std::invalid_argument` unless exactly `count` inputs arrived.
inline void require_inputs(std::vector<at::Tensor> const &inputs, size_t count,
                           char const *name) {
  if (inputs.size() != count) {
    throw std::invalid_argument(std::string(name) + " input count");
  }
}

/// Rejects with the Shape kind when the two shapes do not broadcast.
inline void require_broadcast(at::Tensor const &left, at::Tensor const &right) {
  int64_t const rank = std::max(left.dim(), right.dim());
  for (int64_t axis = 0; axis < rank; ++axis) {
    int64_t const left_extent = axis < rank - left.dim() ? 1 : left.size(axis - (rank - left.dim()));
    int64_t const right_extent = axis < rank - right.dim() ? 1 : right.size(axis - (rank - right.dim()));
    if (left_extent != right_extent && left_extent != 1 && right_extent != 1) {
      reject_kind(REFERENCE_KIND_SHAPE, "shapes are not broadcastable");
    }
  }
}

/// Returns the only input after checking that exactly `count` inputs arrived.
inline at::Tensor require_n(std::vector<at::Tensor> const &inputs, size_t count,
                            char const *name) {
  if (inputs.size() != count) {
    throw std::invalid_argument(std::string(name) + " input count");
  }
  return inputs.front();
}

/// Reads the little-endian word at `index` of a probe attribute blob.
inline uint32_t read_u32(std::vector<uint8_t> const &attributes, size_t index) {
  size_t offset = index * 4;
  if (attributes.size() < offset + 4) {
    throw std::invalid_argument("view probe attributes are truncated");
  }
  uint32_t word = 0;
  std::memcpy(&word, attributes.data() + offset, 4);
  return word;
}

/// Elementwise, comparison, logical, activation, cast and `where` recipes: 1..4, 8..21, 23..35,
/// 37..57, 59, 78..83, 98, 99, 120, 121, 133 and 134. Any other id is an unknown recipe.
at::Tensor run_elementwise_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                                  std::vector<uint8_t> const &attributes);

/// Reduction, normalisation, scan and contraction recipes: 5, 6, 58, 60, 61 and 62..77. Any other
/// id is an unknown recipe.
at::Tensor run_reduction_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                                std::vector<uint8_t> const &attributes);

/// Copy, view, join and basic-index recipes: 7, 22 and 84..90. Any other id is an unknown recipe.
at::Tensor run_view_index_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                                 std::vector<uint8_t> const &attributes);

/// Recipes defined outside `recipes.cpp`; `recipes.cpp` dispatches to them.
namespace recipes {

/// Recipe 21: expand, slice or slice-transpose view of the only input.
at::Tensor view_probe(at::Tensor input, std::vector<uint8_t> const &attributes);

/// The one F32 scalar of a fill, pow-scalar or leaky-relu attribute blob.
float fill_scalar(std::vector<uint8_t> const &attributes);

/// Recipes 114 and 115: 1-D (`two_dimensional == false`) or 2-D convolution.
at::Tensor convolution(std::vector<at::Tensor> const &inputs,
                       std::vector<uint8_t> const &attributes, bool two_dimensional);

/// Recipes 116..119: layer norm, RMS norm, cross entropy and scaled dot-product attention.
at::Tensor training_primitive(RecipeId recipe, std::vector<at::Tensor> const &inputs,
                              std::vector<uint8_t> const &attributes);

/// Graph probe opcode 7: 32 momentum or Adam parameter updates packed into one tensor.
at::Tensor optimizer_probe(std::vector<at::Tensor> const &inputs,
                           std::vector<uint8_t> const &attributes);

/// Graph probe opcode 26: heterogeneous four-update AdamW with complete state observations.
at::Tensor frozen_adamw_probe(std::vector<at::Tensor> const& inputs,
                              std::vector<uint8_t> const& attributes);

/// Attributes of a reduction recipe: the keepdim flag, the reduced axes and an optional dtype.
struct ReduceAttr {
  bool keepdim = false;
  std::vector<int64_t> dims;
  std::optional<at::ScalarType> dtype;
};

/// One axis and the optional computation dtype of a scan or softmax attribute blob.
struct AxisAttr {
  int64_t dim = 0;
  std::optional<at::ScalarType> dtype;
};

/// Decodes the keepdim byte, the u32 axis count and the i64 axes of a reduction attribute blob.
ReduceAttr read_reduce(std::vector<uint8_t> const &attributes);

/// Rejects an axis outside the rank (Index kind) or a repeated axis (Shape kind).
void check_axes(at::Tensor const &input, std::vector<int64_t> const &dims);

/// Rejects (Execution kind, `name`) a min, max, arg or norm reduction over an empty extent.
void reject_empty_extreme(at::Tensor const &input, ReduceAttr const &attr, char const *name);

/// Recipes `argmin` and `argmax` (`minimum` selects `argmin`) over one axis, or every axis when
/// the reduced axes are empty.
at::Tensor arg_reduce(at::Tensor const &input, ReduceAttr const &attr, bool minimum);

/// Recipes `min_dim` and `max_dim` (`minimum` selects `min`): `at::min(dim, keepdim)` values then
/// first-winner I64 indices over exactly one axis. Not `amin`/`amax`.
std::vector<at::Tensor> extreme_pair(at::Tensor const &input, ReduceAttr const &attr, bool minimum);

/// Recipes `min_all` and `max_all`: the full `at::min()` / `at::max()` overload, whose gradient
/// shares the cotangent over ties instead of following `amin`/`amax`.
at::Tensor extreme_all(at::Tensor const &input, bool minimum);

/// Recipes `all` (`every`) and `any` over one axis or every axis.
at::Tensor mask_reduce(at::Tensor const &input, ReduceAttr const &attr, bool every);

/// Recipe `prod` over any set of axes; absent dtype keeps half output.
at::Tensor prod_reduce(at::Tensor const &input, ReduceAttr const &attr);

/// Recipe `sum` over any set of axes; absent dtype keeps half output.
at::Tensor sum_reduce(at::Tensor const &input, ReduceAttr const &attr);

/// Recipe `mean` over any set of axes; absent dtype keeps half output.
at::Tensor mean_reduce(at::Tensor const &input, ReduceAttr const &attr);

/// The little-endian i64 axis of an axis attribute blob.
int64_t read_dim(std::vector<uint8_t> const &attributes);

/// The axis word plus the optional dtype suffix. Eight bytes keep the legacy axis ABI.
AxisAttr read_axis(std::vector<uint8_t> const &attributes);

/// Recipe `vector_norm`: an F32 order followed by a reduction attribute blob.
at::Tensor vector_norm(at::Tensor const &input, std::vector<uint8_t> const &attributes);

/// Recipes `var` and `std` (`deviation`): a u64 correction followed by a reduction blob.
at::Tensor moment_reduce(at::Tensor const &input, std::vector<uint8_t> const &attributes,
                         bool deviation);

/// Recipe `bmm`: two rank-3 operands with equal batch and contraction extents.
at::Tensor bmm_recipe(std::vector<at::Tensor> const &inputs);

/// Recipe `linear`: input, weight and an optional scalar or per-feature bias.
at::Tensor linear_recipe(std::vector<at::Tensor> const &inputs);

/// Rejects (Shape kind) operands `matmul` would refuse: rank zero, mismatched contraction or
/// batch dimensions that do not broadcast.
void require_matmul(at::Tensor const &left, at::Tensor const &right);

/// Graph probe recipe 36: dispatches on the opcode word at the head of `attributes`.
at::Tensor graph_probe(std::vector<at::Tensor> const &inputs,
                       std::vector<uint8_t> const &attributes);

/// Two inputs that broadcast, combined by `op`; `name` labels an input-count error.
template <typename Op>
at::Tensor binary(std::vector<at::Tensor> const &inputs, char const *name, Op op) {
  if (inputs.size() != 2) {
    throw std::invalid_argument(std::string(name) + " requires two inputs");
  }
  require_broadcast(inputs[0], inputs[1]);
  return op(inputs[0], inputs[1]);
}

/// One input, transformed by `function`; `name` labels an input-count error.
inline at::Tensor unary(std::vector<at::Tensor> const &inputs, char const *name,
                        at::Tensor (*function)(at::Tensor const &)) {
  return function(require_n(inputs, 1, name));
}

}  // namespace recipes
