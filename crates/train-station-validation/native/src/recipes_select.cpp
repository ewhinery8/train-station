// Gather, index_select, masked_select, clone().masked_fill_, scatter, scatter_add and
// clone().masked_scatter_ against ATen.
//
// ATen raises most of these failures as plain c10::Error with no kind. The
// harness compares typed kinds, so each recipe states the kind of the contract
// it checks before ATen runs and classifies ATen's own out-of-range failure by
// its message. The checks restate ATen 2.14 (ScatterGatherChecks.h and
// TensorAdvancedIndexing.cpp), including its skips for an index without
// elements; nothing here is stricter or looser than ATen.
#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

int64_t read_dim(std::vector<uint8_t> const &attributes, char const *name) {
  if (attributes.size() != 8) {
    throw std::invalid_argument(std::string(name) + " dim must be 8 bytes");
  }
  int64_t dim = 0;
  std::memcpy(&dim, attributes.data(), 8);
  return dim;
}

// maybe_wrap_dim with a scalar counted as one axis, as ATen does.
int64_t wrap_axis(int64_t dim, int64_t rank) {
  int64_t const extent = std::max<int64_t>(rank, 1);
  if (dim < -extent || dim >= extent) {
    reject_kind(REFERENCE_KIND_INDEX, "Dimension out of range");
  }
  return dim < 0 ? dim + extent : dim;
}

int64_t size_or_one(at::Tensor const &tensor, int64_t axis) {
  return tensor.dim() == 0 ? 1 : tensor.size(axis);
}

bool long_or_int(at::Tensor const &index) {
  return index.scalar_type() == at::kLong || index.scalar_type() == at::kInt;
}

// ATen reports an index outside the axis as a plain error whose text contains
// "is out of bounds" (gather), "is out of DATA bounds" (index_select of an empty
// source) or "out of range" (index_select).
template <typename Body>
at::Tensor classify_range(Body body) {
  try {
    return body();
  } catch (c10::Error const &error) {
    std::string const text = error.msg();
    if (text.find("is out of ") != std::string::npos ||
        text.find("out of range") != std::string::npos) {
      note_kind(REFERENCE_KIND_INDEX);
    }
    throw;
  }
}

at::Tensor gather_recipe(std::vector<at::Tensor> const &inputs,
                         std::vector<uint8_t> const &attributes) {
  require_inputs(inputs, 2, "gather");
  at::Tensor const &self = inputs[0];
  at::Tensor const &index = inputs[1];
  int64_t const dim = wrap_axis(read_dim(attributes, "gather"), self.dim());
  if (index.numel() != 0) {
    if (!long_or_int(index)) {
      reject_kind(REFERENCE_KIND_DTYPE, "gather(): Expected dtype int32/int64 for index");
    }
    int64_t const axes = std::max<int64_t>(self.dim(), 1);
    if (axes != std::max<int64_t>(index.dim(), 1)) {
      reject_kind(REFERENCE_KIND_SHAPE,
             "Index tensor must have the same number of dimensions as input tensor");
    }
    for (int64_t axis = 0; axis < axes; ++axis) {
      if (axis != dim && size_or_one(index, axis) > size_or_one(self, axis)) {
        reject_kind(REFERENCE_KIND_SHAPE, "Size does not match at dimension");
      }
    }
  }
  return classify_range([&] { return at::gather(self, dim, index); });
}

at::Tensor index_select_recipe(std::vector<at::Tensor> const &inputs,
                               std::vector<uint8_t> const &attributes) {
  require_inputs(inputs, 2, "index_select");
  at::Tensor const &self = inputs[0];
  at::Tensor const &index = inputs[1];
  int64_t const dim = wrap_axis(read_dim(attributes, "index_select"), self.dim());
  if (index.dim() > 1) {
    reject_kind(REFERENCE_KIND_INDEX, "index_select(): Index is supposed to be a vector");
  }
  if (self.dim() == 0 && index.numel() != 1) {
    reject_kind(REFERENCE_KIND_SHAPE, "index_select(): Index to scalar can have only 1 value");
  }
  if (!long_or_int(index)) {
    reject_kind(REFERENCE_KIND_DTYPE, "index_select(): Expected dtype int32 or int64 for index");
  }
  return classify_range([&] { return at::index_select(self, dim, index); });
}

// Both shapes broadcast against each other (right-aligned, sizes equal or one).
bool broadcastable(at::Tensor const &left, at::Tensor const &right) {
  int64_t const rank = std::max(left.dim(), right.dim());
  for (int64_t back = 1; back <= rank; ++back) {
    int64_t const left_extent = back <= left.dim() ? left.size(left.dim() - back) : 1;
    int64_t const right_extent = back <= right.dim() ? right.size(right.dim() - back) : 1;
    if (left_extent != right_extent && left_extent != 1 && right_extent != 1) {
      return false;
    }
  }
  return true;
}

at::Tensor masked_select_recipe(std::vector<at::Tensor> const &inputs) {
  require_inputs(inputs, 2, "masked_select");
  at::Tensor const &self = inputs[0];
  at::Tensor const &mask = inputs[1];
  if (mask.scalar_type() != at::kBool) {
    reject_kind(REFERENCE_KIND_DTYPE, "masked_select: expected BoolTensor for mask");
  }
  if (!broadcastable(self, mask)) {
    reject_kind(REFERENCE_KIND_SHAPE, "masked_select: shapes do not broadcast");
  }
  return at::masked_select(self, mask);
}

// The mask must expand to self; self never expands (`expand_inplace`).
bool expands_to(at::Tensor const &mask, at::Tensor const &self) {
  if (mask.dim() > self.dim()) {
    return false;
  }
  for (int64_t back = 1; back <= mask.dim(); ++back) {
    int64_t const wanted = mask.size(mask.dim() - back);
    if (wanted != 1 && wanted != self.size(self.dim() - back)) {
      return false;
    }
  }
  return true;
}

at::Tensor masked_fill_recipe(std::vector<at::Tensor> const &inputs,
                              std::vector<uint8_t> const &attributes) {
  require_inputs(inputs, 2, "masked_fill");
  if (attributes.size() != 4) {
    throw std::invalid_argument("masked_fill value must be 4 bytes");
  }
  float value = 0.0f;
  std::memcpy(&value, attributes.data(), 4);
  at::Tensor const &mask = inputs[1];
  if (mask.scalar_type() != at::kBool) {
    reject_kind(REFERENCE_KIND_DTYPE, "masked_fill_ only supports boolean masks");
  }
  if (!expands_to(mask, inputs[0])) {
    reject_kind(REFERENCE_KIND_SHAPE, "masked_fill_: mask does not expand to the tensor");
  }
  auto result = inputs[0].clone();
  result.masked_fill_(mask, at::Scalar(static_cast<double>(value)));
  return result;
}

// ATen's scatter_shape_check: the ranks agree (a scalar is one axis), the index is no
// larger than self off the axis and no larger than src on every axis. An index
// without elements skips every shape check, as in ATen.
void scatter_shape_checks(at::Tensor const &self, int64_t dim, at::Tensor const &index,
                          at::Tensor const &src) {
  if (index.numel() == 0) {
    return;
  }
  int64_t const axes = std::max<int64_t>(self.dim(), 1);
  if (axes != std::max<int64_t>(index.dim(), 1)) {
    reject_kind(REFERENCE_KIND_SHAPE, "Index tensor must have the same number of dimensions as self tensor");
  }
  for (int64_t axis = 0; axis < axes; ++axis) {
    if (axis != dim && size_or_one(index, axis) > size_or_one(self, axis)) {
      reject_kind(REFERENCE_KIND_SHAPE, "Expected index to be no larger than self apart from dimension");
    }
  }
  if (axes != std::max<int64_t>(src.dim(), 1)) {
    reject_kind(REFERENCE_KIND_SHAPE, "Index tensor must have the same number of dimensions as src tensor");
  }
  for (int64_t axis = 0; axis < axes; ++axis) {
    if (size_or_one(index, axis) > size_or_one(src, axis)) {
      reject_kind(REFERENCE_KIND_SHAPE, "Expected index to be no larger size than src");
    }
  }
}

// scatter and scatter_add share their checks; `add` picks the ATen entry point.
at::Tensor scatter_recipe(std::vector<at::Tensor> const &inputs,
                          std::vector<uint8_t> const &attributes, bool add) {
  char const *const name = add ? "scatter_add" : "scatter";
  require_inputs(inputs, 3, name);
  at::Tensor const &self = inputs[0];
  at::Tensor const &index = inputs[1];
  at::Tensor const &src = inputs[2];
  int64_t const dim = wrap_axis(read_dim(attributes, name), self.dim());
  if (index.numel() != 0 && !long_or_int(index)) {
    reject_kind(REFERENCE_KIND_DTYPE, "scatter(): Expected dtype int32/int64 for index");
  }
  if (self.scalar_type() != src.scalar_type()) {
    reject_kind(REFERENCE_KIND_DTYPE, "scatter(): Expected self.dtype to be equal to src.dtype");
  }
  scatter_shape_checks(self, dim, index, src);
  return classify_range([&] {
    return add ? at::scatter_add(self, dim, index, src) : at::scatter(self, dim, index, src);
  });
}

// `clone().masked_scatter_`: the mask must expand to self (self never expands), the
// source must hold at least as many elements as the mask selects.
at::Tensor masked_scatter_recipe(std::vector<at::Tensor> const &inputs) {
  require_inputs(inputs, 3, "masked_scatter");
  at::Tensor const &mask = inputs[1];
  at::Tensor const &source = inputs[2];
  if (inputs[0].scalar_type() != source.scalar_type()) {
    reject_kind(REFERENCE_KIND_DTYPE, "masked_scatter: expected self and source to have same dtypes");
  }
  if (!expands_to(mask, inputs[0])) {
    reject_kind(REFERENCE_KIND_SHAPE, "masked_scatter_: mask does not expand to the tensor");
  }
  if (mask.scalar_type() != at::kBool) {
    reject_kind(REFERENCE_KIND_DTYPE, "masked_scatter_ only supports boolean masks");
  }
  auto result = inputs[0].clone();
  try {
    result.masked_scatter_(mask, source);
  } catch (c10::Error const &error) {
    if (std::string(error.msg()).find("Number of elements of source") != std::string::npos) {
      note_kind(REFERENCE_KIND_SHAPE);
    }
    throw;
  }
  return result;
}

}  // namespace

at::Tensor run_select_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                             std::vector<uint8_t> const &attributes) {
  switch (recipe_id) {
    case RecipeId::Gather:
      return gather_recipe(inputs, attributes);
    case RecipeId::IndexSelect:
      return index_select_recipe(inputs, attributes);
    case RecipeId::MaskedSelect:
      return masked_select_recipe(inputs);
    case RecipeId::MaskedFill:
      return masked_fill_recipe(inputs, attributes);
    case RecipeId::Scatter:
      return scatter_recipe(inputs, attributes, false);
    case RecipeId::ScatterAdd:
      return scatter_recipe(inputs, attributes, true);
    case RecipeId::MaskedScatter:
      return masked_scatter_recipe(inputs);
    default:
      throw std::invalid_argument("unknown recipe");
  }
}
