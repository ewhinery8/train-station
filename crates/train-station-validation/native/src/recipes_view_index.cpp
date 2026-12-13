#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <ATen/TensorIndexing.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

using recipes::read_dim;
using recipes::view_probe;

namespace {

// Join errors classified as the candidate does: an axis outside the rank is an index error;
// a rank-zero concatenation or pieces that differ in rank or off the joined axis are shape errors.
// Timed execution skips the check like the content scans, so its clock is unchanged.
void require_join(std::vector<at::Tensor> const &inputs, int64_t dim, bool insert) {
  if (domain_skipped()) {
    return;
  }
  auto const &first = inputs.front();
  if (!insert && first.dim() == 0) {
    reject_kind(REFERENCE_KIND_SHAPE, "zero-dimensional tensor cannot be concatenated");
  }
  int64_t const rank = first.dim() + (insert ? 1 : 0);
  if (dim < -rank || dim >= rank) {
    reject_kind(REFERENCE_KIND_INDEX, "join axis is outside the rank");
  }
  int64_t const axis = dim < 0 ? dim + rank : dim;
  for (auto const &input : inputs) {
    if (input.dim() != first.dim()) {
      reject_kind(REFERENCE_KIND_SHAPE, "join pieces must share a rank");
    }
    for (int64_t other = 0; other < first.dim(); ++other) {
      if ((insert || other != axis) && input.size(other) != first.size(other)) {
        reject_kind(REFERENCE_KIND_SHAPE, "join pieces must match off the joined axis");
      }
    }
  }
}

std::vector<at::indexing::TensorIndex> basic_index(std::vector<uint8_t> const &attributes) {
  if (attributes.size() < 8) {
    throw std::invalid_argument("index attributes are truncated");
  }
  int64_t count = 0;
  std::memcpy(&count, attributes.data(), 8);
  if (count < 0) {
    throw std::invalid_argument("index attribute count");
  }
  size_t bytes = 8 + static_cast<size_t>(count) * 32;
  if (attributes.size() < bytes) {
    throw std::invalid_argument("index attributes are truncated");
  }
  std::vector<at::indexing::TensorIndex> specs;
  specs.reserve(static_cast<size_t>(count));
  auto omitted = [](int64_t value) -> std::optional<c10::SymInt> {
    if (value == std::numeric_limits<int64_t>::min()) {
      return std::nullopt;
    }
    return c10::SymInt(value);
  };
  for (int64_t index = 0; index < count; ++index) {
    size_t base = 8 + static_cast<size_t>(index) * 32;
    int64_t tag = 0;
    int64_t first = 0;
    int64_t second = 0;
    int64_t step = 0;
    std::memcpy(&tag, attributes.data() + base, 8);
    std::memcpy(&first, attributes.data() + base + 8, 8);
    std::memcpy(&second, attributes.data() + base + 16, 8);
    std::memcpy(&step, attributes.data() + base + 24, 8);
    if (tag == 0) {
      specs.emplace_back(first);
    } else if (tag == 1) {
      specs.emplace_back(at::indexing::Slice(omitted(first), omitted(second), step));
    } else if (tag == 2) {
      specs.emplace_back(at::indexing::Ellipsis);
    } else if (tag == 3) {
      specs.emplace_back(std::nullopt);
    } else {
      throw std::invalid_argument("index attribute tag");
    }
  }
  return specs;
}

}  // namespace

at::Tensor run_view_index_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                                 std::vector<uint8_t> const &attributes) {
  switch (recipe_id) {
    case RecipeId::Copy: {
      // The empty attributes retain the materializer recipe used by copy_f64/copy_host.
      if (attributes.empty()) {
        if (inputs.empty() || inputs.size() > 2) {
          throw std::invalid_argument("copy materializer requires a source");
        }
        return inputs.back().clone();
      }
      if (inputs.size() != 2) {
        throw std::invalid_argument("copy requires dest and source");
      }
      if (attributes != std::vector<uint8_t>{1}) {
        throw std::invalid_argument("unknown copy recipe attributes");
      }
      auto result = at::empty(inputs[0].sizes(), inputs[0].options().requires_grad(false));
      return result.copy_(inputs[1]);
    }
    case RecipeId::ViewProbe:
      return view_probe(require_n(inputs, 1, "view_probe"), attributes);
    case RecipeId::Stack: {
      if (inputs.empty()) {
        throw std::invalid_argument("stack input count");
      }
      require_join(inputs, read_dim(attributes), true);
      return at::stack(inputs, read_dim(attributes));
    }
    case RecipeId::Concatenate: {
      if (inputs.empty()) {
        throw std::invalid_argument("concatenate input count");
      }
      require_join(inputs, read_dim(attributes), false);
      return at::cat(inputs, read_dim(attributes));
    }
    case RecipeId::Select: {
      require_n(inputs, 1, "select");
      if (attributes.size() < 16) {
        throw std::invalid_argument("select attributes are truncated");
      }
      int64_t index = 0;
      std::memcpy(&index, attributes.data() + 8, 8);
      return inputs[0].select(read_dim(attributes), index);
    }
    case RecipeId::Unfold: {
      require_n(inputs, 1, "unfold");
      if (attributes.size() < 24) {
        throw std::invalid_argument("unfold attributes are truncated");
      }
      int64_t size = 0;
      int64_t step = 0;
      std::memcpy(&size, attributes.data() + 8, 8);
      std::memcpy(&step, attributes.data() + 16, 8);
      return inputs[0].unfold(read_dim(attributes), size, step);
    }
    case RecipeId::Compact: {
      require_n(inputs, 1, "compact");
      return inputs[0].contiguous();
    }
    case RecipeId::Index: {
      require_n(inputs, 1, "index");
      auto specs = basic_index(attributes);
      return at::indexing::get_item(inputs[0], specs);
    }
    case RecipeId::SetIndex: {
      require_n(inputs, 2, "set_index");
      auto specs = basic_index(attributes);
      auto result = inputs[0].clone();
      at::indexing::set_item(result, specs, inputs[1]);
      return result;
    }
    default:
      throw std::invalid_argument("unknown recipe");
  }
}
