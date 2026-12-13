#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace recipes {

// Workspace content-fallible domain: a typed operation error names the first invalid element.
// NaN is in-domain (NaN in, NaN out), so predicates use ordered comparisons.
// Convolution uses the actual pinned ATen overload, including string padding.
at::Tensor convolution(std::vector<at::Tensor> const &inputs,
                       std::vector<uint8_t> const &attributes, bool two_dimensional) {
  TORCH_CHECK(inputs.size() == 2 || inputs.size() == 3, "convolution input count");
  TORCH_CHECK(attributes.size() == 64, "convolution attribute length");
  int64_t words[8];
  std::memcpy(words, attributes.data(), 64);
  auto bias = inputs.size() == 3 ? std::optional<at::Tensor>(inputs[2]) : std::nullopt;
  int64_t const dimensions = two_dimensional ? 2 : 1;
  at::IntArrayRef stride(words, dimensions), padding(words + 2, dimensions), dilation(words + 4, dimensions);
  try {
    if (words[7] == 0) {
      return two_dimensional ? at::conv2d(inputs[0], inputs[1], bias, stride, padding, dilation, words[6])
                             : at::conv1d(inputs[0], inputs[1], bias, stride, padding, dilation, words[6]);
    }
    TORCH_CHECK(words[7] == 1 || words[7] == 2, "unknown convolution padding mode");
    std::string_view mode = words[7] == 1 ? "same" : "valid";
    return two_dimensional ? at::conv2d(inputs[0], inputs[1], bias, stride, mode, dilation, words[6])
                           : at::conv1d(inputs[0], inputs[1], bias, stride, mode, dilation, words[6]);
  } catch (c10::Error const &) {
    note_kind(REFERENCE_KIND_SHAPE);
    throw;
  }
}

}  // namespace recipes
