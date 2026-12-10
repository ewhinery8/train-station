#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/Context.h>
#include <c10/util/Exception.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/optim/sgd.h>
#include <torch/utils.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

thread_local bool skip_domain = false;
thread_local uint32_t noted_kind = REFERENCE_KIND_UNSET;

} // namespace

void note_kind(uint32_t kind) { noted_kind = kind; }

uint32_t take_kind() {
    uint32_t kind = noted_kind;
    noted_kind = REFERENCE_KIND_UNSET;
    return kind;
}

void set_skip_domain(bool skip) { skip_domain = skip; }

bool domain_skipped() { return skip_domain; }

using recipes::convolution;
using recipes::graph_probe;
using recipes::training_primitive;

std::vector<at::Tensor> run_recipe_outputs(RecipeId recipe_id,
                                           std::vector<at::Tensor> const& inputs,
                                           std::vector<uint8_t> const& attributes) {
    if (recipe_id == RecipeId::MinDim || recipe_id == RecipeId::MaxDim) {
        return run_extreme_pair_recipe(recipe_id, inputs, attributes);
    }

    return {run_recipe(recipe_id, inputs, attributes)};
}

namespace {

using RecipeCallable = at::Tensor (*)(RecipeId, std::vector<at::Tensor> const&,
                                      std::vector<uint8_t> const&);

at::Tensor construct(RecipeId recipe, std::vector<at::Tensor> const&,
                     std::vector<uint8_t> const& attributes) {
    return run_construction_recipe(recipe, attributes);
}

at::Tensor convolution1d(RecipeId, std::vector<at::Tensor> const& inputs,
                         std::vector<uint8_t> const& attributes) {
    return convolution(inputs, attributes, false);
}

at::Tensor convolution2d(RecipeId, std::vector<at::Tensor> const& inputs,
                         std::vector<uint8_t> const& attributes) {
    return convolution(inputs, attributes, true);
}

at::Tensor graph(RecipeId, std::vector<at::Tensor> const& inputs,
                 std::vector<uint8_t> const& attributes) {
    return graph_probe(inputs, attributes);
}

at::Tensor allocation_throw(RecipeId, std::vector<at::Tensor> const&, std::vector<uint8_t> const&) {
    throw std::bad_alloc();
}

at::Tensor unclassified_throw(RecipeId, std::vector<at::Tensor> const&,
                              std::vector<uint8_t> const&) {
    TORCH_CHECK(false, "unclassified native exception");
}

at::Tensor harness_throw(RecipeId, std::vector<at::Tensor> const&, std::vector<uint8_t> const&) {
    note_kind(REFERENCE_KIND_EXECUTION);
    TORCH_CHECK(false, "intentional harness exception");
}

/// Forwards `recipe_id` to the family that owns it. An id no family owns is an unknown recipe, and
/// ids 253..255 are the harness hooks for a bad allocation and two failure classes.
RecipeCallable resolve_recipe(RecipeId recipe_id) {
    switch (recipe_id) {
    case RecipeId::Add:
    case RecipeId::Mul:
    case RecipeId::Sub:
    case RecipeId::Square:
    case RecipeId::Fill:
    case RecipeId::Div:
    case RecipeId::Eq:
    case RecipeId::Ne:
    case RecipeId::Lt:
    case RecipeId::Le:
    case RecipeId::Gt:
    case RecipeId::Ge:
    case RecipeId::LogicalAnd:
    case RecipeId::LogicalOr:
    case RecipeId::LogicalNot:
    case RecipeId::Pow:
    case RecipeId::PowScalar:
    case RecipeId::Fmod:
    case RecipeId::Exp:
    case RecipeId::Exp2:
    case RecipeId::Expm1:
    case RecipeId::Log:
    case RecipeId::Log2:
    case RecipeId::Log10:
    case RecipeId::Log1p:
    case RecipeId::Sqrt:
    case RecipeId::Rsqrt:
    case RecipeId::Reciprocal:
    case RecipeId::Abs:
    case RecipeId::Neg:
    case RecipeId::Sign:
    case RecipeId::Sin:
    case RecipeId::Cos:
    case RecipeId::Tan:
    case RecipeId::Asin:
    case RecipeId::Acos:
    case RecipeId::Atan:
    case RecipeId::Sinh:
    case RecipeId::Cosh:
    case RecipeId::Tanh:
    case RecipeId::Asinh:
    case RecipeId::Acosh:
    case RecipeId::Atanh:
    case RecipeId::Erf:
    case RecipeId::Erfc:
    case RecipeId::Atan2:
    case RecipeId::Relu:
    case RecipeId::LeakyRelu:
    case RecipeId::Sigmoid:
    case RecipeId::Silu:
    case RecipeId::Gelu:
    case RecipeId::Clamp:
    case RecipeId::WhereCond:
    case RecipeId::LogAddExp:
    case RecipeId::Maximum:
    case RecipeId::Minimum:
    case RecipeId::IsFinite:
    case RecipeId::IsNan:
    case RecipeId::IsInf:
    case RecipeId::CastToF64:
    case RecipeId::CastToF32:
    case RecipeId::Remainder:
    case RecipeId::DivFloor:
    case RecipeId::Addcmul:
    case RecipeId::Lerp:
    case RecipeId::Addcdiv:
        return run_elementwise_recipe;
    case RecipeId::Sum:
    case RecipeId::Matmul:
    case RecipeId::Softmax:
    case RecipeId::Bmm:
    case RecipeId::Linear:
    case RecipeId::SumDims:
    case RecipeId::Product:
    case RecipeId::Mean:
    case RecipeId::Min:
    case RecipeId::Max:
    case RecipeId::ArgMin:
    case RecipeId::ArgMax:
    case RecipeId::Any:
    case RecipeId::All:
    case RecipeId::Norm:
    case RecipeId::Var:
    case RecipeId::Std:
    case RecipeId::LogSumExp:
    case RecipeId::LogSoftmax:
    case RecipeId::CumSum:
    case RecipeId::CumProd:
    case RecipeId::MinDim:
    case RecipeId::MaxDim:
    case RecipeId::MinAll:
    case RecipeId::MaxAll:
        return run_reduction_recipe;
    case RecipeId::Copy:
    case RecipeId::ViewProbe:
    case RecipeId::Stack:
    case RecipeId::Concatenate:
    case RecipeId::Select:
    case RecipeId::Unfold:
    case RecipeId::Compact:
    case RecipeId::Index:
    case RecipeId::SetIndex:
        return run_view_index_recipe;
    case RecipeId::Gather:
    case RecipeId::IndexSelect:
    case RecipeId::MaskedSelect:
    case RecipeId::MaskedFill:
    case RecipeId::Scatter:
    case RecipeId::ScatterAdd:
    case RecipeId::MaskedScatter:
        return run_select_recipe;
    case RecipeId::DivTrunc:
    case RecipeId::BitwiseAnd:
    case RecipeId::BitwiseOr:
    case RecipeId::BitwiseXor:
    case RecipeId::BitwiseNot:
    case RecipeId::ShiftLeft:
    case RecipeId::ShiftRight:
    case RecipeId::Cast:
        return run_int_recipe;
    case RecipeId::Empty:
    case RecipeId::EmptyLike:
    case RecipeId::ZerosLike:
    case RecipeId::OnesLike:
    case RecipeId::FullLike:
        return run_allocation_recipe;
    case RecipeId::Ones:
    case RecipeId::Full:
        return run_constant_recipe;
    case RecipeId::Arange:
    case RecipeId::Linspace:
    case RecipeId::Uniform:
    case RecipeId::Normal:
    case RecipeId::Randint:
    case RecipeId::Randperm:
        return construct;
    case RecipeId::Conv1d:
        return convolution1d;
    case RecipeId::Conv2d:
        return convolution2d;
    case RecipeId::LayerNorm:
    case RecipeId::RmsNorm:
    case RecipeId::CrossEntropy:
    case RecipeId::Attention:
        return training_primitive;
    case RecipeId::GraphProbe:
        return graph;
    case RecipeId::AllocationThrow:
        return allocation_throw;
    case RecipeId::UnclassifiedThrow:
        return unclassified_throw;
    case RecipeId::HarnessThrow:
        return harness_throw;
    default:
        throw std::invalid_argument("unknown recipe");
    }
}

} // namespace

at::Tensor run_recipe(RecipeId recipe_id, std::vector<at::Tensor> const& inputs,
                      std::vector<uint8_t> const& attributes) {
    return resolve_recipe(recipe_id)(recipe_id, inputs, attributes);
}

extern "C" int32_t reference_admit_recipe(uint32_t recipe_id, uint8_t const* attributes,
                                          uint64_t attributes_bytes, uint32_t cuda) noexcept {
    try {
        auto const recipe = static_cast<RecipeId>(recipe_id);
        auto const callable = resolve_recipe(recipe);
        if (callable == nullptr || cuda > 1 || (attributes_bytes != 0 && attributes == nullptr)) {
            return REFERENCE_INVALID;
        }
        if (cuda != 0 && (!at::hasCUDA() || at::getNumGPUs() == 0 ||
                          (recipe != RecipeId::Add && recipe != RecipeId::Mul &&
                           recipe != RecipeId::Matmul && recipe != RecipeId::GraphProbe))) {
            return REFERENCE_UNSUPPORTED;
        }
        if (recipe == RecipeId::GraphProbe) {
            if (attributes_bytes == 0 || attributes_bytes % 4 != 0) {
                return REFERENCE_INVALID;
            }
            uint32_t opcode;
            std::memcpy(&opcode, attributes, sizeof(opcode));
            if (opcode == 0 || opcode > 36 || (cuda != 0 && opcode != 9 && opcode != 35)) {
                return REFERENCE_UNSUPPORTED;
            }
            if (opcode == 25 && attributes_bytes == 20) {
                uint32_t geometry;
                std::memcpy(&geometry, attributes + 12, sizeof(geometry));
                if (geometry == 5) {
                    return REFERENCE_UNSUPPORTED;
                }
            }
        }
        return REFERENCE_OK;
    } catch (...) {
        return REFERENCE_UNSUPPORTED;
    }
}
