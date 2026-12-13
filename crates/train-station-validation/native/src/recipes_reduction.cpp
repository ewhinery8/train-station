#include "recipes_support.hpp"
#include "train_station_reference.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

using recipes::arg_reduce;
using recipes::bmm_recipe;
using recipes::check_axes;
using recipes::extreme_all;
using recipes::extreme_pair;
using recipes::linear_recipe;
using recipes::mask_reduce;
using recipes::mean_reduce;
using recipes::moment_reduce;
using recipes::prod_reduce;
using recipes::read_dim;
using recipes::read_reduce;
using recipes::reject_empty_extreme;
using recipes::require_matmul;
using recipes::sum_reduce;
using recipes::vector_norm;

std::vector<at::Tensor> run_extreme_pair_recipe(RecipeId recipe_id,
                                                std::vector<at::Tensor> const& inputs,
                                                std::vector<uint8_t> const& attributes) {
    bool const minimum = recipe_id == RecipeId::MinDim;
    require_n(inputs, 1, minimum ? "min_dim" : "max_dim");
    auto attr = read_reduce(attributes);
    check_axes(inputs[0], attr.dims);

    return extreme_pair(inputs[0], attr, minimum);
}

at::Tensor run_reduction_recipe(RecipeId recipe_id, std::vector<at::Tensor> const& inputs,
                                std::vector<uint8_t> const& attributes) {
    switch (recipe_id) {
    case RecipeId::Sum:
        require_n(inputs, 1, "sum");
        return at::sum(inputs[0]);
    case RecipeId::Matmul:
        if (inputs.size() != 2) {
            throw std::invalid_argument("matmul requires two inputs");
        }
        require_matmul(inputs[0], inputs[1]);
        if (inputs[0].scalar_type() != inputs[1].scalar_type()) {
            reject_kind(REFERENCE_KIND_DTYPE, "matmul operands have different dtypes");
        }
        return at::matmul(inputs[0], inputs[1]);
    case RecipeId::Softmax: {
        require_n(inputs, 1, "softmax");
        auto axis = recipes::read_axis(attributes);
        return at::softmax(inputs[0], axis.dim, axis.dtype);
    }
    case RecipeId::Bmm:
        return bmm_recipe(inputs);
    case RecipeId::Linear:
        return linear_recipe(inputs);
    case RecipeId::SumDims: {
        require_n(inputs, 1, "sum_dims");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return sum_reduce(inputs[0], attr);
    }
    case RecipeId::Product: {
        require_n(inputs, 1, "product");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return prod_reduce(inputs[0], attr);
    }
    case RecipeId::Mean: {
        require_n(inputs, 1, "mean");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return mean_reduce(inputs[0], attr);
    }
    case RecipeId::Min: {
        require_n(inputs, 1, "min");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        reject_empty_extreme(inputs[0], attr, "min of an empty reduction has no identity");
        if (attr.dims.empty()) {
            return at::amin(inputs[0], c10::IntArrayRef{}, attr.keepdim);
        }
        return at::amin(inputs[0], attr.dims, attr.keepdim);
    }
    case RecipeId::Max: {
        require_n(inputs, 1, "max");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        reject_empty_extreme(inputs[0], attr, "max of an empty reduction has no identity");
        if (attr.dims.empty()) {
            return at::amax(inputs[0], c10::IntArrayRef{}, attr.keepdim);
        }
        return at::amax(inputs[0], attr.dims, attr.keepdim);
    }
    case RecipeId::MinDim:
    case RecipeId::MaxDim:
        // The tensor-valued entry publishes the differentiated values; eager runs publish both.
        return run_extreme_pair_recipe(recipe_id, inputs, attributes)[0];
    case RecipeId::MinAll:
        require_n(inputs, 1, "min_all");
        return extreme_all(inputs[0], true);
    case RecipeId::MaxAll:
        require_n(inputs, 1, "max_all");
        return extreme_all(inputs[0], false);
    case RecipeId::ArgMin: {
        require_n(inputs, 1, "argmin");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return arg_reduce(inputs[0], attr, true);
    }
    case RecipeId::ArgMax: {
        require_n(inputs, 1, "argmax");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return arg_reduce(inputs[0], attr, false);
    }
    case RecipeId::Any: {
        require_n(inputs, 1, "any");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return mask_reduce(inputs[0], attr, false);
    }
    case RecipeId::All: {
        require_n(inputs, 1, "all");
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        return mask_reduce(inputs[0], attr, true);
    }
    case RecipeId::Norm: {
        require_n(inputs, 1, "norm");
        return vector_norm(inputs[0], attributes);
    }
    case RecipeId::Var: {
        require_n(inputs, 1, "var");
        return moment_reduce(inputs[0], attributes, false);
    }
    case RecipeId::Std: {
        require_n(inputs, 1, "std");
        return moment_reduce(inputs[0], attributes, true);
    }
    case RecipeId::LogSumExp: {
        require_n(inputs, 1, "logsumexp");
        if (attributes.size() == 9) {
            int64_t const dim = read_dim(attributes);
            bool const keepdim = attributes[8] != 0;
            return at::logsumexp(inputs[0], at::IntArrayRef(&dim, 1), keepdim);
        }
        auto attr = read_reduce(attributes);
        check_axes(inputs[0], attr.dims);
        if (attr.dims.empty()) {
            for (int64_t axis = 0; axis < inputs[0].dim(); ++axis) {
                attr.dims.push_back(axis);
            }
        }
        return at::logsumexp(inputs[0], attr.dims, attr.keepdim);
    }
    case RecipeId::LogSoftmax: {
        require_n(inputs, 1, "log_softmax");
        auto axis = recipes::read_axis(attributes);
        return at::log_softmax(inputs[0], axis.dim, axis.dtype);
    }
    case RecipeId::CumSum: {
        require_n(inputs, 1, "cumsum");
        auto axis = recipes::read_axis(attributes);
        return at::cumsum(inputs[0], axis.dim, axis.dtype);
    }
    case RecipeId::CumProd: {
        require_n(inputs, 1, "cumprod");
        auto axis = recipes::read_axis(attributes);
        return at::cumprod(inputs[0], axis.dim, axis.dtype);
    }
    default:
        throw std::invalid_argument("unknown recipe");
    }
}
