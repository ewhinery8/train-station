#pragma once

#include "recipe_ids.hpp"

#include <ATen/ATen.h>

#include <cstdint>
#include <vector>

at::Tensor run_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                      std::vector<uint8_t> const &attributes);

/// Every forward output of a recipe, in publication order: the paired `min`/`max` overloads
/// return values then indices, every other recipe the single tensor of `run_recipe`.
std::vector<at::Tensor> run_recipe_outputs(RecipeId recipe_id,
                                           std::vector<at::Tensor> const &inputs,
                                           std::vector<uint8_t> const &attributes);

/// Recipes `min_dim` and `max_dim`: `torch.min(dim)` values and first-winner I64 indices.
std::vector<at::Tensor> run_extreme_pair_recipe(RecipeId recipe_id,
                                                std::vector<at::Tensor> const &inputs,
                                                std::vector<uint8_t> const &attributes);

/// Recipes 91..97: gather, index_select, masked_select, masked_fill, scatter,
/// scatter_add, masked_scatter.
at::Tensor run_select_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                             std::vector<uint8_t> const &attributes);

/// Recipes 100..107: div_trunc, bitwise and/or/xor/not, shift left/right, generic cast.
at::Tensor run_int_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                          std::vector<uint8_t> const &attributes);

void note_kind(uint32_t kind);
uint32_t take_kind();
void set_skip_domain(bool skip);
/// Whether timed execution disabled the content-domain scans of this thread.
bool domain_skipped();

/// Typed ones/full/fill wire: count, dtype, specimen and three reserved zero words.
at::Tensor run_constant_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                               std::vector<uint8_t> const &attributes);

/// Allocation wire: shape code, dtype, specimen and three reserved zeros. Empty is overwritten.
at::Tensor run_allocation_recipe(RecipeId recipe_id, std::vector<at::Tensor> const &inputs,
                                 std::vector<uint8_t> const &attributes);

at::Tensor run_construction_recipe(RecipeId recipe_id, std::vector<uint8_t> const &attributes);

/// Opcode 19 of graph probe recipe 36: a whole training workload (MLP with AdamW, class loss with
/// SGD) packed into one tensor, or the wire-revision ping. Native ATen and `torch::optim` only.
at::Tensor run_workload_recipe(std::vector<at::Tensor> const &inputs,
                               std::vector<uint8_t> const &attributes);
