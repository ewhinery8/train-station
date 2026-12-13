void cache_leaves(ReferenceCase* prepared) {
    prepared->tracked.clear();
    prepared->tracked_index.assign(prepared->inputs.size(), SIZE_MAX);
    prepared->tracked_identity.assign(prepared->inputs.size(), 0);
    std::unordered_map<uint32_t, size_t> by_key;
    for (size_t i = 0; i < prepared->inputs.size(); ++i) {
        if (prepared->requires_grad[i] == 0) {
            continue;
        }
        uint32_t const key = prepared->leaf_keys[i];
        if (key != 0) {
            auto found = by_key.find(key);
            if (found != by_key.end()) {
                prepared->tracked_index[i] = found->second;
                continue;
            }
        }
        auto leaf = prepared->bases[i].defined() ? prepared->bases[i].detach().clone()
                                                 : prepared->inputs[i].detach().clone();
        leaf.set_requires_grad(true);
        size_t const slot = prepared->tracked.size();
        prepared->tracked.push_back(std::move(leaf));
        prepared->tracked_index[i] = slot;
        if (key != 0) {
            by_key.emplace(key, slot);
        }
    }
    for (size_t i = 0; i < prepared->inputs.size(); ++i) {
        if (prepared->requires_grad[i] != 0) {
            auto const& root = prepared->tracked[prepared->tracked_index[i]];
            auto const& view = prepared->inputs[i];
            prepared->tracked_identity[i] =
                !prepared->normalized_views.contains(i) && root.sizes() == view.sizes() &&
                root.strides() == view.strides() && root.storage_offset() == view.storage_offset();
        }
    }
}

std::vector<at::Tensor> tracked_inputs(ReferenceCase* prepared) {
    std::vector<at::Tensor> inputs;
    inputs.reserve(prepared->inputs.size());
    for (size_t i = 0; i < prepared->inputs.size(); ++i) {
        if (prepared->requires_grad[i] == 0) {
            inputs.push_back(prepared->inputs[i]);
            continue;
        }
        auto const& root = prepared->tracked[prepared->tracked_index[i]];
        if (prepared->tracked_identity[i] != 0) {
            inputs.push_back(root);
            continue;
        }
        inputs.push_back(input_view(*prepared, i, root));
    }
    return inputs;
}

at::Tensor forward_tracked(ReferenceCase* prepared, bool timed, at::Tensor* projected = nullptr) {
    auto inputs = tracked_inputs(prepared);
    SkipDomain skip(timed);
    if (row_profile(prepared)) {
        return row_output(prepared, inputs, projected);
    }
    return run_recipe(prepared->recipe_id, inputs, prepared->attributes);
}

void seed_from_shape(ReferenceCase* prepared, at::Tensor const& output,
                     RunDescriptor const& descriptor) {
    torch::NoGradGuard guard;
    if (prepared->explicit_seed.defined()) {
        auto const& seed = prepared->explicit_seed;
        if (seed.sizes() != output.sizes() || seed.scalar_type() != output.scalar_type() ||
            seed.device() != output.device()) {
            throw std::invalid_argument("shared cotangent metadata differs from output");
        }
        prepared->timed_seed = seed;
        prepared->timed_explicit_seed = true;
        return;
    }
    if (descriptor.struct_size < sizeof(RunDescriptor) || descriptor.seed_count > 1 ||
        (descriptor.seed_count == 0) != (descriptor.seeds == nullptr)) {
        throw std::invalid_argument("timed preparation requires zero or one explicit seed");
    }
    if (descriptor.seed_count == 1) {
        auto seed = tensor_from_descriptor(tensor_descriptor_at(descriptor.seeds, 0),
                                           reference_device(*prepared->state));
        bool const half_wire =
            (output.scalar_type() == at::kHalf || output.scalar_type() == at::kBFloat16) &&
            seed.scalar_type() == at::kFloat;
        if (seed.sizes() != output.sizes() ||
            (seed.scalar_type() != output.scalar_type() && !half_wire)) {
            throw std::invalid_argument("timed cotangent shape or dtype differs from output");
        }
        prepared->timed_seed = seed.to(output.scalar_type());
        prepared->timed_explicit_seed = true;
        return;
    }
    prepared->timed_explicit_seed = false;
    if (is_training_primitive(prepared->recipe_id) || row_profile(prepared)) {
        auto staging = at::empty(output.sizes(), output.options().dtype(at::kFloat));
        auto* seed = staging.data_ptr<float>();
        for (int64_t index = 0; index < output.numel(); ++index) {
            seed[index] = (static_cast<float>(index % 7) - 3.0f) * 0.125f;
        }
        prepared->timed_seed = staging.to(output.scalar_type());
    } else {
        prepared->timed_seed = at::ones_like(output);
    }
}
