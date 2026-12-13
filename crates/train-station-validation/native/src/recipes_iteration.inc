// Private iteration-v1 recipes, included inside recipes' anonymous namespace.

struct IterationRecipe {
    uint32_t mode;
    uint32_t geometry;
    int64_t axis;
};

IterationRecipe iteration_recipe(std::vector<uint8_t> const& attributes) {
    if (attributes.size() != 20 || read_u32(attributes, 1) != 1 || read_u32(attributes, 2) > 4 ||
        read_u32(attributes, 3) > 7) {
        throw std::invalid_argument("iteration-v1 requires five valid recipe words");
    }
    auto const axis = read_u32(attributes, 4);
    IterationRecipe const recipe{read_u32(attributes, 2), read_u32(attributes, 3),
                                 axis == UINT32_MAX ? -1 : static_cast<int64_t>(axis)};
    bool valid_axis;
    if (recipe.mode == 2) {
        valid_axis = recipe.axis == -1;
    } else {
        switch (recipe.geometry) {
        case 0:
            valid_axis = recipe.axis == 0;
            break;
        case 1:
        case 2:
        case 3:
        case 6:
            valid_axis = recipe.axis == 0 || recipe.axis == 1;
            break;
        case 4:
        case 5:
            valid_axis = recipe.axis == -1;
            break;
        case 7:
            valid_axis = recipe.axis == -1 || recipe.axis == 16;
            break;
        default:
            throw std::logic_error("validated iteration geometry");
        }
    }
    if (!valid_axis || (recipe.mode == 3 && recipe.geometry == 0)) {
        throw std::invalid_argument("inapplicable iteration-v1 axis or empty bulk");
    }
    if (recipe.geometry == 5) {
        throw std::invalid_argument("iteration-v1 reverse has no equal-layout ATen view");
    }
    return recipe;
}

std::vector<int64_t> iteration_base_shape(uint32_t geometry) {
    switch (geometry) {
    case 0:
        return {0, 3};
    case 1:
        return {3, 5};
    case 2:
        return {1024, 1025};
    case 3:
        return {33, 17};
    case 4:
        return {18};
    case 6:
        return {1, 33};
    case 7: {
        std::vector<int64_t> shape(17, 1);
        shape[15] = 3;
        shape[16] = 5;
        return shape;
    }
    default:
        throw std::logic_error("validated native iteration geometry");
    }
}

at::Tensor iteration_view(at::Tensor const& base, uint32_t geometry) {
    switch (geometry) {
    case 3:
        return base.transpose(0, 1);
    case 4:
        return base.narrow(0, 1, 17);
    case 6:
        return base.expand({17, 33});
    default:
        return base;
    }
}

// ATen has no logical-scalar iterator. Repeated public selects preserve the live view.
at::Tensor iteration_item(at::Tensor const& view, int64_t axis, int64_t index) {
    if (axis >= 0) {
        return view.select(axis, index);
    }
    auto item = view;
    auto trailing = view.numel();
    for (int64_t dim = 0; dim < view.dim(); ++dim) {
        trailing /= view.size(dim);
        auto const coordinate = index / trailing;
        index %= trailing;
        item = item.select(0, coordinate);
    }
    return item;
}

std::vector<at::Tensor> iteration_items(at::Tensor const& view, int64_t axis) {
    if (axis >= 0) {
        return view.unbind(axis);
    }
    std::vector<at::Tensor> items;
    items.reserve(static_cast<size_t>(view.numel()));
    for (int64_t index = 0; index < view.numel(); ++index) {
        items.push_back(iteration_item(view, axis, index));
    }
    return items;
}

uint64_t iteration_word(at::Tensor const& tensor, int64_t index) {
    auto const width = tensor.element_size();
    int64_t offset = 0;
    for (int64_t axis = tensor.dim(); axis-- > 0;) {
        offset += (index % tensor.size(axis)) * tensor.stride(axis);
        index /= tensor.size(axis);
    }
    auto const* source = static_cast<uint8_t const*>(tensor.const_data_ptr()) + offset * width;
    uint64_t word = 0;
    if (width == 4) {
        uint32_t narrow;
        std::memcpy(&narrow, source, 4);
        word = narrow;
    } else {
        std::memcpy(&word, source, 8);
    }
    return word;
}

int64_t iteration_signed_word(uint64_t word) {
    int64_t result;
    std::memcpy(&result, &word, 8);
    return result;
}

void iteration_observe(at::Tensor const& tensor, std::vector<int64_t>& packet) {
    packet.push_back(tensor.dim());
    packet.insert(packet.end(), tensor.sizes().begin(), tensor.sizes().end());
    packet.push_back(tensor.numel());
    for (int64_t index = 0; index < tensor.numel(); ++index) {
        packet.push_back(iteration_signed_word(iteration_word(tensor, index)));
    }
}

void iteration_sparse(std::vector<at::Tensor> const& inputs,
                      std::pair<at::Tensor, at::Tensor> const& tensors, IterationRecipe recipe,
                      std::vector<int64_t>& packet) {
    auto const& [base, view] = tensors;
    auto const& seed = inputs[1];
    if (seed.sizes() != view.sizes() || seed.scalar_type() != view.scalar_type()) {
        throw std::invalid_argument("iteration-v1 sparse seed shape or dtype differs");
    }
    auto const count = recipe.axis < 0 ? view.numel() : view.size(recipe.axis);
    if (count == 0) {
        packet.push_back(0);
        return;
    }
    std::vector<at::Tensor> items{iteration_item(view, recipe.axis, 0)};
    if (count > 1) {
        items.push_back(iteration_item(view, recipe.axis, count - 1));
    }
    for (size_t ordinal = 0; ordinal < items.size(); ++ordinal) {
        auto const index = ordinal == 0 ? 0 : count - 1;
        items[ordinal].retain_grad();
        items[ordinal].backward(iteration_item(seed, recipe.axis, index), true);
    }
    packet[5] = static_cast<int64_t>(items.size());
    packet[6] = base.numel();
    packet.push_back(static_cast<int64_t>(1 + 2 * items.size()));
    iteration_observe(base.grad(), packet);
    for (auto const& item : items) {
        packet[6] += 2 * item.numel();
        iteration_observe(item, packet);
        iteration_observe(item.grad(), packet);
    }
    base.mutable_grad() = at::Tensor();
}

at::Tensor iteration_probe(std::vector<at::Tensor> const& inputs,
                           std::vector<uint8_t> const& attributes) {
    auto const recipe = iteration_recipe(attributes);
    require_n(inputs, recipe.mode == 4 ? 2 : 1, "iteration-v1 input count differs from lifecycle");
    auto const& input = inputs[0];
    if (input.sizes().vec() != iteration_base_shape(recipe.geometry) || !input.device().is_cpu() ||
        (input.scalar_type() != at::kFloat && input.scalar_type() != at::kDouble)) {
        throw std::invalid_argument("iteration-v1 base shape, dtype or device differs");
    }
    at::AutoGradMode record(recipe.mode == 4);
    auto base = input.detach().set_requires_grad(recipe.mode == 4);
    auto view = iteration_view(base, recipe.geometry);
    auto const count = recipe.axis < 0 ? view.numel() : view.size(recipe.axis);
    std::vector<int64_t> packet{
        1, recipe.mode, recipe.geometry, recipe.axis, static_cast<int64_t>(input.element_size()), 0,
        0};
    switch (recipe.mode) {
    case 0: {
        packet[5] = count == 0 ? 0 : 1;
        packet.push_back(packet[5]);
        if (count != 0) {
            auto item = iteration_item(view, recipe.axis, 0);
            packet[6] = item.numel();
            iteration_observe(item, packet);
        }
        break;
    }
    case 1: {
        auto items = iteration_items(view, recipe.axis);
        packet[5] = static_cast<int64_t>(items.size());
        packet[6] = view.numel();
        packet.push_back(packet[5]);
        for (auto const& item : items) {
            iteration_observe(item, packet);
        }
        break;
    }
    case 2: {
        uint64_t checksum = 0;
        for (int64_t index = 0; index < view.numel(); ++index) {
            checksum += iteration_word(view, index);
        }
        packet[6] = view.numel();
        packet.push_back(iteration_signed_word(checksum));
        break;
    }
    case 3: {
        auto items = iteration_items(view, recipe.axis);
        packet[5] = static_cast<int64_t>(items.size());
        for (auto& item : items) {
            item = at::square(item);
        }
        auto output = at::stack(items, recipe.axis < 0 ? 0 : recipe.axis);
        packet[6] = output.numel();
        packet.push_back(1);
        iteration_observe(output, packet);
        break;
    }
    case 4:
        iteration_sparse(inputs, {base, view}, recipe, packet);
        break;
    }
    return at::tensor(packet, at::TensorOptions().dtype(at::kLong));
}
