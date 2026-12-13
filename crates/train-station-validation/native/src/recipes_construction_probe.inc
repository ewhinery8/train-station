// Opcode 27: owning F32 import or one explicit public constructor invocation.
at::Tensor owning_construction_probe(std::vector<at::Tensor> const& inputs,
                                     std::vector<uint8_t> const& attributes) {
    if (attributes.size() != 16 || read_u32(attributes, 1) != 1 || read_u32(attributes, 2) > 4) {
        throw std::invalid_argument("malformed owning construction recipe");
    }
    auto const mode = read_u32(attributes, 2);
    int64_t const count = read_u32(attributes, 3);
    if (count != 0 && count != 1 && count != 16 && count != 8192 && count != 9625000 &&
        count != 38500000) {
        throw std::invalid_argument("owning construction count is outside the frozen controls");
    }
    auto const options = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    if (mode == 0 || mode == 4) {
        require_n(inputs, 1, "owning construction source");
        auto const& input = inputs[0];
        if (input.scalar_type() != at::kFloat || !input.device().is_cpu() || input.dim() != 1 ||
            input.size(0) != count || !input.is_contiguous()) {
            throw std::invalid_argument("owning import requires the packed F32 source count");
        }
        return count == 0 ? at::empty({0}, options)
                          : at::from_blob(input.data_ptr<float>(), {count}, options).clone();
    }
    require_inputs(inputs, 0, "constructor fill");
    switch (mode) {
    case 1:
        return at::zeros({count}, options);
    case 2:
        return at::ones({count}, options);
    case 3:
        return at::full({count}, 0.25, options);
    }
    throw std::invalid_argument("unknown owning construction mode");
}
