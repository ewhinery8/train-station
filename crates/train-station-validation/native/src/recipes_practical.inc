void practical_inputs(std::vector<at::Tensor> const& inputs) {
    for (auto const& input : inputs) {
        if (input.scalar_type() != at::kFloat || !input.device().is_cpu()) {
            throw std::invalid_argument("practical recipe requires F32 CPU inputs");
        }
    }
}

class PreparedPractical final : public StatefulRecipe {
  public:
    PreparedPractical(std::vector<at::Tensor> const& inputs, std::vector<uint8_t> const& attributes)
        : inputs_(inputs), attributes_(attributes) {
        practical_inputs(inputs);
        auto const opcode = read_u32(attributes, 0);
        if (read_u32(attributes, 1) != 1 || (opcode != 32 && opcode != 33)) {
            throw std::invalid_argument("prepared practical recipe requires revision 1");
        }
        auto const count = read_u32(attributes, opcode == 32 ? 4 : 3);
        if (opcode == 32) {
            if (attributes.size() != 28 || read_u32(attributes, 2) > 1 ||
                read_u32(attributes, 3) > 1 ||
                (count != 16 && count != 8192 && count != 16777216) ||
                read_u32(attributes, 5) != 6 || read_u32(attributes, 6) != (1u << 30) ||
                inputs.size() != 6) {
                throw std::invalid_argument(
                    "rotating slots require three input pairs and six rounds under 1 GiB");
            }
        } else if (attributes.size() != 16 || read_u32(attributes, 2) > 3 ||
                   (count != 16 && count != 8192 && count != 65536 && count != 1048576) ||
                   inputs.size() != 2) {
            throw std::invalid_argument("destination mode or count differs from frozen definition");
        }
        for (auto const& input : inputs) {
            if (input.dim() != 1 || input.numel() != count) {
                throw std::invalid_argument("practical input shape differs from frozen count");
            }
        }
        if (opcode == 32) {
            for (size_t slot = 0; slot < 3; ++slot) {
                slots_.push_back(at::zeros_like(inputs[0]));
            }
            return;
        }
        auto const mode = read_u32(attributes, 2);
        auto target = inputs[0].detach().clone();
        if (mode == 3) {
            auto base = at::zeros({count + 2}, target.options());
            base.narrow(0, 1, count).copy_(target);
            alias_ = base;
            target = base.narrow(0, 1, count);
        } else if (mode == 2) {
            at::AutoGradMode record(true);
            target.set_requires_grad(true);
            alias_ = target;
            saved_ = at::square(target);
            seed_ = at::empty_like(target);
            auto* data = seed_.data_ptr<float>();
            for (uint32_t index = 0; index < count; ++index) {
                data[index] = (static_cast<float>(index % 7) - 3.0f) / 8.0f;
            }
        } else if (mode == 1) {
            alias_ = target;
        }
        slots_.push_back(target);
    }

    void invoke(bool capture) override {
        outputs_.clear();
        if (read_u32(attributes_, 0) == 32) {
            torch::NoGradGuard guard;
            std::vector<at::Tensor> sums(3);
            bool const consumed = read_u32(attributes_, 3) != 0;
            for (size_t round = 0; round < 6; ++round) {
                size_t const slot = round % 3;
                slots_[slot] = read_u32(attributes_, 2) == 0
                                   ? at::add(inputs_[2 * slot], inputs_[2 * slot + 1])
                                   : inputs_[2 * slot].clone();
                if (consumed) {
                    sums[slot] = at::sum(slots_[slot]);
                }
            }
            outputs_ = consumed ? std::move(sums) : slots_;
            finish(capture);
            return;
        }
        {
            torch::NoGradGuard guard;
            if (read_u32(attributes_, 2) != 0) {
                slots_[0] = slots_[0].contiguous().clone();
            }
            slots_[0].add_(inputs_[1]);
        }
        outputs_.push_back(slots_[0]);
        if (alias_.defined()) {
            outputs_.push_back(alias_);
        }
        if (saved_.defined()) {
            torch::autograd::backward({saved_}, {seed_}, false, false);
            outputs_.push_back(alias_.grad());
        }
        finish(capture);
    }

    at::Tensor observe() const override {
        if (!packet_.defined()) {
            throw std::invalid_argument("practical observation requires captured invocation");
        }
        return packet_;
    }

    std::vector<at::Tensor> publications() const override {
        return packet_.defined() ? std::vector<at::Tensor>{packet_} : std::vector<at::Tensor>{};
    }

  private:
    void finish(bool capture) {
        torch::NoGradGuard guard;
        if (capture) {
            std::vector<at::Tensor> flattened;
            for (auto const& output : outputs_) {
                flattened.push_back(output.reshape({-1}));
            }
            packet_ = at::cat(flattened);
        } else {
            packet_ = at::Tensor{};
        }
        outputs_.clear();
        slots_.clear();
        alias_ = saved_ = seed_ = at::Tensor{};
    }
    std::vector<at::Tensor> inputs_;
    std::vector<uint8_t> attributes_;
    std::vector<at::Tensor> slots_;
    std::vector<at::Tensor> outputs_;
    at::Tensor alias_, saved_, seed_, packet_;
};

at::Tensor practical_recipe(std::vector<at::Tensor> const& inputs,
                            std::vector<uint8_t> const& attributes) {
    practical_inputs(inputs);
    auto const opcode = read_u32(attributes, 0);
    if (opcode == 32 || opcode == 33) {
        PreparedPractical prepared(inputs, attributes);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (read_u32(attributes, 1) != 1) {
        throw std::invalid_argument("practical recipe requires revision 1");
    }
    torch::NoGradGuard guard;
    if (opcode == 31) {
        require_n(inputs, 3, "epilogue input, weight, bias");
        if (attributes.size() != 8 || inputs[0].dim() != 2 || inputs[0].size(1) != 64 ||
            (inputs[0].size(0) != 1 && inputs[0].size(0) != 256) ||
            inputs[1].sizes() != at::IntArrayRef({64, 64}) ||
            inputs[2].sizes() != at::IntArrayRef({64})) {
            throw std::invalid_argument("epilogue geometry differs from frozen definition");
        }
        return at::relu(at::linear(inputs[0], inputs[1], inputs[2]));
    }
    if (opcode != 34 || attributes.size() != 12 || read_u32(attributes, 2) > 4) {
        throw std::invalid_argument("unknown inline attribute mode");
    }
    auto const mode = read_u32(attributes, 2);
    require_n(inputs, mode == 1 ? 3 : (mode == 3 || mode == 4 ? 2 : 1), "inline attribute inputs");
    auto const& input = inputs[0];
    if ((input.sizes() != at::IntArrayRef({4, 7}) && input.sizes() != at::IntArrayRef({16}) &&
         input.sizes() != at::IntArrayRef({256, 1024})) ||
        (mode <= 1 && input.dim() != 2)) {
        throw std::invalid_argument("inline attribute geometry differs from frozen definition");
    }
    switch (mode) {
    case 0:
        return at::softmax(input, 1);
    case 1:
        return at::layer_norm(input, {input.size(1)}, inputs[1], inputs[2], 1e-5);
    case 2:
        return at::add(input, 0.25);
    case 3: {
        auto mask = at::empty(input.sizes(), input.options().dtype(at::kBool));
        auto* data = mask.data_ptr<bool>();
        for (int64_t index = 0; index < input.numel(); ++index) {
            data[index] = index % 3 == 0;
        }
        return at::where(mask, input, inputs[1]);
    }
    case 4:
        return at::add(input, inputs[1]);
    }
    throw std::invalid_argument("unknown practical recipe");
}
