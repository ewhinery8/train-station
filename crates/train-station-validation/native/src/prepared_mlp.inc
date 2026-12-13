class PreparedMlp final : public StatefulRecipe {
    std::vector<at::Tensor> inputs;
    Header header;
    uint32_t kind, activation;
    bool scheduled_batches, rmsprop, adagrad, amsgrad, skip, unused, zero_gate, forward_only,
        stops_before_update;
    std::vector<int64_t> update_batches, batches;
    int64_t total;
    size_t parameter_count, per_step;
    std::vector<at::Tensor> parameters;
    std::unique_ptr<torch::optim::Optimizer> optimizer;
    Pack pack;
    bool captured = false;

  public:
    PreparedMlp(std::vector<at::Tensor> const& initial, Words& words, Header const& value,
                uint32_t optimizer_kind, bool scheduled)
        : inputs(initial), header(value), kind(optimizer_kind), scheduled_batches(scheduled),
          pack{value.dtype, {}} {
        rmsprop = kind == kOptimizerRmsProp;
        adagrad = kind == kOptimizerAdagrad;
        int64_t const input_features = words.count(), hidden = words.count(),
                      output_features = words.count();
        activation = words.word();
        int64_t const first_rows = words.count(), second_rows = words.count();
        double const learning_rate = words.real(), beta1 = words.real(), beta2 = words.real();
        double const epsilon = words.real(), decay = words.real();
        amsgrad = (header.flags & kAmsgrad) != 0;
        skip = (header.flags & kSkipZeroGrad) != 0;
        unused = (header.flags & kUnusedParameter) != 0;
        zero_gate = (header.flags & kZeroGate) != 0;
        forward_only = header.scope == kScopeForward;
        stops_before_update = header.scope != 0;

        if (scheduled_batches) {
            if (first_rows != 0 || second_rows != 0) {
                invalid("scheduled MLP does not carry repeated microbatches");
            }
            for (int64_t step = 0; step < header.steps; ++step) {
                int64_t const rows = words.count();
                if (rows == 0) {
                    invalid("scheduled MLP has an empty batch");
                }
                update_batches.push_back(rows);
            }
        }
        uint32_t const allowed_flags =
            kAmsgrad | kSkipZeroGrad | kUnusedParameter | kZeroGate | kAdagradClockOffset;
        if (!words.exhausted() || (header.flags & ~allowed_flags) != 0 || input_features == 0 ||
            hidden == 0 || output_features == 0 || (!scheduled_batches && first_rows == 0) ||
            activation > 1 || (adagrad && amsgrad) ||
            (!adagrad && (header.flags & kAdagradClockOffset) != 0) ||
            (stops_before_update && skip)) {
            invalid("malformed MLP workload attributes");
        }
        batches = {first_rows};
        if (second_rows != 0) {
            batches.push_back(second_rows);
        }
        total = 0;
        for (auto rows : batches) {
            total += rows;
        }
        parameter_count = 4 + static_cast<size_t>(unused) + static_cast<size_t>(zero_gate);
        per_step = scheduled_batches ? 2 : 2 * batches.size();
        if (inputs.size() != parameter_count + static_cast<size_t>(header.steps) * per_step) {
            invalid("MLP workload input count");
        }

        for (size_t index = 0; index < parameter_count; ++index) {
            parameters.push_back(leaf(inputs[index], header.dtype));
        }
        using torch::optim::AdamW;
        using torch::optim::AdamWOptions;
        // Coefficient slots encode RMSProp alpha/momentum or Adagrad decay/initial accumulator.

        if (adagrad) {
            optimizer = std::make_unique<torch::optim::Adagrad>(
                parameters, torch::optim::AdagradOptions(learning_rate)
                                .lr_decay(beta1)
                                .initial_accumulator_value(beta2)
                                .eps(epsilon)
                                .weight_decay(decay));
        } else if (rmsprop) {
            optimizer = std::make_unique<torch::optim::RMSprop>(
                parameters, torch::optim::RMSpropOptions(learning_rate)
                                .alpha(beta1)
                                .momentum(beta2)
                                .eps(epsilon)
                                .weight_decay(decay)
                                .centered(amsgrad));
        } else {
            optimizer =
                std::make_unique<AdamW>(parameters, AdamWOptions(learning_rate)
                                                        .betas(std::make_tuple(beta1, beta2))
                                                        .eps(epsilon)
                                                        .weight_decay(decay)
                                                        .amsgrad(amsgrad));
        }
        // Match the candidate's prepared optimizer state instead of lazily allocating it
        // during the first measured update. State clocks remain at their initial value.
        if (!adagrad) {
            for (auto const& parameter : parameters) {
                if (rmsprop) {
                    auto state = std::make_unique<torch::optim::RMSpropParamState>();
                    state->step(0);
                    state->square_avg(at::zeros_like(parameter));
                    if (beta2 > 0) {
                        state->momentum_buffer(at::zeros_like(parameter));
                    }
                    if (amsgrad) {
                        state->grad_avg(at::zeros_like(parameter));
                    }
                    optimizer->state()[parameter.unsafeGetTensorImpl()] = std::move(state);
                } else {
                    auto state = std::make_unique<torch::optim::AdamWParamState>();
                    state->step(0);
                    state->exp_avg(at::zeros_like(parameter));
                    state->exp_avg_sq(at::zeros_like(parameter));
                    if (amsgrad) {
                        state->max_exp_avg_sq(at::zeros_like(parameter));
                    }
                    optimizer->state()[parameter.unsafeGetTensorImpl()] = std::move(state);
                }
            }
        }
        if ((header.flags & kAdagradClockOffset) != 0) {
            for (auto const& parameter : parameters) {
                auto* state =
                    static_cast<torch::optim::AdagradParamState*>(state_of(*optimizer, parameter));
                state->step(1);
            }
        }
    }

    void invoke(bool capture) override {
        at::AutoGradMode enable_grad(true);
        pack.pieces.clear();
        captured = false;
        for (int64_t step = 0; step < header.steps; ++step) {
            if (scheduled_batches) {
                batches = {update_batches[static_cast<size_t>(step)]};
                total = batches[0];
            }
            size_t cursor = parameter_count + static_cast<size_t>(step) * per_step;
            at::Tensor loss;
            if (capture) {
                loss = at::zeros({}, at::TensorOptions().dtype(header.dtype));
            }
            std::vector<at::Tensor> outputs, input_gradients;
            for (size_t batch = 0; batch < batches.size(); ++batch) {
                // Batch storage is immutable; only its gradient leaf is fresh.
                auto batch_input = inputs[cursor + 2 * batch].to(header.dtype).detach();
                batch_input.set_requires_grad(true);
                auto batch_target = inputs[cursor + 2 * batch + 1].to(header.dtype);
                if (batch_input.size(0) != batches[batch] ||
                    batch_target.size(0) != batches[batch]) {
                    invalid("MLP workload batch rows");
                }
                auto hidden_value = at::linear(batch_input, parameters[0], parameters[1]);
                hidden_value =
                    activation == 1 ? at::gelu(hidden_value, "tanh") : at::relu(hidden_value);
                auto output = at::linear(hidden_value, parameters[2], parameters[3]);
                auto scaled = at::mse_loss(output, batch_target) *
                              (static_cast<double>(batches[batch]) / total);
                if (zero_gate && batch == 0) {
                    scaled = scaled + parameters.back().sum() * (step < 2 ? 1.0 : 0.0);
                }
                if (!forward_only) {
                    scaled.backward();
                }
                if (capture) {
                    loss = loss + scaled.detach();
                    outputs.push_back(output.detach().reshape({-1}));
                    if (!forward_only) {
                        input_gradients.push_back(batch_input.grad());
                    }
                }
            }
            if (capture) {
                pack.put(loss);
            }
            if (forward_only) {
                if (capture) {
                    pack.put(at::cat(outputs, 0));
                }
                continue;
            }

            if (capture) {
                std::vector<at::Tensor> gradients;
                for (auto const& parameter : parameters) {
                    pack.put(flag(parameter.grad().defined(), header.dtype));
                }
                for (auto const& parameter : parameters) {
                    gradients.push_back(grad_or_zeros(parameter));
                }
                pack.put_all(gradients);
                pack.put(at::cat(outputs, 0));
                pack.put_all(input_gradients);
            }
            if (header.scope == kScopeForwardBackward) {
                optimizer->zero_grad();
                continue;
            }

            optimizer->step();
            if (capture) {
                put_mlp_state(pack, *optimizer, parameters, kind);
            }
            if (!(skip && step == 1)) {
                optimizer->zero_grad();
            }
        }

        for (auto const& parameter : parameters) {
            void const* volatile fence = parameter.data_ptr();
            (void)fence;
        }
        captured = capture;
    }

    std::vector<at::Tensor> publications() const override { return parameters; }

    at::Tensor observe() const override {
        if (!captured) {
            invalid("MLP observation requires captured invocation");
        }
        return pack.finish();
    }
};
