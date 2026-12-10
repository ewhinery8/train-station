// Whole-workload recipe of graph probe opcode 19.
//
// Composes each workload kind from ATen operations and torch::optim. It reads only the data
// tensors and scalar words of the wire; it never interprets the candidate's program. The
// same code runs in F64 (the "shadow" the tolerances are scaled against) by converting the
// float inputs, so the shadow is LibTorch's own double-precision answer, not an independent
// oracle. This file holds the dispatch and the MLP and class-loss kinds; the other kinds are
// in recipes_workload_{conv,norm,attention}.cpp.
#include "stateful.hpp"
#include "workload_common.hpp"

#include <memory>

using namespace workload;

namespace {

constexpr int64_t kUnusedLength = 3;

void put_mlp_state(Pack& pack, torch::optim::Optimizer& optimizer,
                   std::vector<at::Tensor> const& parameters, uint32_t kind) {
    bool const rmsprop = kind == kOptimizerRmsProp;
    bool const adagrad = kind == kOptimizerAdagrad;
    bool const optional_average =
        !adagrad &&
        (rmsprop ? static_cast<torch::optim::RMSpropOptions&>(optimizer.defaults()).centered()
                 : static_cast<torch::optim::AdamWOptions&>(optimizer.defaults()).amsgrad());
    bool const has_momentum =
        rmsprop && static_cast<torch::optim::RMSpropOptions&>(optimizer.defaults()).momentum() > 0;
    std::vector<at::Tensor> first, second, maximum, counts;
    for (auto const& parameter : parameters) {
        auto* state = state_of(optimizer, parameter);
        int64_t count = 0;
        if (adagrad) {
            auto* adagrad_state = static_cast<torch::optim::AdagradParamState*>(state);
            first.push_back(adagrad_state->sum());
            count = adagrad_state->step();
        } else if (rmsprop) {
            auto* rms_state = static_cast<torch::optim::RMSpropParamState*>(state);
            first.push_back(rms_state ? rms_state->square_avg() : at::zeros_like(parameter));
            if (optional_average) {
                second.push_back(rms_state ? rms_state->grad_avg() : at::zeros_like(parameter));
            }
            if (has_momentum) {
                maximum.push_back(rms_state ? rms_state->momentum_buffer()
                                            : at::zeros_like(parameter));
            }
            count = rms_state ? rms_state->step() : 0;
        } else {
            auto* adam_state = static_cast<torch::optim::AdamWParamState*>(state);
            first.push_back(adam_state ? adam_state->exp_avg() : at::zeros_like(parameter));
            second.push_back(adam_state ? adam_state->exp_avg_sq() : at::zeros_like(parameter));
            if (optional_average) {
                maximum.push_back(adam_state ? adam_state->max_exp_avg_sq()
                                             : at::zeros_like(parameter));
            }
            count = adam_state ? adam_state->step() : 0;
        }
        counts.push_back(
            at::full({1}, static_cast<double>(count), at::TensorOptions().dtype(pack.dtype)));
    }
    pack.put_all(parameters);
    pack.put_all(first);
    pack.put_all(second);
    pack.put_all(maximum);
    pack.put_all(counts);
}

#include "prepared_mlp.inc"

at::Tensor run_mlp(std::vector<at::Tensor> const& inputs, Words& words, Header const& header,
                   uint32_t kind, bool scheduled_batches) {
    bool const rmsprop = kind == kOptimizerRmsProp;
    bool const adagrad = kind == kOptimizerAdagrad;
    int64_t const input_features = words.count(), hidden = words.count(),
                  output_features = words.count();
    uint32_t const activation = words.word();
    int64_t const first_rows = words.count(), second_rows = words.count();
    double const learning_rate = words.real(), beta1 = words.real(), beta2 = words.real();
    double const epsilon = words.real(), decay = words.real();
    bool const amsgrad = (header.flags & kAmsgrad) != 0;
    bool const skip = (header.flags & kSkipZeroGrad) != 0;
    bool const unused = (header.flags & kUnusedParameter) != 0;
    bool const zero_gate = (header.flags & kZeroGate) != 0;
    bool const forward_only = header.scope == kScopeForward;
    bool const stops_before_update = header.scope != 0;
    std::vector<int64_t> update_batches;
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
        (!adagrad && (header.flags & kAdagradClockOffset) != 0) || (stops_before_update && skip)) {
        invalid("malformed MLP workload attributes");
    }
    std::vector<int64_t> batches{first_rows};
    if (second_rows != 0) {
        batches.push_back(second_rows);
    }
    int64_t total = 0;
    for (auto rows : batches) {
        total += rows;
    }
    size_t const parameter_count = 4 + static_cast<size_t>(unused) + static_cast<size_t>(zero_gate);
    size_t const per_step = scheduled_batches ? 2 : 2 * batches.size();
    if (inputs.size() != parameter_count + static_cast<size_t>(header.steps) * per_step) {
        invalid("MLP workload input count");
    }
    std::vector<at::Tensor> parameters;
    for (size_t index = 0; index < parameter_count; ++index) {
        parameters.push_back(leaf(inputs[index], header.dtype));
    }
    using torch::optim::AdamW;
    using torch::optim::AdamWOptions;
    // Coefficient slots encode RMSProp alpha/momentum or Adagrad decay/initial accumulator.
    std::unique_ptr<torch::optim::Optimizer> optimizer;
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
        optimizer = std::make_unique<AdamW>(parameters, AdamWOptions(learning_rate)
                                                            .betas(std::make_tuple(beta1, beta2))
                                                            .eps(epsilon)
                                                            .weight_decay(decay)
                                                            .amsgrad(amsgrad));
    }
    if ((header.flags & kAdagradClockOffset) != 0) {
        for (auto const& parameter : parameters) {
            auto* state =
                static_cast<torch::optim::AdagradParamState*>(state_of(*optimizer, parameter));
            state->step(1);
        }
    }
    Pack pack{header.dtype, {}};
    for (int64_t step = 0; step < header.steps; ++step) {
        if (scheduled_batches) {
            batches = {update_batches[static_cast<size_t>(step)]};
            total = batches[0];
        }
        size_t cursor = parameter_count + static_cast<size_t>(step) * per_step;
        at::Tensor loss = at::zeros({}, at::TensorOptions().dtype(header.dtype));
        std::vector<at::Tensor> outputs, input_gradients;
        for (size_t batch = 0; batch < batches.size(); ++batch) {
            auto batch_input = leaf(inputs[cursor + 2 * batch], header.dtype);
            auto batch_target = inputs[cursor + 2 * batch + 1].to(header.dtype);
            if (batch_input.size(0) != batches[batch] || batch_target.size(0) != batches[batch]) {
                invalid("MLP workload batch rows");
            }
            auto hidden_value = at::linear(batch_input, parameters[0], parameters[1]);
            hidden_value =
                activation == 1 ? at::gelu(hidden_value, "tanh") : at::relu(hidden_value);
            auto output = at::linear(hidden_value, parameters[2], parameters[3]);
            auto scaled =
                at::mse_loss(output, batch_target) * (static_cast<double>(batches[batch]) / total);
            if (zero_gate && batch == 0) {
                scaled = scaled + parameters.back().sum() * (step < 2 ? 1.0 : 0.0);
            }
            if (!forward_only) {
                scaled.backward();
            }
            loss = loss + scaled.detach();
            outputs.push_back(output.detach().reshape({-1}));
            if (!forward_only) {
                input_gradients.push_back(batch_input.grad());
            }
        }
        pack.put(loss);
        if (forward_only) {
            pack.put(at::cat(outputs, 0));
            continue;
        }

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
        if (header.scope == kScopeForwardBackward) {
            optimizer->zero_grad();
            continue;
        }

        optimizer->step();
        put_mlp_state(pack, *optimizer, parameters, kind);
        if (!(skip && step == 1)) {
            optimizer->zero_grad();
        }
    }
    return pack.finish();
}

WorkloadTask prepare_class_loss(std::vector<at::Tensor> const& inputs, Words words, Header header) {
    int64_t const batch = words.count(), classes = words.count();
    int64_t const ignore = static_cast<int32_t>(words.word());
    double const smoothing = words.real(), learning_rate = words.real(), momentum = words.real();
    bool const weighted = (header.flags & kClassWeights) != 0;
    bool const nesterov = (header.flags & kNesterov) != 0;
    int64_t const ignore_index = (header.flags & kIgnoreIndex) != 0 ? ignore : -100;
    if (!words.exhausted() || (header.flags & ~(kNesterov | kClassWeights | kIgnoreIndex)) != 0 ||
        batch == 0 || classes == 0) {
        invalid("malformed class-loss workload attributes");
    }
    size_t const first_label = weighted ? 2 : 1;
    if (inputs.size() != first_label + static_cast<size_t>(header.steps)) {
        invalid("class-loss workload input count");
    }
    auto logits = leaf(inputs[0], header.dtype);
    std::optional<at::Tensor> weights;
    if (weighted) {
        weights = inputs[1].to(header.dtype);
    }
    using torch::optim::SGD;
    using torch::optim::SGDOptions;
    using torch::optim::SGDParamState;
    std::vector<at::Tensor> parameters{logits};
    SGD optimizer(parameters, SGDOptions(learning_rate).momentum(momentum).nesterov(nesterov));
    bool const capture = co_yield parameters;
    Pack pack{header.dtype, {}, capture};
    for (int64_t step = 0; step < header.steps; ++step) {
        auto const& labels = inputs[first_label + static_cast<size_t>(step)];
        auto loss = at::cross_entropy_loss(logits, labels, weights, at::Reduction::Mean,
                                           ignore_index, smoothing);
        auto per_sample = at::cross_entropy_loss(logits.detach(), labels, weights,
                                                 at::Reduction::None, ignore_index, smoothing);
        loss.backward();
        pack.put(loss);
        pack.put(flag(logits.grad().defined(), header.dtype));
        pack.put(grad_or_zeros(logits));
        pack.put(per_sample);
        optimizer.step();
        auto* state = static_cast<SGDParamState*>(state_of(optimizer, logits));
        pack.put(logits);
        pack.put(state ? state->momentum_buffer() : at::zeros_like(logits));
        optimizer.zero_grad();
    }
    co_yield WorkloadTask::Completed{pack.finish()};
    co_return at::Tensor{};
}

} // namespace

at::Tensor run_workload_recipe(std::vector<at::Tensor> const& inputs,
                               std::vector<uint8_t> const& attributes) {
    Words words{attributes};
    if (words.word() != kOpcode) {
        invalid("not a workload opcode");
    }
    if (words.word() != kAbi) {
        invalid("workload wire revision differs from this build");
    }
    uint32_t const kind = words.word();
    if (kind == kKindPing) {
        if (!words.exhausted()) {
            invalid("ping carries no further words");
        }
        return at::full({1}, static_cast<double>(kAbi), at::TensorOptions().dtype(at::kFloat));
    }
    Header header{};
    header.steps = words.count();
    uint32_t const precision = words.word();
    uint32_t const optimizer = words.word();
    uint32_t const all_flags = words.word();
    header.flags = all_flags & ~kScopeFlags;
    header.scope = all_flags & kScopeFlags;
    if (precision > 1 || header.steps < 3 || (header.flags & ~kKnownFlags) != 0 ||
        header.scope == kScopeFlags) {
        invalid("workload needs a known precision, flags, one scope and at least three updates");
    }
    if (header.scope != 0 && kind != kKindMlp && kind != kKindMlpBatchSchedule) {
        invalid("only the MLP workload has a shorter timing scope");
    }
    header.dtype = precision == 1 ? at::kDouble : at::kFloat;
    at::AutoGradMode enable_grad(true);
    if (kind == kKindLstm && optimizer == kOptimizerSgd) {
        auto prepared = prepare_lstm(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindGru && optimizer == kOptimizerSgd) {
        auto prepared = prepare_gru(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindRnn && optimizer == kOptimizerSgd) {
        auto prepared = prepare_rnn(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindGroupNorm && optimizer == kOptimizerSgd) {
        auto prepared = prepare_group_norm(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindKl && optimizer == kOptimizerSgd) {
        auto prepared = prepare_kl(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindBce && optimizer == kOptimizerSgd) {
        auto prepared = prepare_bce(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindEmbedding && optimizer == kOptimizerSgd) {
        auto prepared = prepare_embedding(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindRegression && optimizer == kOptimizerSgd) {
        auto prepared = prepare_regression(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if ((kind == kKindMlp || kind == kKindMlpBatchSchedule) &&
        (optimizer == kOptimizerAdamW || optimizer == kOptimizerRmsProp ||
         optimizer == kOptimizerAdagrad)) {
        return run_mlp(inputs, words, header, optimizer, kind == kKindMlpBatchSchedule);
    }
    if (kind == kKindClassLoss && optimizer == kOptimizerSgd) {
        auto prepared = prepare_class_loss(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindCnn && optimizer == kOptimizerSgd) {
        auto prepared = prepare_cnn(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindNorm && optimizer == kOptimizerSgd) {
        auto prepared = prepare_norm(inputs, words, header);
        prepared.invoke(true);
        return prepared.observe();
    }
    if (kind == kKindTransformer && (optimizer == kOptimizerAdam || optimizer == kOptimizerAdamW)) {
        auto prepared = prepare_transformer(inputs, words, header, optimizer);
        prepared.invoke(true);
        return prepared.observe();
    }
    invalid("unknown workload kind or optimizer for it");
}

std::unique_ptr<StatefulRecipe> prepare_mlp(std::vector<at::Tensor> const& inputs,
                                            std::vector<uint8_t> const& attributes) {
    Words words{attributes};
    if (words.word() != kOpcode || words.word() != kAbi) {
        invalid("prepared MLP wire revision");
    }
    auto const kind = words.word();
    if (kind != kKindMlp && kind != kKindMlpBatchSchedule) {
        invalid("prepared workload is not an MLP");
    }
    Header header{};
    header.steps = words.count();
    auto const precision = words.word();
    auto const optimizer = words.word();
    auto const flags = words.word();
    header.flags = flags & ~kScopeFlags;
    header.scope = flags & kScopeFlags;
    if (precision > 1 || header.steps < 3 || header.scope == kScopeFlags ||
        (optimizer != kOptimizerAdamW && optimizer != kOptimizerRmsProp &&
         optimizer != kOptimizerAdagrad)) {
        invalid("prepared MLP precision, steps, scope or optimizer");
    }
    header.dtype = precision == 1 ? at::kDouble : at::kFloat;
    return std::make_unique<PreparedMlp>(inputs, words, header, optimizer,
                                         kind == kKindMlpBatchSchedule);
}

namespace {

class PreparedWorkload final : public StatefulRecipe {
  public:
    PreparedWorkload(std::vector<at::Tensor> const& inputs, std::vector<uint8_t> const& attributes)
        : inputs_(inputs) {
        Words words{attributes};
        if (words.word() != kOpcode || words.word() != kAbi) {
            invalid("prepared workload wire revision");
        }
        auto const kind = words.word();
        Header header{};
        header.steps = words.count();
        auto const precision = words.word();
        auto const optimizer = words.word();
        header.flags = words.word();
        if (precision > 1 || header.steps < 3 || (header.flags & ~kKnownFlags) != 0 ||
            kind < kKindClassLoss || kind > kKindLstm ||
            (kind == kKindTransformer ? optimizer != kOptimizerAdam && optimizer != kOptimizerAdamW
                                      : optimizer != kOptimizerSgd)) {
            invalid("prepared non-MLP precision, steps, flags, kind or optimizer");
        }
        header.dtype = precision == 1 ? at::kDouble : at::kFloat;
        switch (kind) {
        case kKindClassLoss:
            task_.emplace(prepare_class_loss(inputs_, words, header));
            break;
        case kKindCnn:
            task_.emplace(prepare_cnn(inputs_, words, header));
            break;
        case kKindNorm:
            task_.emplace(prepare_norm(inputs_, words, header));
            break;
        case kKindTransformer:
            task_.emplace(prepare_transformer(inputs_, words, header, optimizer));
            break;
        case kKindRegression:
            task_.emplace(prepare_regression(inputs_, words, header));
            break;
        case kKindBce:
            task_.emplace(prepare_bce(inputs_, words, header));
            break;
        case kKindKl:
            task_.emplace(prepare_kl(inputs_, words, header));
            break;
        case kKindEmbedding:
            task_.emplace(prepare_embedding(inputs_, words, header));
            break;
        case kKindGroupNorm:
            task_.emplace(prepare_group_norm(inputs_, words, header));
            break;
        case kKindRnn:
            task_.emplace(prepare_rnn(inputs_, words, header));
            break;
        case kKindGru:
            task_.emplace(prepare_gru(inputs_, words, header));
            break;
        case kKindLstm:
            task_.emplace(prepare_lstm(inputs_, words, header));
            break;
        default:
            invalid("unknown prepared workload kind");
        }
        task_->check_prepared();
    }

    void invoke(bool capture) override {
        at::AutoGradMode enable_grad(true);
        task_->invoke(capture);
    }
    at::Tensor observe() const override { return task_->observe(); }
    std::vector<at::Tensor> publications() const override { return task_->publications(); }

  private:
    // Destroy the suspended frame before the operands it borrows.
    std::vector<at::Tensor> inputs_;
    std::optional<WorkloadTask> task_;
};

} // namespace

std::unique_ptr<StatefulRecipe> prepare_workload(std::vector<at::Tensor> const& inputs,
                                                 std::vector<uint8_t> const& attributes) {
    return std::make_unique<PreparedWorkload>(inputs, attributes);
}
