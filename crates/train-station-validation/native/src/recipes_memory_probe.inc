// Opcode 29: matched public numeric lifetimes, with no candidate-pool counter analogue.
class MemoryProbe {
public:
    explicit MemoryProbe(uint32_t case_index) : case_index_(case_index) {
        std::vector<int64_t> shape{16384};
        if (case_index == 0) { shape = {}; }
        if (case_index == 5) { shape = {65, 65}; }
        if (case_index == 6) { shape = {2, 65, 65}; }
        if (case_index == 13) { shape = {262144}; }
        if (case_index == 14) { shape = {524288}; }
        left_ = at::ones(shape, options());
        right_ = at::ones(shape, options());
        left_.set_requires_grad(case_index == 4 || case_index == 8 || case_index == 9);
    }

    void run() {
        switch (case_index_) {
        case 1:
            for (int64_t size : {0, 1, 17, 4097, 65536, 31}) {
                auto input = at::ones({size}, options());
                outputs_.push_back(input * input);
            }
            break;
        case 2: {
            auto value = left_;
            for (uint32_t index = 0; index < 128; ++index) { value = value * right_; }
            outputs_.push_back(value);
            break;
        }
        case 3:
            for (uint32_t index = 0; index < 16; ++index) { outputs_.push_back(left_ * right_); }
            break;
        case 4: {
            auto output = left_ * left_;
            output.sum().backward({}, true);
            outputs_.push_back(output);
            break;
        }
        case 5:
        case 6: {
            auto right = right_.transpose(-2, -1);
            for (uint32_t epoch = 0; epoch < 4; ++epoch) {
                if (epoch != 0) {
                    right = at::ones(left_.sizes(), options()).transpose(-2, -1);
                    retained_.push_back(right);
                }
                for (uint32_t repeat = 0; repeat < 2; ++repeat) {
                    outputs_ = {at::matmul(left_, right) + at::matmul(left_, right)};
                }
            }
            break;
        }
        case 7: {
            auto input = left_;
            auto worker = std::async(std::launch::async, [input]() { check(input * input, 1.); });
            worker.get();
            break;
        }
        case 8:
        case 9: {
            auto input = left_.detach();
            auto worker = std::async(std::launch::async, [input]() mutable {
                input = input.detach().clone().set_requires_grad(true);
                auto output = (input * input).sum();
                return torch::autograd::grad({output}, {input})[0];
            });
            auto gradient = worker.get();
            check(gradient, 2.);
            if (case_index_ == 8) { left_.mutable_grad() = gradient; }
            outputs_.push_back(left_);
            break;
        }
        case 10:
            for (uint32_t index = 0; index < 48; ++index) {
                outputs_.push_back(at::ones({65536}, options()));
            }
            break;
        case 11:
            for (uint32_t index = 0; index < 16; ++index) {
                auto input = at::ones({17}, options());
                check(input * input, 1.);
            }
            break;
        case 15: {
            bool rejected = false;
            try { auto invalid = left_ * at::ones({3}, options()); (void)invalid; }
            catch (c10::Error const&) { rejected = true; }
            if (!rejected) { throw std::runtime_error("memory invalid shape was accepted"); }
            outputs_ = {(left_ * right_) * right_};
            break;
        }
        default:
            outputs_ = {(left_ * right_) * right_};
        }
        verify();
    }

    void trim_boundary(bool live_trim) {
        // References retain the same public values; they have no pool-trim switch.
        if (live_trim && case_index_ == 4) {
            left_.mutable_grad() = at::Tensor();
            outputs_[0].sum().backward();
        }
        verify();
    }

    void observe(std::vector<double>& packet, uint32_t phase) const {
        double elements = 0.;
        double total = 0.;
        for (auto const& output : outputs_) {
            elements += output.numel();
            total += output.to(at::kDouble).sum().item<double>();
        }
        auto const gradient = left_.grad();
        packet.insert(packet.end(), {
            static_cast<double>(phase), static_cast<double>(outputs_.size()),
            elements, total, gradient.defined() ? static_cast<double>(gradient.numel()) : 0.,
            gradient.defined() ? gradient.to(at::kDouble).sum().item<double>() : 0.});
    }

    static at::TensorOptions options() {
        return at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    }

    static void check(at::Tensor const& value, double expected) {
        if (!(value == expected).all().item<bool>()) {
            throw std::runtime_error("memory numeric lifecycle differs from analytic oracle");
        }
    }

private:
    void verify() const {
        for (auto const& output : outputs_) {
            check(output, case_index_ == 5 || case_index_ == 6 ? 130. : 1.);
        }
        if (left_.grad().defined()) { check(left_.grad(), 2.); }
        if (case_index_ == 9 && left_.grad().defined()) {
            throw std::runtime_error("canceled gradient work published a gradient");
        }
    }

    uint32_t case_index_;
    at::Tensor left_;
    at::Tensor right_;
    std::vector<at::Tensor> outputs_;
    std::vector<at::Tensor> retained_;
};

at::Tensor memory_lifecycle_probe(std::vector<at::Tensor> const& inputs,
                                 std::vector<uint8_t> const& attributes) {
    require_inputs(inputs, 0, "memory lifecycle external inputs");
    if (attributes.size() != 28 || read_u32(attributes, 1) != 1 ||
        read_u32(attributes, 2) >= 16 || read_u32(attributes, 3) > 8 ||
        read_u32(attributes, 4) > 1 || read_u32(attributes, 5) > 1 ||
        (read_u32(attributes, 3) == 8 ? read_u32(attributes, 6) != 0 :
            read_u32(attributes, 6) < 1 || read_u32(attributes, 6) > 4)) {
        throw std::invalid_argument("memory lifecycle revision, case, policy or phases differ");
    }
    auto const case_index = read_u32(attributes, 2);
    bool const small = read_u32(attributes, 4) != 0;
    bool const trim = read_u32(attributes, 5) != 0;
    std::vector<double> packet;
    {
        MemoryProbe live(case_index);
        live.observe(packet, 0);
        live.run();
        live.observe(packet, 1);
        live.trim_boundary(trim);
        live.observe(packet, 2);
    }
    packet.insert(packet.end(), {3., 0., 0., 0., 0., 0.});
    uint32_t const count = small ? 4 : case_index == 10 ? 32768 : 1024;
    for (uint32_t index = 0; index < count; ++index) {
        auto input = at::ones({16}, MemoryProbe::options());
        MemoryProbe::check(input * input, 1.);
    }
    packet.insert(packet.end(), {4., static_cast<double>(count), 16. * count, 16. * count, 0., 0.});
    packet.insert(packet.end(), {5., 0., 0., 0., 0., 0.});
    {
        MemoryProbe regrown(case_index);
        regrown.run();
        regrown.observe(packet, 6);
    }
    packet.insert(packet.end(), {7., 0., 0., 0., 0., 0.});
    return at::from_blob(packet.data(), {static_cast<int64_t>(packet.size())},
                         at::TensorOptions().dtype(at::kDouble)).clone();
}
