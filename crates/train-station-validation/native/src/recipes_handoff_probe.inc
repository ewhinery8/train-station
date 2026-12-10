// Opcode 30: one live owned batch, with release acknowledgement before the next import.
at::Tensor handoff_lifecycle_probe(std::vector<at::Tensor> const& inputs,
                                  std::vector<uint8_t> const& attributes) {
    require_inputs(inputs, 1, "handoff immutable host source");
    if (attributes.size() != 20 || read_u32(attributes, 1) != 1) {
        throw std::invalid_argument("handoff revision or fields differ");
    }
    int64_t const count = read_u32(attributes, 2);
    uint32_t const repetitions = read_u32(attributes, 3);
    uint32_t const workers = read_u32(attributes, 4);
    auto const& input = inputs[0];
    if ((count != 17 && count != 9625000 && count != 38500000) ||
        (repetitions != 1 && repetitions != 2) || (workers != 1 && workers != 4) ||
        input.scalar_type() != at::kFloat || !input.device().is_cpu() ||
        input.dim() != 1 || input.size(0) != count || !input.is_contiguous()) {
        throw std::invalid_argument("handoff source, count or lifecycle control differs");
    }
    double expected = 0.;
    double scale = 0.;
    auto const* raw = input.const_data_ptr<float>();
    for (int64_t index = 0; index < count; ++index) {
        expected += raw[index];
        scale += std::abs(static_cast<double>(raw[index]));
    }
    std::mutex mutex;
    std::condition_variable changed;
    at::Tensor slot;
    bool ready = false;
    bool acknowledged = true;
    bool canceled = false;
    std::exception_ptr failure;
    std::thread producer([&]() {
        try {
            for (uint32_t ordinal = 0; ordinal < repetitions; ++ordinal) {
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&]() { return canceled || acknowledged; });
                    if (canceled) { return; }
                    acknowledged = false;
                }
                at::Tensor owned;
                {
                    std::vector<float> source(raw, raw + count);
                    owned = at::from_blob(source.data(), {count}, input.options()).clone();
                    std::fill(source.begin(), source.end(), std::numeric_limits<float>::quiet_NaN());
                }
                {
                    std::lock_guard lock(mutex);
                    slot = std::move(owned);
                    ready = true;
                }
                changed.notify_one();
            }
            std::unique_lock lock(mutex);
            changed.wait(lock, [&]() { return canceled || acknowledged; });
        } catch (...) {
            { std::lock_guard lock(mutex); failure = std::current_exception(); }
            changed.notify_one();
        }
    });
    std::vector<double> packet;
    try {
        for (uint32_t ordinal = 0; ordinal < repetitions; ++ordinal) {
            at::Tensor owned;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&]() { return ready || failure; });
                if (failure) { std::rethrow_exception(failure); }
                owned = std::move(slot);
                ready = false;
            }
            auto output = owned.sum();
            double const value = output.item<float>();
            double const tolerance = 8. * std::numeric_limits<float>::epsilon() * std::max(scale, 1.);
            if (std::abs(value - expected) > tolerance) {
                throw std::runtime_error("handoff Sum differs from host-byte oracle");
            }
            output = at::Tensor();
            owned = at::Tensor();
            { std::lock_guard lock(mutex); acknowledged = true; }
            changed.notify_one();
            packet.insert(packet.end(), {
                static_cast<double>(ordinal), static_cast<double>(count), value, 1.});
        }
    } catch (...) {
        { std::lock_guard lock(mutex); canceled = true; }
        changed.notify_one();
        producer.join();
        throw;
    }
    producer.join();
    return at::from_blob(packet.data(), {static_cast<int64_t>(packet.size())},
                         at::TensorOptions().dtype(at::kDouble)).clone();
}
