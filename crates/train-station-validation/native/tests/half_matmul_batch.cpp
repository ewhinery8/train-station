// Mirrors half_execution/batch_gradients.rs with LibTorch's actual matmul AD.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <ATen/ATen.h>
#include <torch/csrc/autograd/autograd.h>

namespace {

void batch_gradient(at::ScalarType dtype, bool reduce_left, bool singleton) {
    std::vector<double> batch_values(2 * 65 * 65);
    std::vector<double> seed_values(2 * 65 * 65);
    std::vector<double> shared_values(65 * 65);
    for (std::size_t index = 0; index < batch_values.size(); ++index) {
        batch_values[index] = index < 65 * 65 ? 1.125 : -1.0;
        seed_values[index] = index < 65 * 65 ? 1.125 : 1.25;
    }
    for (std::size_t index = 0; index < shared_values.size(); ++index) {
        shared_values[index] = (static_cast<double>(index % 13) - 6.0) * 0.125;
    }
    auto const options = at::TensorOptions().dtype(at::kDouble);
    auto batch =
        at::tensor(batch_values, options).reshape({2, 65, 65}).to(dtype).set_requires_grad(true);
    auto shared = at::tensor(shared_values, options).reshape({65, 65}).to(dtype);
    if (singleton) {
        shared = shared.unsqueeze(0);
    }
    shared.set_requires_grad(true);
    auto const seed = at::tensor(seed_values, options).reshape({2, 65, 65}).to(dtype);
    auto const output = reduce_left ? at::matmul(shared, batch) : at::matmul(batch, shared);
    auto const gradients = torch::autograd::grad({output}, {shared}, {seed});
    auto const gradient = gradients[0].to(at::kDouble).contiguous();

    // Dyadic operands and these short sums are exact in F64.
    double oracle = 0.0;
    double magnitude = 0.0;
    double prematurely_rounded = 0.0;
    for (std::size_t batch_index = 0; batch_index < 2; ++batch_index) {
        double partial = 0.0;
        for (std::size_t row = 0; row < 65; ++row) {
            double const product =
                (batch_index == 0 ? 1.125 : -1.0) * seed_values[batch_index * 65 * 65 + row * 65];
            partial += product;
            magnitude += std::abs(product);
        }
        oracle += partial;
        prematurely_rounded += at::scalar_tensor(partial, options).to(dtype).item<double>();
    }
    double const unit_f32 = std::ldexp(1.0, -24);
    double const gamma = 66.0 * unit_f32 / (1.0 - 66.0 * unit_f32);
    double const unit_half = std::ldexp(1.0, dtype == at::kHalf ? -11 : -8);
    double const underflow = std::ldexp(1.0, dtype == at::kHalf ? -25 : -134);
    double const bound = gamma * magnitude + unit_half * std::abs(oracle) + underflow;
    double const legacy = at::scalar_tensor(prematurely_rounded, options).to(dtype).item<double>();

    if (!(std::abs(legacy - oracle) > bound)) {
        throw std::runtime_error("half matmul fixture did not reject early batch rounding");
    }
    if (gradients[0].sizes() != shared.sizes() || gradients[0].scalar_type() != dtype ||
        gradients[0].device() != shared.device()) {
        throw std::runtime_error("half matmul gradient metadata mismatch");
    }
    auto const* values = gradient.const_data_ptr<double>();
    for (int64_t index = 0; index < gradient.numel(); ++index) {
        if (!(std::abs(values[index] - oracle) <= bound)) {
            throw std::runtime_error("half matmul batch gradient exceeded F64 oracle bound");
        }
    }
}

} // namespace

int main() {
    try {
        std::size_t checked = 0;
        for (auto const dtype : {at::kHalf, at::kBFloat16}) {
            for (bool const reduce_left : {false, true}) {
                for (bool const singleton : {false, true}) {
                    batch_gradient(dtype, reduce_left, singleton);
                    ++checked;
                }
            }
        }
        std::cout << checked << " half matmul batch-gradient native cases passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
