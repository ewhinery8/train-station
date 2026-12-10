// The same fixture as cross_entropy/tests/weight_tests.rs, using LibTorch's actual AD.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <c10/core/GradMode.h>
#include <torch/csrc/autograd/autograd.h>

namespace {

constexpr std::array<double, 12> LOGITS{1.0, -2.0, 0.5,  3.0, -0.5, 2.0,
                                        4.0, 1.0,  -3.0, 2.0, 0.0,  -1.0};
constexpr std::array<double, 12> PROBABILITIES{0.125, 0.25, 0.375, 0.25, 0.0,  0.0,
                                               1.0,   0.0,  0.25,  0.25, 0.25, 0.25};
constexpr std::array<double, 4> WEIGHTS{0.5, 2.0, 1.0, 0.25};

void compare(at::Tensor const& actual, std::vector<double> const& expected, double tolerance) {
    auto const values = actual.to(at::kDouble).contiguous();
    auto const* data = values.const_data_ptr<double>();

    if (static_cast<std::size_t>(values.numel()) != expected.size()) {
        throw std::runtime_error("cross_entropy gradient size");
    }
    for (std::size_t index = 0; index < expected.size(); ++index) {
        double const bound = tolerance * (1.0 + std::abs(expected[index]));

        if (!(std::abs(data[index] - expected[index]) <= bound)) {
            throw std::runtime_error("cross_entropy probability gradient mismatch");
        }
    }
}

void probability_gradients(at::ScalarType dtype, int64_t reduction, double smoothing) {
    auto const options = at::TensorOptions().dtype(at::kDouble);
    auto source = at::tensor(std::vector<double>(LOGITS.begin(), LOGITS.end()), options)
                      .reshape({3, 4})
                      .to(dtype)
                      .set_requires_grad(true);
    auto target =
        at::tensor(std::vector<double>(PROBABILITIES.begin(), PROBABILITIES.end()), options)
            .reshape({3, 4})
            .to(dtype)
            .set_requires_grad(true);
    auto weight = at::tensor(std::vector<double>(WEIGHTS.begin(), WEIGHTS.end()), options)
                      .to(dtype)
                      .set_requires_grad(true);
    auto const loss = at::cross_entropy_loss(source, target, weight, reduction, -100, smoothing);
    auto const seed = reduction == 0 ? at::tensor({0.5, -0.75, 1.25}, options).to(dtype)
                                     : at::scalar_tensor(-0.75, options).to(dtype);
    auto const gradients = torch::autograd::grad({loss}, {source, target, weight}, {seed});

    std::vector<double> logits_gradient(12);
    std::vector<double> target_gradient(12);
    std::vector<double> weight_gradient(4);
    for (std::size_t row = 0; row < 3; ++row) {
        double maximum = LOGITS[row * 4];
        for (std::size_t class_index = 1; class_index < 4; ++class_index) {
            maximum = std::max(maximum, LOGITS[row * 4 + class_index]);
        }
        double total = 0.0;
        double weighted_target = 0.0;
        for (std::size_t class_index = 0; class_index < 4; ++class_index) {
            total += std::exp(LOGITS[row * 4 + class_index] - maximum);
            weighted_target +=
                WEIGHTS[class_index] *
                (PROBABILITIES[row * 4 + class_index] * (1.0 - smoothing) + smoothing / 4.0);
        }
        double const row_seed = reduction == 0 ? std::array{0.5, -0.75, 1.25}[row] : -0.75;
        double const scale = reduction == 1 ? row_seed / 3.0 : row_seed;
        for (std::size_t class_index = 0; class_index < 4; ++class_index) {
            auto const index = row * 4 + class_index;
            double const logged = LOGITS[index] - maximum - std::log(total);
            double const smoothed = PROBABILITIES[index] * (1.0 - smoothing) + smoothing / 4.0;
            logits_gradient[index] =
                scale * (std::exp(logged) * weighted_target - smoothed * WEIGHTS[class_index]);
            target_gradient[index] = -scale * logged * WEIGHTS[class_index] * (1.0 - smoothing);
            weight_gradient[class_index] -= scale * logged * smoothed;
        }
    }
    double const tolerance = dtype == at::kDouble     ? 1e-12
                             : dtype == at::kBFloat16 ? 0.016
                             : dtype == at::kHalf     ? 1e-2
                                                      : 2e-5;
    compare(gradients[0], logits_gradient, tolerance);
    compare(gradients[1], target_gradient, tolerance);
    compare(gradients[2], weight_gradient, tolerance);
}

void index_weight_is_refused(double smoothing) {
    auto const source = at::zeros({3, 4});
    auto const target = at::tensor({0, 1, 2}, at::TensorOptions().dtype(at::kLong));
    auto weight = at::ones({4}).set_requires_grad(true);
    try {
        at::cross_entropy_loss(source, target, weight, 1, -100, smoothing);
    } catch (c10::Error const& error) {
        std::string const message = error.what();
        if (message.find("not differentiable") != std::string::npos &&
            message.find("weight") != std::string::npos) {
            c10::NoGradGuard no_grad;
            auto const loss = at::cross_entropy_loss(source, target, weight, 1, -100, smoothing);

            if (loss.requires_grad() || !std::isfinite(loss.item<double>())) {
                throw std::runtime_error("index-target cross entropy failed under no_grad");
            }
            return;
        }
        throw;
    }
    throw std::runtime_error("index-target cross entropy accepted a tracked weight");
}

} // namespace

int main() {
    try {
        std::size_t checked = 0;
        for (auto const dtype : {at::kFloat, at::kDouble, at::kHalf, at::kBFloat16}) {
            for (int64_t const reduction : {0, 1, 2}) {
                for (double const smoothing : {0.0, 0.3, 1.0}) {
                    probability_gradients(dtype, reduction, smoothing);
                    ++checked;
                }
            }
        }
        for (double const smoothing : {0.0, 0.3, 1.0}) {
            index_weight_is_refused(smoothing);
            ++checked;
        }
        std::cout << checked << " cross-entropy native cases passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
