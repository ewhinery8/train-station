// Functional requests retain their prepared parent, selected views and seeds.

class PreparedFunctional final : public StatefulRecipe {
  public:
    PreparedFunctional(std::vector<at::Tensor> const& inputs,
                       std::vector<uint8_t> const& attributes) {
        if (attributes.size() != 16 || read_u32(attributes, 0) != 36 ||
            read_u32(attributes, 1) != 1 || read_u32(attributes, 2) > 1 ||
            (read_u32(attributes, 3) != 1 && read_u32(attributes, 3) != 8 &&
             read_u32(attributes, 3) != 64) ||
            inputs.size() != 1) {
            throw std::invalid_argument(
                "functional-item-vjp requires revision1, scalar/slab, K=1,8,64 and one parent");
        }
        auto const& input = inputs[0];
        if (input.sizes() != at::IntArrayRef{512, 512} || input.scalar_type() != at::kFloat ||
            !input.device().is_cpu() || !input.is_contiguous() || input.storage_offset() != 0 ||
            input.requires_grad()) {
            throw std::invalid_argument(
                "functional-item-vjp requires packed F32 CPU parent[512,512]");
        }
        auto const* values = input.const_data_ptr<float>();
        for (int64_t index = 0; index < input.numel(); ++index) {
            uint32_t bits;
            std::memcpy(&bits, values + index, sizeof(bits));
            if (bits != 0) {
                throw std::invalid_argument("functional-item-vjp requires a positive-zero parent");
            }
        }
        at::AutoGradMode record(true);
        parent_ = input.detach().set_requires_grad(true);
        slabs_ = read_u32(attributes, 2) != 0;
        auto const count = read_u32(attributes, 3);
        for (uint32_t index = 0; index < count; ++index) {
            int64_t const position = static_cast<int64_t>(index) * 4093;
            auto item = slabs_ ? parent_.select(1, static_cast<int64_t>(index) * 7)
                               : parent_.select(0, position / 512).select(0, position % 512);
            seeds_.push_back(
                at::full(item.sizes(), static_cast<float>(index + 2), input.options()));
            items_.push_back(std::move(item));
        }
    }

    void reset() override {
        gradient_ = at::Tensor();
        packet_ = at::Tensor();
    }

    void invoke(bool capture) override {
        auto gradients = torch::autograd::grad(items_, {parent_}, seeds_, true, false, false);
        gradient_ = std::move(gradients.at(0));
        if (!capture) {
            return;
        }
        bool untouched = !parent_.mutable_grad().defined();
        for (auto& item : items_) {
            untouched = untouched && !item.mutable_grad().defined();
        }
        if (!untouched) {
            throw std::invalid_argument("functional-item-vjp changed an implicit gradient slot");
        }
        std::vector<int64_t> packet{
            1, slabs_ ? 1 : 0, static_cast<int64_t>(items_.size()), 512, 512, 0, 0};
        auto const* values = gradient_.const_data_ptr<float>();
        packet.reserve(7 + static_cast<size_t>(gradient_.numel()));
        for (int64_t index = 0; index < gradient_.numel(); ++index) {
            uint32_t bits;
            std::memcpy(&bits, values + index, sizeof(bits));
            packet.push_back(bits);
        }
        packet_ = at::tensor(packet, at::TensorOptions().dtype(at::kLong));
    }

    at::Tensor observe() const override {
        if (!packet_.defined()) {
            throw std::invalid_argument("functional-item-vjp capture absent");
        }
        return packet_;
    }

    std::vector<at::Tensor> publications() const override {
        std::vector<at::Tensor> result;
        result.push_back(std::exchange(gradient_, at::Tensor()));
        return result;
    }

  private:
    at::Tensor parent_;
    std::vector<at::Tensor> items_;
    std::vector<at::Tensor> seeds_;
    bool slabs_;
    mutable at::Tensor gradient_;
    at::Tensor packet_;
};
