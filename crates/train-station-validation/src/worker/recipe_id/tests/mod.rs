use super::RecipeId;

#[test]
fn selection_recipes_round_trip_by_tag_and_contract() {
    for (recipe, tag, name) in [
        (RecipeId::LayerNorm, 116, "layer_norm"),
        (RecipeId::LayerNorm, 116, "layer_norm_primitives"),
        (RecipeId::RmsNorm, 117, "rms_norm"),
        (RecipeId::RmsNorm, 117, "rms_norm_primitives"),
        (RecipeId::CrossEntropy, 118, "cross_entropy"),
        (RecipeId::CrossEntropy, 118, "cross_entropy_f64"),
        (RecipeId::CrossEntropy, 118, "cross_entropy_primitives"),
        (RecipeId::Attention, 119, "scaled_dot_product_attention"),
        (
            RecipeId::Attention,
            119,
            "scaled_dot_product_attention_primitives",
        ),
        (RecipeId::Gather, 91, "gather"),
        (RecipeId::IndexSelect, 92, "index_select"),
        (RecipeId::Select, 86, "iter_axis"),
        (RecipeId::MaskedSelect, 93, "masked_select"),
        (RecipeId::MaskedFill, 94, "masked_fill"),
        (RecipeId::Scatter, 95, "scatter"),
        (RecipeId::ScatterAdd, 96, "scatter_add"),
        (RecipeId::MaskedScatter, 97, "masked_scatter"),
        (RecipeId::CastToF64, 98, "cast_f32_to_f64"),
        (RecipeId::CastToF32, 99, "cast_f64_to_f32"),
        (RecipeId::Add, 1, "add_f64"),
        (RecipeId::Matmul, 6, "matmul_f64"),
        (RecipeId::Bmm, 60, "bmm_f64"),
        (RecipeId::Linear, 61, "linear_f64"),
        (RecipeId::LayerNorm, 116, "layer_norm_f64"),
        (RecipeId::RmsNorm, 117, "rms_norm_f64"),
        (RecipeId::DivTrunc, 100, "div_trunc"),
        (RecipeId::BitwiseAnd, 101, "bitwise_and"),
        (RecipeId::BitwiseOr, 102, "bitwise_or"),
        (RecipeId::BitwiseXor, 103, "bitwise_xor"),
        (RecipeId::BitwiseNot, 104, "bitwise_not"),
        (RecipeId::ShiftLeft, 105, "shift_left"),
        (RecipeId::ShiftRight, 106, "shift_right"),
        (RecipeId::Cast, 107, "cast"),
        (RecipeId::Copy, 7, "contiguous_host"),
        (RecipeId::Add, 1, "add_int"),
        (RecipeId::Lt, 12, "lt_int"),
        (RecipeId::IsFinite, 81, "isfinite_int"),
        (RecipeId::Div, 9, "div_int"),
        (RecipeId::Fmod, 21, "fmod_int"),
        (RecipeId::DivTrunc, 100, "div_trunc_int"),
        (RecipeId::Remainder, 120, "remainder"),
        (RecipeId::DivFloor, 121, "div_floor"),
        (RecipeId::ShiftRight, 106, "shift_right_int"),
    ] {
        assert_eq!(recipe.as_u32(), tag);
        assert_eq!(RecipeId::from_u32(tag), Some(recipe));
        assert_eq!(RecipeId::from_contract(name, "1.0.0"), Some(recipe));
        assert_eq!(RecipeId::from_contract(name, "2.0.0"), None);
    }

    assert_eq!(
        RecipeId::from_contract("arange", "typed-1.0.0"),
        Some(RecipeId::Arange)
    );
    assert_eq!(RecipeId::from_contract("linspace", "typed-1.0.0"), None);

    for (name, recipe, tag) in [
        ("ones", RecipeId::Ones, 122),
        ("full", RecipeId::Full, 123),
        ("fill", RecipeId::Fill, 8),
    ] {
        assert_eq!(RecipeId::from_contract(name, "typed-1.0.0"), Some(recipe));
        assert_eq!(RecipeId::from_u32(tag), Some(recipe));
        assert_eq!(recipe.as_u32(), tag);
    }

    for (name, recipe, tag) in [
        ("empty", RecipeId::Empty, 124),
        ("empty_like", RecipeId::EmptyLike, 125),
        ("zeros_like", RecipeId::ZerosLike, 126),
        ("ones_like", RecipeId::OnesLike, 127),
        ("full_like", RecipeId::FullLike, 128),
    ] {
        assert_eq!(
            RecipeId::from_contract(name, "allocation-1.0.0"),
            Some(recipe)
        );
        assert_eq!(RecipeId::from_u32(tag), Some(recipe));
        assert_eq!(recipe.as_u32(), tag);
    }

    for (name, recipe, tag) in [
        ("min_dim", RecipeId::MinDim, 129),
        ("max_dim", RecipeId::MaxDim, 130),
        ("min_all", RecipeId::MinAll, 131),
        ("max_all", RecipeId::MaxAll, 132),
    ] {
        assert_eq!(RecipeId::from_contract(name, "1.0.0"), Some(recipe));
        assert_eq!(RecipeId::from_u32(tag), Some(recipe));
        assert_eq!(recipe.as_u32(), tag);
    }

    for (name, recipe) in [
        ("min_int", RecipeId::Min),
        ("max_int", RecipeId::Max),
        ("argmin_int", RecipeId::ArgMin),
        ("argmax_int", RecipeId::ArgMax),
        ("cumsum_int", RecipeId::CumSum),
        ("cumprod_int", RecipeId::CumProd),
        ("matmul_int", RecipeId::Matmul),
        ("bmm_int", RecipeId::Bmm),
        ("linear_int", RecipeId::Linear),
    ] {
        assert_eq!(RecipeId::from_contract(name, "1.0.0"), Some(recipe));
    }

    assert_eq!(
        RecipeId::from_contract("addcmul", "1.0.0"),
        Some(RecipeId::Addcmul)
    );
    assert_eq!(RecipeId::from_u32(133), Some(RecipeId::Addcmul));
    assert_eq!(RecipeId::Addcmul.as_u32(), 133);
    assert_eq!(
        RecipeId::from_contract("lerp", "1.0.0"),
        Some(RecipeId::Lerp)
    );
    assert_eq!(RecipeId::from_u32(134), Some(RecipeId::Lerp));
    assert_eq!(RecipeId::Lerp.as_u32(), 134);
    assert_eq!(
        RecipeId::from_contract("addcdiv", "1.0.0"),
        Some(RecipeId::Addcdiv)
    );
    assert_eq!(RecipeId::from_u32(135), Some(RecipeId::Addcdiv));
    assert_eq!(RecipeId::Addcdiv.as_u32(), 135);
    assert_eq!(RecipeId::from_u32(136), None);
    assert_eq!(RecipeId::from_u32(90), Some(RecipeId::SetIndex));
}
