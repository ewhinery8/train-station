//! Differences from PyTorch and known limitations a user can observe.

use crate::ValidationError;
use crate::report::JsonValue;

/// One limitation: plain text for readers and the persisted decision ids behind it.
struct Limitation {
    text: &'static str,
    decisions: &'static [&'static str],
}

const fn note(text: &'static str) -> Limitation {
    Limitation {
        text,
        decisions: &[],
    }
}

const LIMITATIONS: &[Limitation] = &[
    note(
        "Only the 17 built-in dtypes exist (no complex32, float8, quantized or bit types). u16, \
         u32, u64, i128 and u128 go beyond LibTorch, so many of their cells have no LibTorch \
         reference (R).",
    ),
    note(
        "Some operations accept dtypes LibTorch refuses: `mean` on integers and Bool `sub_scalar` \
         are checked independently (R); `norm` on integers is accepted but not validated (D).",
    ),
    note(
        "No autocast or gradient scaler: mixed precision uses explicit casts and the output-dtype \
         option of `sum`, `sum_dims`, `mean`, `product`, `cumsum`, `cumprod`, `norm`, `softmax` \
         and `log_softmax`.",
    ),
    Limitation {
        text: "`reshape` and `flatten` refuse a non-contiguous source (call `contiguous` first) \
               where PyTorch copies. `reshape` and `expand` have no `-1` inference. `slice` \
               bounds never clamp; `index` slice bounds do, as in PyTorch.",
        decisions: &["DIV-strict-view-api"],
    },
    Limitation {
        text: "`concatenate` refuses an empty 1-D piece next to higher-rank pieces; PyTorch skips \
               it.",
        decisions: &["DIV-strict-join-policy"],
    },
    Limitation {
        text: "`scatter` with duplicate indices keeps the last write, and the backward pass sends \
               the gradient only to that last writer; LibTorch sends it to every duplicate.",
        decisions: &["DIV-scatter-last-writer"],
    },
    note(
        "`cross_entropy` probability targets and class weights must have the logits' dtype; \
         PyTorch promotes them.",
    ),
    note(
        "`set_index_` requires the value to have the target's dtype; a mismatch is refused and \
         leaves the target unchanged.",
    ),
    note(
        "Random tensors, including attention dropout, use Train Station's own keyed generator, so \
         a seed gives different values than in PyTorch. `uniform`, `normal` and `linspace` take \
         F64 parameters and default to F32 output.",
    ),
    note("Complex `silu` (c64, c128) has no gradient: recording one is refused, as in LibTorch."),
    note(
        "There is no distributed training: tensors and gradients move between devices within one \
         process, with no collectives across processes or GPUs.",
    ),
    Limitation {
        text: "Where LibTorch's own result depends on its code path, CPU features or thread \
               count, Train Station returns one fixed result, which can differ in the last bit, \
               the sign of zero or a NaN payload: BF16 attention forward at a rounding midpoint, \
               F64 `linear` and `bmm` gradients on large inputs, half-precision `layer_norm`, \
               spatial F16 `cross_entropy`, F16 and BF16 convolution gradients, the zero sign of \
               full `min()` and `max()`, complex `lerp` of (-0, -0) endpoints, overflowing \
               complex products and the NaN payload of BF16 `scatter` and `scatter_add`.",
        decisions: &[
            "DIV-S17.54-bf16-forward-midpoint",
            "DIV-S17.45-f64-projection-vjp",
            "DIV-half-layer-norm-native-paths-20261128",
            "half-cross-entropy-spatial-normalizer-staging",
            "DIV-S17.36-full-extrema-zero-sign",
            "DIV-S17.76-complex-lerp-imag-zero",
            "DIV-scatter-bfloat16-recopy",
        ],
    },
];

/// The limitations as JSON objects with `text` and `decisions`.
pub(super) fn limitations() -> Result<JsonValue, ValidationError> {
    LIMITATIONS
        .iter()
        .map(|limitation| {
            JsonValue::object(vec![
                (
                    "text".to_string(),
                    JsonValue::String(limitation.text.into()),
                ),
                (
                    "decisions".to_string(),
                    JsonValue::Array(
                        limitation
                            .decisions
                            .iter()
                            .map(|id| JsonValue::String((*id).to_string()))
                            .collect(),
                    ),
                ),
            ])
        })
        .collect::<Result<_, _>>()
        .map(JsonValue::Array)
}

#[cfg(test)]
#[test]
fn limitations_fit_the_report_codec() {
    let mut encoded = Vec::new();
    crate::report::write_json(&limitations().unwrap(), &mut encoded).unwrap();
    crate::report::parse_json(&encoded).unwrap();
}
