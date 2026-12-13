//! Only the fixed source identities with independently proved publication expectations.
use super::{Interpretation, Scope};
pub(super) const SCOPES: &[Scope] = &[
    Scope {
        identity: "f16-conv1d-grad_signed_seed-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-dilation-1",
        interpretation: Interpretation::StableExpectedPrecision,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-valid-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-packed_channels_last-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-stride_dilation_padding-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: true,
    },
    Scope {
        identity: "bf16-conv1d-unbatched_padded-1",
        interpretation: Interpretation::StableExpectedPrecision,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-grad_signed_seed-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "f16-conv2d-large_k-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "f16-conv2d-packed_channels_last-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "f16-conv2d-grad_signed_seed-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-grouped_bias-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-input_only-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-channels_last-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-reversed-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-offset-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-strided_weight-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-stride-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-dilation-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-same_even-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-valid-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-depthwise-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-unbatched-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-large_k-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-packed_channels_last-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-no_bias-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-no_bias_input_only-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-demand_input_weight-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-demand_input_bias-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-stride_dilation_padding-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: true,
    },
    Scope {
        identity: "bf16-conv2d-unbatched_padded-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-dilated_same-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-nonfinite_grouped_strided-1",
        interpretation: Interpretation::StableExpectedPrecision,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-grad_signed_seed-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv2d-grad_nonfinite_seed-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-strided_weight-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
    Scope {
        identity: "bf16-conv1d-large_k-1",
        interpretation: Interpretation::LayoutDivergence,
        batch_weight: false,
    },
];
