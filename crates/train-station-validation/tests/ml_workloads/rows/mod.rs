//! The workload rows and the one-word planted faults. Seeds are registered here
//! before any run: a row uses the first seed whose reference-only shadow passes the
//! conditioning guard.
use train_station_examples::layers::Activation;
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_examples::optimizers::{AdamWSettings, SgdSettings};
use train_station_validation::ml_workload::{
    ClassSpec, DropoutSpec, MaskKind, MlpOptimizer, MlpSpec, NormInput, NormSpec, Precision,
    TransformerSpec, Workload, WorkloadSpec,
};

mod cnn_specs;

use self::cnn_specs::cnn_dense;
pub use self::cnn_specs::{cnn, cnn_wide, conv_layer};
use super::data::LabelPlan;
use super::option_rows::option_rows;

pub const STEPS: usize = 4;
pub const IGNORED: i64 = -1;
/// Pre-registered data seeds, tried in order.
pub const SEEDS: [u64; 6] = [101, 102, 103, 104, 105, 106];

/// Which workload kind a row belongs to: the calibration constant is chosen per kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Kind {
    Lstm,
    Gru,
    Rnn,
    GroupNorm,
    Embedding,
    Bce,
    Kl,
    Mlp,
    RmsProp,
    Adagrad,
    Regression,
    ClassLoss,
    Cnn,
    Norm,
    Transformer,
}

pub struct Row {
    pub name: &'static str,
    pub spec: WorkloadSpec,
    pub plan: LabelPlan,
    /// A row only for the candidate's worker-count invariance (large enough that a pooled
    /// path can bind); no parity or accuracy verdict, hence no Adam conditioning guard.
    pub invariance_only: bool,
}

impl Row {
    pub fn kind(&self) -> Kind {
        match self.spec.workload {
            Workload::Lstm(_) => Kind::Lstm,
            Workload::Gru(_) => Kind::Gru,
            Workload::Rnn(_) => Kind::Rnn,
            Workload::GroupNorm(_) => Kind::GroupNorm,
            Workload::Embedding(_) => Kind::Embedding,
            Workload::Bce(_) => Kind::Bce,
            Workload::Kl(_) => Kind::Kl,
            Workload::Regression(_) => Kind::Regression,
            Workload::Mlp(ref mlp) => match mlp.settings {
                MlpOptimizer::AdamW(_) => Kind::Mlp,
                MlpOptimizer::RmsProp(_) => Kind::RmsProp,
                MlpOptimizer::Adagrad(_) => Kind::Adagrad,
            },
            Workload::ClassLoss(_) => Kind::ClassLoss,
            Workload::Cnn(_) => Kind::Cnn,
            Workload::Norm(_) => Kind::Norm,
            Workload::Transformer(_) => Kind::Transformer,
        }
    }

    /// Adaptive-optimizer parity rows carry the conditioning guard, with their optimizer epsilon.
    pub fn conditioning_epsilon(&self) -> Option<f64> {
        match &self.spec.workload {
            _ if self.invariance_only => None,
            Workload::Mlp(mlp) => Some(f64::from(mlp.settings.epsilon())),
            Workload::Transformer(transformer) => Some(f64::from(transformer.settings.epsilon)),
            _ => None,
        }
    }
}

pub fn adamw(amsgrad: bool) -> AdamWSettings {
    AdamWSettings {
        learning_rate: 0.05,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-6,
        weight_decay: 0.2,
        amsgrad,
    }
}

pub fn sgd(nesterov: bool) -> SgdSettings {
    SgdSettings {
        learning_rate: 0.3,
        momentum: 0.9,
        nesterov,
    }
}

pub fn mlp(activation: Activation, batches: Vec<usize>) -> MlpSpec {
    MlpSpec {
        widths: [6, 8, 3],
        activation,
        batches,
        update_batches: Vec::new(),
        settings: MlpOptimizer::AdamW(adamw(false)),
        unused_parameter: false,
        zero_gate: false,
        skip_zero_grad: false,
        adagrad_clock_offset: false,
    }
}

pub fn class(smoothing: f32, weights: bool) -> ClassSpec {
    ClassSpec {
        batch: 6,
        classes: 4,
        weights,
        ignore_index: Some(IGNORED),
        smoothing,
        settings: sgd(false),
    }
}

pub fn workload(workload: Workload) -> WorkloadSpec {
    WorkloadSpec {
        steps: STEPS,
        precision: Precision::F32,
        workload,
    }
}

const PLAIN_LABELS: LabelPlan = LabelPlan {
    ignored: None,
    all_ignored: false,
};
pub const IGNORING_LABELS: LabelPlan = LabelPlan {
    ignored: Some(IGNORED),
    all_ignored: false,
};

fn mlp_row(name: &'static str, body: MlpSpec) -> Row {
    Row {
        name,
        spec: workload(Workload::Mlp(body)),
        plan: PLAIN_LABELS,
        invariance_only: false,
    }
}

fn class_row(name: &'static str, body: ClassSpec) -> Row {
    Row {
        name,
        spec: workload(Workload::ClassLoss(body)),
        plan: IGNORING_LABELS,
        invariance_only: false,
    }
}

/// Every parity row: MLP and classification first, then the network, option and adaptive rows.
pub fn rows() -> Vec<Row> {
    let mut amsgrad = mlp(Activation::Gelu, vec![5]);
    amsgrad.settings = MlpOptimizer::AdamW(adamw(true));
    let mut unused = mlp(Activation::Gelu, vec![5]);
    unused.unused_parameter = true;
    let accumulate = mlp(Activation::Gelu, vec![2, 3]);
    let mut wide = mlp(Activation::Gelu, vec![128]);
    wide.widths = [64, 256, 16];
    let mut combined = mlp(Activation::Relu, vec![2, 3]);
    combined.settings = MlpOptimizer::AdamW(adamw(true));
    combined.unused_parameter = true;
    let mut nesterov = class(0.1, true);
    nesterov.settings = sgd(true);

    vec![
        mlp_row("mlp_gelu", mlp(Activation::Gelu, vec![5])),
        mlp_row("mlp_relu", mlp(Activation::Relu, vec![5])),
        mlp_row("mlp_amsgrad", amsgrad),
        mlp_row("mlp_unused_parameter", unused),
        mlp_row("mlp_accumulate_unequal", accumulate),
        mlp_row("mlp_combined", combined),
        class_row("class_weights_ignore", class(0.0, true)),
        class_row("class_smoothing_0_1", class(0.1, true)),
        class_row("class_smoothing_0_6", class(0.6, false)),
        class_row("class_nesterov", nesterov),
        Row {
            invariance_only: true,
            ..mlp_row("mlp_wide_invariance", wide)
        },
    ]
    .into_iter()
    .chain(network_family_rows())
    .chain(option_rows())
    .chain(super::adaptive::rows())
    .chain(super::adaptive::adagrad_rows())
    .chain(super::regression::rows())
    .chain(super::bce::rows())
    .chain(super::kl::rows())
    .chain(super::embedding::rows())
    .chain(super::group_norm::rows())
    .chain(super::rnn::rows())
    .chain(super::gru::rows())
    .chain(super::lstm::rows())
    .chain(super::transformer::rows())
    .collect()
}

pub fn network_row(name: &'static str, workload_body: Workload) -> Row {
    Row {
        name,
        spec: workload(workload_body),
        plan: PLAIN_LABELS,
        invariance_only: false,
    }
}

pub fn sgd_network(nesterov: bool) -> SgdSettings {
    SgdSettings {
        learning_rate: 0.1,
        momentum: 0.9,
        nesterov,
    }
}

/// `x -> [affine] -> batch norm -> gelu -> dropout -> [global mean] -> affine -> layer norm`
/// with application-owned train and eval passes.
pub fn norm(input: NormInput, dropout: Option<DropoutSpec>) -> NormSpec {
    let spatial = matches!(input, NormInput::Spatial { .. });
    NormSpec {
        batch: if spatial { 3 } else { 6 },
        channels: if spatial { 3 } else { 4 },
        input,
        width: 5,
        eval_rows: if spatial { 2 } else { 3 },
        momentum: 0.1,
        dropout,
        settings: sgd_network(false),
        biased_variance: false,
        eval_batch_statistics: false,
        rms_final: false,
    }
}

const FLAT: NormInput = NormInput::Flat { features: 5 };
const SPATIAL: NormInput = NormInput::Spatial {
    height: 3,
    width: 2,
};

const fn dropout(rate: f32, seed: u64) -> Option<DropoutSpec> {
    Some(DropoutSpec { rate, seed })
}

/// Adam's epsilon is large on purpose (and the conditioning guard counts it): the attention
/// key bias has a true gradient of zero (a softmax is invariant to a shift shared by all keys of
/// a query), so its computed gradient is rounding noise, and `lr * g / (|g| + eps)` keeps that
/// noise far inside the budget.
pub fn adam_settings(adam: bool, amsgrad: bool) -> AdamWSettings {
    AdamWSettings {
        learning_rate: 0.02,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-3,
        weight_decay: if adam { 0.0 } else { 0.1 },
        amsgrad,
    }
}

pub fn transformer(mask: MaskKind) -> TransformerSpec {
    let explicit = mask == MaskKind::Explicit;
    TransformerSpec {
        vocabulary: 7,
        width: 8,
        heads: 2,
        hidden: 12,
        batch: 2,
        queries: if explicit { 3 } else { 5 },
        keys: if explicit { 6 } else { 5 },
        mask,
        tied_output: false,
        table_fault: train_station_validation::ml_workload::TiedTableFault::None,
        adam: false,
        settings: adam_settings(false, false),
        zero_gate: false,
        flip_mask: false,
        mask_after_softmax: false,
        omit_scale: false,
    }
}

fn transformer_wide() -> TransformerSpec {
    TransformerSpec {
        vocabulary: 50,
        width: 64,
        heads: 4,
        hidden: 128,
        batch: 4,
        queries: 32,
        keys: 32,
        ..transformer(MaskKind::FusedCausal)
    }
}

/// The residual CNN, normalization (train and eval) and transformer-block parity rows.
fn network_family_rows() -> Vec<Row> {
    let mut rms = norm(FLAT, dropout(0.3, 19));
    rms.rms_final = true;
    let mut causal = transformer(MaskKind::Causal);
    causal.adam = true;
    causal.settings = adam_settings(true, false);
    causal.zero_gate = true;
    let mut fused = transformer(MaskKind::FusedCausal);
    fused.settings = adam_settings(false, true);
    let mut wide = network_row("cnn_wide_invariance", Workload::Cnn(cnn_wide()));
    wide.invariance_only = true;
    let mut wide_attention = network_row(
        "transformer_wide_invariance",
        Workload::Transformer(transformer_wide()),
    );
    wide_attention.invariance_only = true;

    vec![
        network_row(
            "cnn_include_pad",
            Workload::Cnn(cnn(AverageDivisor::IncludePad)),
        ),
        network_row(
            "cnn_exclude_pad",
            Workload::Cnn(cnn(AverageDivisor::ExcludePad)),
        ),
        network_row("cnn_dense_nesterov", Workload::Cnn(cnn_dense())),
        network_row(
            "norm_flat_dropout",
            Workload::Norm(norm(FLAT, dropout(0.3, 11))),
        ),
        network_row(
            "norm_spatial_dropout",
            Workload::Norm(norm(SPATIAL, dropout(0.5, 13))),
        ),
        network_row("norm_flat_no_dropout", Workload::Norm(norm(FLAT, None))),
        network_row(
            "norm_flat_dropout_p1",
            Workload::Norm(norm(FLAT, dropout(1.0, 17))),
        ),
        network_row("norm_flat_rms", Workload::Norm(rms)),
        network_row("transformer_causal_adam", Workload::Transformer(causal)),
        network_row(
            "transformer_fused_amsgrad_adamw",
            Workload::Transformer(fused),
        ),
        network_row(
            "transformer_cross_adamw",
            Workload::Transformer(transformer(MaskKind::Explicit)),
        ),
        wide,
        wide_attention,
    ]
}

/// Exact comma-separated row names; unset preserves the complete panel.
pub fn selected() -> Vec<Row> {
    select(std::env::var("TS_WORKLOAD_ROWS").ok().as_deref())
}

fn select(selection: Option<&str>) -> Vec<Row> {
    let panel = rows();
    let Some(selection) = selection else {
        return panel;
    };

    let names: Vec<_> = selection.split(',').collect();

    for name in &names {
        assert!(
            panel.iter().any(|row| row.name == *name),
            "unknown workload row: {name}"
        );
    }

    let selected: Vec<_> = panel
        .into_iter()
        .filter(|row| names.contains(&row.name))
        .collect();
    assert!(!selected.is_empty(), "workload selection must execute rows");

    selected
}

#[test]
fn selection_preserves_the_full_default_and_rejects_unknown_or_empty_names() {
    let names = |panel: Vec<Row>| panel.into_iter().map(|row| row.name).collect::<Vec<_>>();
    assert_eq!(names(select(None)), names(rows()));
    assert_eq!(
        names(select(Some("mlp_gelu,mlp_accumulate_unequal"))),
        ["mlp_gelu", "mlp_accumulate_unequal"]
    );
    let wide = select(Some("mlp_wide_invariance"));
    assert_eq!(wide.len(), 1);
    assert!(wide[0].invariance_only);
    assert!(std::panic::catch_unwind(|| select(Some(""))).is_err());
    assert!(std::panic::catch_unwind(|| select(Some("unknown"))).is_err());
    assert!(std::panic::catch_unwind(|| select(Some("mlp_gelu,"))).is_err());
}
