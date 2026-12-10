//! Reference-only one-word faults of the workload rows: each changes one attribute (or one
//! imported tensor) of a base row and must leave the budget in its expected group, which shows
//! that the verdicts are sensitive to the convention the fault breaks.
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_validation::ml_workload::{
    ClassSpec, CnnSpec, DroppedPoolingOption, Group, MlpOptimizer, MlpSpec, NormSpec,
    TransformerSpec, Workload, WorkloadSpec,
};

use super::data::{Data, Values, update_inputs};

/// A fault: the base row's attributes (or imported data) with one thing changed.
pub struct Plant {
    pub name: &'static str,
    pub base: &'static str,
    pub change: fn(&mut WorkloadSpec),
    /// An imported-data fault, applied after `change` (the base spec is passed).
    pub data: Option<fn(&WorkloadSpec, &mut Data)>,
    /// The group in which the fault must exceed the budget.
    pub expected: Group,
}

fn mlp_of(spec: &mut WorkloadSpec) -> &mut MlpSpec {
    match &mut spec.workload {
        Workload::Mlp(mlp) => mlp,
        _ => unreachable!("planted on an MLP row"),
    }
}

fn adam_of(spec: &mut WorkloadSpec) -> &mut train_station_examples::optimizers::AdamWSettings {
    let MlpOptimizer::AdamW(settings) = &mut mlp_of(spec).settings else {
        unreachable!("AdamW plant")
    };
    settings
}

fn rmsprop_of(spec: &mut WorkloadSpec) -> &mut train_station_examples::optimizers::RmsPropSettings {
    let MlpOptimizer::RmsProp(settings) = &mut mlp_of(spec).settings else {
        unreachable!("RMSProp plant")
    };
    settings
}

fn adagrad_of(spec: &mut WorkloadSpec) -> &mut train_station_examples::optimizers::AdagradSettings {
    let MlpOptimizer::Adagrad(settings) = &mut mlp_of(spec).settings else {
        unreachable!("Adagrad plant")
    };
    settings
}

fn class_of(spec: &mut WorkloadSpec) -> &mut ClassSpec {
    match &mut spec.workload {
        Workload::ClassLoss(class) => class,
        _ => unreachable!("planted on a class-loss row"),
    }
}

fn cnn_of(spec: &mut WorkloadSpec) -> &mut CnnSpec {
    match &mut spec.workload {
        Workload::Cnn(cnn) => cnn,
        _ => unreachable!("planted on a CNN row"),
    }
}

fn norm_of(spec: &mut WorkloadSpec) -> &mut NormSpec {
    match &mut spec.workload {
        Workload::Norm(norm) => norm,
        _ => unreachable!("planted on a normalization row"),
    }
}

fn transformer_of(spec: &mut WorkloadSpec) -> &mut TransformerSpec {
    match &mut spec.workload {
        Workload::Transformer(transformer) => transformer,
        _ => unreachable!("planted on a transformer row"),
    }
}

/// The dropout fault of a forgotten `1 / (1 - p)`: every kept element is scaled by one.
fn unscale_keep(spec: &WorkloadSpec, data: &mut Data) {
    let (parameters, per_update) = update_inputs(spec);

    for step in 0..spec.steps {
        let Values::F32(keep) = &mut data.values[parameters + step * per_update + 2] else {
            unreachable!("the keep-scale tensor is F32")
        };
        for value in keep {
            *value = f32::from(*value != 0.0);
        }
    }
}

/// The spec the reference actually computes: a pooling option its recipe drops is absent, and
/// the shapes (so the pack layout) follow the spec without it. Every other spec is unchanged.
pub fn as_computed(spec: &WorkloadSpec) -> WorkloadSpec {
    let mut computed = spec.clone();

    if let Workload::Cnn(cnn) = &mut computed.workload {
        match cnn.dropped_pooling_option.take() {
            Some(DroppedPoolingOption::MaxCeilMode) => cnn.max_ceil_mode = false,
            Some(DroppedPoolingOption::MaxDilation) => cnn.max_dilation = 1,
            Some(DroppedPoolingOption::AverageCeilMode) => cnn.avg_ceil_mode = false,
            Some(DroppedPoolingOption::DivisorOverride) => cnn.divisor_override = None,
            None => {}
        }
    }

    computed
}

pub const PLANTS: [Plant; 37] = [
    Plant {
        name: "adagrad_initial_accumulator_dropped",
        base: "mlp_adagrad_all_options",
        change: |spec| adagrad_of(spec).initial_accumulator_value = 0.0,
        data: None,
        expected: Group::SecondMoment,
    },
    Plant {
        name: "adagrad_lr_decay_dropped",
        base: "mlp_adagrad_all_options",
        change: |spec| adagrad_of(spec).lr_decay = 0.0,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "adagrad_weight_decay_dropped",
        base: "mlp_adagrad_all_options",
        change: |spec| adagrad_of(spec).weight_decay = 0.0,
        data: None,
        expected: Group::SecondMoment,
    },
    Plant {
        name: "adagrad_clock_offset",
        base: "mlp_adagrad_all_options",
        change: |spec| mlp_of(spec).adagrad_clock_offset = true,
        data: None,
        expected: Group::Count,
    },
    Plant {
        name: "adagrad_epsilon_changed",
        base: "mlp_adagrad_all_options",
        change: |spec| adagrad_of(spec).epsilon = 0.01,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "adagrad_rate_changed",
        base: "mlp_adagrad_all_options",
        change: |spec| adagrad_of(spec).learning_rate = 0.01,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "rmsprop_centered_off",
        base: "mlp_rmsprop_centered_momentum_decay",
        change: |spec| rmsprop_of(spec).centered = false,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "rmsprop_alpha_changed",
        base: "mlp_rmsprop_centered_momentum_decay",
        change: |spec| rmsprop_of(spec).alpha = 0.6,
        data: None,
        expected: Group::SecondMoment,
    },
    Plant {
        name: "rmsprop_momentum_changed",
        base: "mlp_rmsprop_centered_momentum_decay",
        change: |spec| rmsprop_of(spec).momentum = 0.2,
        data: None,
        expected: Group::Velocity,
    },
    Plant {
        name: "rmsprop_decay_dropped",
        base: "mlp_rmsprop_centered_momentum_decay",
        change: |spec| rmsprop_of(spec).weight_decay = 0.0,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "rmsprop_epsilon_changed",
        base: "mlp_rmsprop_centered_momentum_decay",
        change: |spec| rmsprop_of(spec).epsilon = 0.01,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "rmsprop_learning_rate_changed",
        base: "mlp_rmsprop_centered_momentum_decay",
        change: |spec| rmsprop_of(spec).learning_rate = 0.01,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "weight_decay_zero",
        base: "mlp_gelu",
        change: |spec| adam_of(spec).weight_decay = 0.0,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "amsgrad_flipped",
        base: "mlp_amsgrad",
        change: |spec| adam_of(spec).amsgrad = false,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "beta2_changed",
        base: "mlp_gelu",
        change: |spec| adam_of(spec).beta2 = 0.9,
        data: None,
        expected: Group::SecondMoment,
    },
    Plant {
        name: "zero_grad_skipped",
        base: "mlp_gelu",
        change: |spec| mlp_of(spec).skip_zero_grad = true,
        data: None,
        expected: Group::Gradient,
    },
    Plant {
        name: "nesterov_flipped",
        base: "class_nesterov",
        change: |spec| class_of(spec).settings.nesterov = false,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "label_smoothing_changed",
        base: "class_smoothing_0_1",
        change: |spec| class_of(spec).smoothing = 0.0,
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_avg_divisor_flipped",
        base: "cnn_include_pad",
        change: |spec| cnn_of(spec).divisor = AverageDivisor::ExcludePad,
        data: None,
        expected: Group::Activation,
    },
    Plant {
        name: "cnn_conv_padding_removed",
        base: "cnn_include_pad",
        change: |spec| cnn_of(spec).conv1.padding = 0,
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_conv_dilation_removed",
        base: "cnn_include_pad",
        change: |spec| cnn_of(spec).conv1.dilation = 1,
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_max_pool_zero_border",
        base: "cnn_include_pad",
        change: |spec| cnn_of(spec).zero_padded_max = true,
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_residual_dropped",
        base: "cnn_include_pad",
        change: |spec| cnn_of(spec).residual = false,
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_max_pool_border_removed",
        base: "cnn_include_pad",
        change: |spec| cnn_of(spec).max_pool.border = 0,
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "norm_running_variance_biased",
        base: "norm_flat_dropout",
        change: |spec| norm_of(spec).biased_variance = true,
        data: None,
        expected: Group::RunningVariance,
    },
    Plant {
        name: "norm_spatial_variance_biased",
        base: "norm_spatial_dropout",
        change: |spec| norm_of(spec).biased_variance = true,
        data: None,
        expected: Group::RunningVariance,
    },
    Plant {
        name: "norm_momentum_changed",
        base: "norm_flat_dropout",
        change: |spec| norm_of(spec).momentum = 0.3,
        data: None,
        expected: Group::RunningMean,
    },
    Plant {
        name: "norm_eval_uses_batch_statistics",
        base: "norm_flat_dropout",
        change: |spec| norm_of(spec).eval_batch_statistics = true,
        data: None,
        expected: Group::EvalOutput,
    },
    Plant {
        name: "norm_dropout_unscaled",
        base: "norm_flat_dropout",
        change: |_| {},
        data: Some(unscale_keep),
        expected: Group::Output,
    },
    Plant {
        name: "transformer_mask_polarity_flipped",
        base: "transformer_cross_adamw",
        change: |spec| transformer_of(spec).flip_mask = true,
        data: None,
        expected: Group::Activation,
    },
    Plant {
        name: "transformer_mask_after_softmax",
        base: "transformer_causal_adam",
        change: |spec| transformer_of(spec).mask_after_softmax = true,
        data: None,
        expected: Group::Activation,
    },
    Plant {
        name: "transformer_scale_omitted",
        base: "transformer_cross_adamw",
        change: |spec| transformer_of(spec).omit_scale = true,
        data: None,
        expected: Group::Activation,
    },
    Plant {
        name: "transformer_weight_decay_zero",
        base: "transformer_fused_amsgrad_adamw",
        change: |spec| transformer_of(spec).settings.weight_decay = 0.0,
        data: None,
        expected: Group::Parameter,
    },
    Plant {
        name: "cnn_max_ceil_dropped",
        base: "cnn_max_dilation_ceil",
        change: |spec| {
            cnn_of(spec).dropped_pooling_option = Some(DroppedPoolingOption::MaxCeilMode)
        },
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_max_dilation_dropped",
        base: "cnn_max_dilation_ceil",
        change: |spec| {
            cnn_of(spec).dropped_pooling_option = Some(DroppedPoolingOption::MaxDilation)
        },
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_avg_ceil_dropped",
        base: "cnn_avg_ceil_include",
        change: |spec| {
            cnn_of(spec).dropped_pooling_option = Some(DroppedPoolingOption::AverageCeilMode);
        },
        data: None,
        expected: Group::Output,
    },
    Plant {
        name: "cnn_divisor_override_dropped",
        base: "cnn_divisor_override",
        change: |spec| {
            cnn_of(spec).dropped_pooling_option = Some(DroppedPoolingOption::DivisorOverride);
        },
        data: None,
        expected: Group::Activation,
    },
];

/// The shapes the drop plants leave behind, counted by hand on the 16 by 12 option rows (window
/// 3, stride 2, border 1, 8 planes): without ceil the dilation 2 max pool is `(18 - 5) / 2 + 1 = 7`
/// high and `(14 - 5) / 2 + 1 = 5` wide, 280 values; without dilation the ceil max pool is
/// `ceil((18 - 3) / 2) + 1 = 9` by `ceil((14 - 3) / 2) + 1 = 7`, 504 values; without the average
/// ceil the average pool is 4 by 3, 96 values; a dropped divisor override keeps every shape.
#[test]
fn the_drop_plants_change_the_computed_shapes_as_counted_by_hand() {
    let length = |plant: &str, name: &str| {
        let plant = PLANTS.iter().find(|item| item.name == plant).unwrap();
        let base = super::rows::rows()
            .into_iter()
            .find(|row| row.name == plant.base)
            .unwrap();

        let mut spec = base.spec.clone();
        (plant.change)(&mut spec);
        let computed = as_computed(&spec);

        assert!(
            !matches!(&computed.workload, Workload::Cnn(cnn) if cnn.dropped_pooling_option.is_some())
        );
        assert_eq!(
            computed.pack_len(),
            computed
                .layout()
                .iter()
                .map(|segment| segment.len)
                .sum::<usize>()
        );

        let find = |spec: &WorkloadSpec| {
            spec.layout()
                .iter()
                .find(|segment| segment.step == 0 && segment.name == name)
                .unwrap()
                .len
        };
        (find(&base.spec), find(&computed))
    };

    assert_eq!(length("cnn_max_ceil_dropped", "pool_max"), (384, 280));
    assert_eq!(length("cnn_max_dilation_dropped", "pool_max"), (384, 504));
    assert_eq!(length("cnn_avg_ceil_dropped", "pool_avg"), (160, 96));
    assert_eq!(
        length("cnn_divisor_override_dropped", "pool_avg"),
        (160, 160)
    );
}
