//! Typed workload specifications, fixtures and requests for the complete-update intake tests.

use train_station_examples::layers::pooling::AverageDivisor;
use train_station_examples::optimizers::SgdSettings;

use crate::ml_workload::{
    CnnSpec, ConvLayer, ElementType, MaskKind, PoolLayer, Precision, TransformerSpec, Workload,
    WorkloadSpec, words_to_bytes,
};
use crate::worker::{CaseRequest, TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(super) fn spec(mask: MaskKind) -> WorkloadSpec {
    let settings = train_station_examples::optimizers::AdamWSettings {
        learning_rate: 0.02,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-3,
        weight_decay: 0.1,
        amsgrad: true,
    };

    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Transformer(TransformerSpec {
            vocabulary: 3,
            width: 4,
            heads: 2,
            hidden: 6,
            batch: 1,
            queries: 2,
            keys: if mask == MaskKind::Explicit { 3 } else { 2 },
            mask,
            tied_output: false,
            table_fault: crate::ml_workload::TiedTableFault::None,
            adam: false,
            settings,
            zero_gate: true,
            flip_mask: false,
            mask_after_softmax: false,
            omit_scale: false,
        }),
    }
}

pub(super) fn cnn_specs() -> Vec<WorkloadSpec> {
    let convolution = ConvLayer {
        out_channels: 4,
        kernel: 3,
        stride: 1,
        padding: 1,
        dilation: 1,
        groups: 2,
    };

    let pool = PoolLayer {
        size: 3,
        step: 2,
        border: 1,
    };

    [AverageDivisor::IncludePad, AverageDivisor::ExcludePad]
        .into_iter()
        .flat_map(|divisor| {
            [false, true].map(|options| WorkloadSpec {
                steps: 4,
                precision: Precision::F32,
                workload: Workload::Cnn(CnnSpec {
                    batch: 1,
                    input_channels: 2,
                    height: 9,
                    width: 8,
                    conv1: convolution,
                    max_pool: pool,
                    conv2: ConvLayer {
                        groups: 4,
                        ..convolution
                    },
                    avg_pool: pool,
                    divisor,
                    max_dilation: if options { 2 } else { 1 },
                    max_ceil_mode: options,
                    avg_ceil_mode: options,
                    divisor_override: options.then_some(-4),
                    residual: true,
                    zero_padded_max: false,
                    dropped_pooling_option: None,
                    outputs: 3,
                    settings: SgdSettings {
                        learning_rate: 0.1,
                        momentum: 0.9,
                        nesterov: options,
                    },
                }),
            })
        })
        .collect()
}

pub(super) fn fixture(spec: &WorkloadSpec) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, input) in spec.input_specs().into_iter().enumerate() {
        let name = format!("input-{ordinal}");
        let count = input.shape.iter().product::<usize>();

        let (dtype, width, bytes) = match input.element {
            ElementType::F32 => (
                "f32",
                4,
                (0..count)
                    .flat_map(|index| (((index + ordinal) % 5) as f32 * 0.125 - 0.25).to_le_bytes())
                    .collect(),
            ),
            ElementType::I64 => (
                "i64",
                8,
                (0..count)
                    .flat_map(|index| (index as i64 % 3).to_le_bytes())
                    .collect(),
            ),
            ElementType::Bool => (
                "bool",
                1,
                (0..count).map(|index| u8::from(index % 3 != 2)).collect(),
            ),
        };

        let mut strides = vec![width; input.shape.len()];
        for axis in (1..strides.len()).rev() {
            strides[axis - 1] = strides[axis] * input.shape[axis] as isize;
        }

        bases.push(StorageBase::typed(
            &name,
            dtype,
            (input.shape.clone(), bytes),
        ));

        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: input.shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

pub(super) fn request(spec: &WorkloadSpec, fixture: &Fixture) -> CaseRequest {
    CaseRequest::new(
        "literal-training",
        ("graph_probe", "1.0.0"),
        (
            words_to_bytes(&spec.to_words().unwrap()),
            fixture.encode().unwrap(),
        ),
    )
    .with_timing(
        TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
            .with_tracking(0)
            .with_warmup(0),
    )
}
