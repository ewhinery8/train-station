//! Bounded raw observations for the selected existing convolution failure.

use std::io::Write;

use crate::correctness::SeedCase;
use crate::correctness::conv_edges::{dtypes, typed_oracle};
use crate::worker::GradSlot;
#[cfg(feature = "libtorch-reference")]
use crate::worker::{CaseRequest, ProtocolLimits, WorkerOutcome, probe_native_case};
#[cfg(feature = "libtorch-reference")]
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(super) fn line(arguments: std::fmt::Arguments<'_>) {
    let mut stderr = std::io::stderr().lock();
    stderr.write_fmt(arguments).unwrap();
    stderr.write_all(b"\n").unwrap();
}

pub(super) fn trace(case: &SeedCase, (gradients, targets): (&[GradSlot], &typed_oracle::Targets)) {
    metadata(case);

    for (ordinal, gradient) in gradients.iter().enumerate() {
        let tensor = &case.fixture.tensors()[ordinal];
        let base = case
            .fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .unwrap();

        let target = &targets.gradients[ordinal];
        let scattered: Vec<_> = target
            .values
            .iter()
            .enumerate()
            .take(128)
            .map(|(source, &value)| {
                let mut index = source;
                let mut offset = tensor.byte_offset() as isize;
                for axis in (0..tensor.shape().len()).rev() {
                    offset += (index % tensor.shape()[axis]) as isize * tensor.byte_strides()[axis];
                    index /= tensor.shape()[axis];
                }
                (
                    offset as usize / dtypes::width(base.dtype()),
                    value,
                    target.abs_sums[source],
                    target.depths[source],
                    target.uncertainty[source],
                )
            })
            .collect();

        line(format_args!(
            "{} slot{ordinal} dtype={} base_shape={:?} shape={:?} offset={} strides={:?} expected(index,value,abs_sum,depth,uncertainty)={scattered:?}",
            case.case_id,
            base.dtype(),
            base.shape(),
            tensor.shape(),
            tensor.byte_offset(),
            tensor.byte_strides()
        ));

        match gradient {
            GradSlot::Defined(actual) => {
                persist(case, (ordinal, base.dtype()), (actual, target));

                let bytes: Vec<_> = actual.bytes().iter().copied().take(256).collect();
                let values = dtypes::decode(base.dtype(), actual.bytes());
                let logical: Vec<_> = scattered
                    .iter()
                    .map(|entry| values.get(entry.0).copied())
                    .collect();
                let values: Vec<_> = values.into_iter().take(128).collect();

                line(format_args!(
                    "{} slot{ordinal} actual_shape={:?} bytes={} first256bytes={bytes:02x?} first128values={values:?} first128logical={logical:?}",
                    case.case_id,
                    actual.shape(),
                    actual.bytes().len()
                ));
            }
            actual => line(format_args!(
                "{} slot{ordinal} actual={actual:?}",
                case.case_id
            )),
        }
    }
}

#[cfg(feature = "libtorch-reference")]
fn layout_probe_selected(case: &SeedCase) -> bool {
    matches!(
        case.case_id.as_str(),
        "f16-conv1d-grad_signed_seed-1"
            | "bf16-conv1d-dilation-1"
            | "bf16-conv1d-valid-1"
            | "bf16-conv1d-packed_channels_last-1"
            | "bf16-conv1d-stride_dilation_padding-1"
            | "bf16-conv1d-unbatched_padded-1"
            | "bf16-conv1d-grad_signed_seed-1"
            | "f16-conv2d-large_k-1"
            | "f16-conv2d-packed_channels_last-1"
            | "f16-conv2d-grad_signed_seed-1"
            | "bf16-conv2d-grouped_bias-1"
            | "bf16-conv2d-input_only-1"
            | "bf16-conv2d-channels_last-1"
            | "bf16-conv2d-reversed-1"
            | "bf16-conv2d-offset-1"
            | "bf16-conv2d-strided_weight-1"
            | "bf16-conv2d-stride-1"
            | "bf16-conv2d-dilation-1"
            | "bf16-conv2d-same_even-1"
            | "bf16-conv2d-valid-1"
            | "bf16-conv2d-depthwise-1"
            | "bf16-conv2d-unbatched-1"
            | "bf16-conv2d-large_k-1"
            | "bf16-conv2d-packed_channels_last-1"
            | "bf16-conv2d-no_bias-1"
            | "bf16-conv2d-no_bias_input_only-1"
            | "bf16-conv2d-demand_input_weight-1"
            | "bf16-conv2d-demand_input_bias-1"
            | "bf16-conv2d-stride_dilation_padding-1"
            | "bf16-conv2d-unbatched_padded-1"
            | "bf16-conv2d-dilated_same-1"
            | "bf16-conv2d-nonfinite_grouped_strided-1"
            | "bf16-conv2d-grad_signed_seed-1"
            | "bf16-conv2d-grad_nonfinite_seed-1"
            | "bf16-conv1d-strided_weight-1"
            | "bf16-conv1d-large_k-1"
    )
}

#[cfg(feature = "libtorch-reference")]
pub(super) fn equivalent_layouts(case: &SeedCase, request: &CaseRequest) {
    assert!(layout_probe_selected(case));
    let original = typed_oracle::targets(case).unwrap();

    for ordinal in [0, 1] {
        let mut alternate = case.clone();
        let (fixture, layout) = alternate_fixture(case, ordinal);
        alternate.case_id = format!("{}-{layout}-operand{ordinal}", case.case_id);
        alternate.fixture = fixture;

        for (before, after) in case
            .fixture
            .tensors()
            .iter()
            .zip(alternate.fixture.tensors())
        {
            let source = case
                .fixture
                .bases()
                .iter()
                .find(|base| base.id() == before.base_id())
                .unwrap();
            let transformed = alternate
                .fixture
                .bases()
                .iter()
                .find(|base| base.id() == after.base_id())
                .unwrap();

            let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(
                bits(typed_oracle::logical(source, before)),
                bits(typed_oracle::logical(transformed, after))
            );
        }

        let targets = typed_oracle::targets(&alternate).unwrap();
        assert_eq!(bits(&original.output.values), bits(&targets.output.values));

        for (before, after) in original.gradients.iter().zip(&targets.gradients) {
            assert_eq!(bits(&before.values), bits(&after.values));
        }

        let alternate_request = CaseRequest::new(
            &alternate.case_id,
            (request.operation_name(), request.semantic_version()),
            (
                request.attributes().to_vec(),
                alternate.fixture.encode().unwrap(),
            ),
        )
        .with_run_kind(request.run_kind())
        .with_seed(request.seed().unwrap().clone());
        assert_eq!(alternate_request.seed(), request.seed());

        line(format_args!(
            "{} same_logical_operand_bits=true same_seed=true overload={} attributes={:02x?}",
            alternate.case_id,
            request.operation_name(),
            request.attributes()
        ));

        match probe_native_case(&alternate_request, ProtocolLimits::DEFAULT).unwrap() {
            WorkerOutcome::Checked { outputs, grads, .. } => {
                line(format_args!(
                    "{} forward_accept={} gradient_accept={}",
                    alternate.case_id,
                    typed_oracle::accepts(
                        crate::correctness::conv::dtype(case),
                        &outputs[0],
                        &targets.output
                    ),
                    typed_oracle::gradients_accept(&alternate, &grads, &targets)
                ));
                trace(&alternate, (&grads, &targets));
            }
            outcome => line(format_args!("{} native={outcome:?}", alternate.case_id)),
        }
    }
}

fn persist(
    case: &SeedCase,
    (ordinal, dtype): (usize, &str),
    (actual, target): (
        &crate::worker::EncodedTensor,
        &crate::correctness::oracle::OracleValues,
    ),
) {
    let Some(directory) = std::env::var_os("TS_TEST_CONV_DIAGNOSTIC_DIR") else {
        return;
    };

    let directory = std::path::PathBuf::from(directory);
    std::fs::create_dir_all(&directory).unwrap();
    let artifact = directory.join(format!("{}-slot{ordinal}.bin", case.case_id));

    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&artifact)
        .unwrap();
    output.write_all(actual.bytes()).unwrap();
    let expected: Vec<_> = target
        .values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(artifact.with_extension("expected-f64.bin"), expected).unwrap();

    std::fs::write(
        artifact.with_extension("txt"),
        format!(
            "case={} slot={ordinal} dtype={dtype} shape={:?} bytes={} expected-logical-count={}\n",
            case.case_id,
            actual.shape(),
            actual.bytes().len(),
            target.values.len()
        ),
    )
    .unwrap();

    if ordinal == 0 {
        std::fs::write(
            directory.join(format!("{}.fixture.bin", case.case_id)),
            case.fixture.encode().unwrap(),
        )
        .unwrap();

        let (suffix, seed): (_, Vec<_>) = if let Some(seed) = &case.seed_wide {
            (
                "f64",
                seed.iter().flat_map(|value| value.to_le_bytes()).collect(),
            )
        } else {
            (
                "f32",
                case.seed
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
        };

        std::fs::write(
            directory.join(format!("{}.seed-{suffix}.bin", case.case_id)),
            seed,
        )
        .unwrap();
    }

    line(format_args!(
        "{} slot{ordinal} full_convolution_artifact={} dtype={dtype} shape={:?} bytes={}",
        case.case_id,
        artifact.display(),
        actual.shape(),
        actual.bytes().len()
    ));
}

#[cfg(feature = "libtorch-reference")]
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[cfg(feature = "libtorch-reference")]
fn alternate_fixture(case: &SeedCase, ordinal: usize) -> (Fixture, &'static str) {
    let source = &case.fixture.tensors()[ordinal];
    let base_index = case
        .fixture
        .bases()
        .iter()
        .position(|base| base.id() == source.base_id())
        .unwrap();
    let base = &case.fixture.bases()[base_index];

    let dimensions = if case.family == "conv1d" { 1 } else { 2 };
    let channel = if ordinal == 0 {
        source.shape().len() - dimensions - 1
    } else {
        1
    };

    let bytes = dtypes::width(base.dtype());
    let contiguous = ordinal == 0 && source.byte_strides()[channel] == bytes as isize;

    let mut axes: Vec<_> = (0..source.shape().len()).collect();
    if !contiguous {
        axes.remove(channel);
        axes.push(channel);
    }

    let physical_shape: Vec<_> = axes.iter().map(|&axis| source.shape()[axis]).collect();
    let mut physical_strides = vec![bytes as isize; axes.len()];
    for axis in (0..axes.len() - 1).rev() {
        physical_strides[axis] = physical_strides[axis + 1] * physical_shape[axis + 1] as isize;
    }

    let mut logical_strides = vec![0; axes.len()];
    let mut permutation = vec![0; axes.len()];
    for (physical, &logical) in axes.iter().enumerate() {
        logical_strides[logical] = physical_strides[physical];
        permutation[logical] = physical as isize;
    }

    let values = typed_oracle::logical(base, source);
    let mut reordered = vec![0.0; values.len()];
    for (mut index, &value) in values.iter().enumerate() {
        let mut offset = 0;
        for axis in (0..source.shape().len()).rev() {
            offset += (index % source.shape()[axis]) * logical_strides[axis] as usize;
            index /= source.shape()[axis];
        }
        reordered[offset / bytes] = value;
    }

    let mut bases = case.fixture.bases().to_vec();
    bases[base_index] = StorageBase::typed(
        base.id(),
        base.dtype(),
        (physical_shape, dtypes::encode(base.dtype(), &reordered)),
    );

    let mut tensors = case.fixture.tensors().to_vec();
    tensors[ordinal] = FixtureTensor::new(
        source.name(),
        TensorLayout {
            shape: source.shape().to_vec(),
            byte_strides: logical_strides,
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: source.base_id().into(),
            leaf_id: source.leaf_id().map(str::to_string),
            view_recipe: if contiguous {
                ViewRecipe::Identity
            } else {
                ViewRecipe::Permute { dims: permutation }
            },
        },
    );

    (
        Fixture::new(bases, tensors),
        if contiguous {
            "contiguous"
        } else {
            "channels-last"
        },
    )
}

fn metadata(case: &SeedCase) {
    use crate::report::{JsonNumber, JsonValue, write_json};
    let Some(directory) = std::env::var_os("TS_TEST_CONV_DIAGNOSTIC_DIR") else {
        return;
    };

    let string = |value: &str| JsonValue::String(value.to_string());
    let integer = |value| JsonValue::Number(JsonNumber::integer(value).unwrap());
    let numbers = |values: Vec<i64>| JsonValue::Array(values.into_iter().map(integer).collect());

    let bases = case
        .fixture
        .bases()
        .iter()
        .map(|base| {
            JsonValue::pairs(&[
                ("id", string(base.id())),
                ("dtype", string(base.dtype())),
                (
                    "shape",
                    numbers(base.shape().iter().map(|&value| value as i64).collect()),
                ),
                ("bytes", integer(base.bytes().len() as i64)),
            ])
            .unwrap()
        })
        .collect();

    let tensors = case
        .fixture
        .tensors()
        .iter()
        .map(|tensor| {
            JsonValue::pairs(&[
                ("name", string(tensor.name())),
                ("base_id", string(tensor.base_id())),
                (
                    "shape",
                    numbers(tensor.shape().iter().map(|&value| value as i64).collect()),
                ),
                (
                    "byte_strides",
                    numbers(
                        tensor
                            .byte_strides()
                            .iter()
                            .map(|&value| value as i64)
                            .collect(),
                    ),
                ),
                ("byte_offset", integer(tensor.byte_offset() as i64)),
                ("leaf_id", tensor.leaf_id().map_or(JsonValue::Null, string)),
            ])
            .unwrap()
        })
        .collect();

    let value = JsonValue::pairs(&[
        ("case_id", string(&case.case_id)),
        ("family", string(&case.family)),
        (
            "conv_words",
            numbers(
                crate::contract::ConvWords::decode(&case.attributes)
                    .unwrap()
                    .0
                    .into_iter()
                    .map(|value| value as i64)
                    .collect(),
            ),
        ),
        ("bases", JsonValue::Array(bases)),
        ("tensors", JsonValue::Array(tensors)),
        (
            "gradient_storage",
            string(
                "slot bytes use the source base shape; expected-f64 bytes use logical tensor order",
            ),
        ),
    ])
    .unwrap();

    let directory = std::path::PathBuf::from(directory);
    std::fs::create_dir_all(&directory).unwrap();

    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(format!("{}.metadata.json", case.case_id)))
        .unwrap();
    write_json(&value, &mut output).unwrap();
}
