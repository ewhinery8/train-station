//! Reduction, scan, softmax, projection, normalization and attention acceptance on 15 dtypes
//! (I128 and U128 have no LibTorch scalar type).

use super::{Backward, Operand, Probe, observe_all};
use crate::contract::CrossEntropyWords;
use crate::contract::libtorch_gaps::{LIBTORCH_GAPS, libtorch_answers};
use crate::contract::libtorch_refusals::{
    REDUCTION_REFUSALS, can_require_grad, output_has_gradient,
};
use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, packed, run_shaped_in, run_vjp_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

const MATRIX: &[i64] = &[2, 3];
const VECTOR: &[i64] = &[3];
const ROWS: &[i64] = &[2];

/// The reduction attribute block: `keepdim`, the count of dimensions and the dimensions.
fn reduce_attributes(dims: &[i64]) -> Vec<u8> {
    let mut bytes = vec![0u8];
    bytes.extend((dims.len() as u32).to_le_bytes());

    for dim in dims {
        bytes.extend(dim.to_le_bytes());
    }

    bytes
}

fn logsumexp_attributes() -> Vec<u8> {
    let mut bytes = 1i64.to_le_bytes().to_vec();
    bytes.push(0);
    bytes
}

fn words(first: u64, second: u64, scalar: f64) -> Vec<u8> {
    [first, second, scalar.to_bits()]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// Stride 1, padding 0, dilation 1, one group, explicit padding: the 64-byte convolution block.
fn convolution_attributes() -> Vec<u8> {
    [1i64, 1, 0, 0, 1, 1, 1, 0]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

fn one_input(name: &'static str, recipe: RecipeId, attributes: &[u8]) -> Probe {
    Probe::new(name, recipe, vec![Operand::Like(MATRIX)]).attributes(attributes)
}

fn probes() -> Vec<Probe> {
    let over_columns = reduce_attributes(&[1]);
    let axis = 1i64.to_le_bytes();
    let mut var_attributes = 1u64.to_le_bytes().to_vec();
    var_attributes.extend(reduce_attributes(&[1]));
    let mut norm_attributes = 2.0f32.to_le_bytes().to_vec();
    norm_attributes.extend(reduce_attributes(&[1]));

    vec![
        one_input("sum", RecipeId::Sum, &[]),
        one_input("sum_dims", RecipeId::SumDims, &over_columns),
        one_input("mean", RecipeId::Mean, &over_columns),
        one_input("product", RecipeId::Product, &over_columns),
        one_input("min", RecipeId::Min, &over_columns),
        one_input("max", RecipeId::Max, &over_columns),
        one_input("argmin", RecipeId::ArgMin, &over_columns),
        one_input("argmax", RecipeId::ArgMax, &over_columns),
        // The overloads: `min(dim)` values and indices, and the full `min()`.
        one_input("min_dim", RecipeId::MinDim, &over_columns),
        one_input("max_dim", RecipeId::MaxDim, &over_columns),
        one_input("min_all", RecipeId::MinAll, &[]),
        one_input("max_all", RecipeId::MaxAll, &[]),
        one_input("all", RecipeId::All, &over_columns),
        one_input("any", RecipeId::Any, &over_columns),
        one_input("var", RecipeId::Var, &var_attributes),
        one_input("std", RecipeId::Std, &var_attributes),
        one_input("norm", RecipeId::Norm, &norm_attributes),
        one_input("logsumexp", RecipeId::LogSumExp, &logsumexp_attributes()),
        one_input("softmax", RecipeId::Softmax, &axis),
        one_input("log_softmax", RecipeId::LogSoftmax, &axis),
        one_input("cumsum", RecipeId::CumSum, &axis),
        one_input("cumprod", RecipeId::CumProd, &axis),
        Probe::new(
            "matmul",
            RecipeId::Matmul,
            vec![Operand::Like(&[2, 3]), Operand::Like(&[3, 2])],
        ),
        Probe::new(
            "bmm",
            RecipeId::Bmm,
            vec![Operand::Like(&[1, 2, 3]), Operand::Like(&[1, 3, 2])],
        ),
        Probe::new(
            "linear",
            RecipeId::Linear,
            vec![
                Operand::Like(MATRIX),
                Operand::Like(MATRIX),
                Operand::Like(ROWS),
            ],
        ),
        Probe::new(
            "conv1d",
            RecipeId::Conv1d,
            vec![Operand::Like(&[1, 1, 4]), Operand::Like(&[1, 1, 2])],
        )
        .attributes(&convolution_attributes()),
        Probe::new(
            "conv2d",
            RecipeId::Conv2d,
            vec![Operand::Like(&[1, 1, 3, 3]), Operand::Like(&[1, 1, 2, 2])],
        )
        .attributes(&convolution_attributes()),
        Probe::new(
            "layer_norm",
            RecipeId::LayerNorm,
            vec![
                Operand::Like(MATRIX),
                Operand::Like(VECTOR),
                Operand::Like(VECTOR),
            ],
        )
        .attributes(&words(1, 3, 1e-5)),
        Probe::new(
            "rms_norm",
            RecipeId::RmsNorm,
            vec![Operand::Like(MATRIX), Operand::Like(VECTOR)],
        )
        .attributes(&words(1, 1, 1e-5)),
        Probe::new(
            "cross_entropy",
            RecipeId::CrossEntropy,
            vec![Operand::Like(MATRIX), Operand::Fixed("i64", ROWS)],
        )
        .attributes(&words(1, (-100i64) as u64, 0.0)),
        Probe::new(
            "scaled_dot_product_attention",
            RecipeId::Attention,
            vec![
                Operand::Like(&[1, 2, 3]),
                Operand::Like(&[1, 2, 3]),
                Operand::Like(&[1, 2, 3]),
            ],
        )
        .attributes(&words(0, 0, 0.0)),
    ]
}

/// The probe's pairs and the tables agree: LibTorch refuses exactly the `LIBTORCH_GAPS` and
/// `REDUCTION_REFUSALS` forward pairs, refuses the backward pass of every other answered pair on a
/// dtype that cannot require a gradient and of the listed backward pairs, and nothing else; the
/// backward pass of an operation whose output carries no gradient is not observed.
#[test]
fn libtorch_acceptance_reductions() {
    let probes = probes();
    let observations = observe_all(&probes);
    let convolutions = observations
        .iter()
        .filter(|entry| entry.operation.starts_with("conv"))
        .count();

    assert_eq!(
        convolutions, 30,
        "two convolutions on the 15 dtypes LibTorch represents"
    );
    assert_eq!(
        observations.len(),
        (probes.len() - 2) * 15 + convolutions,
        "29 operations on 15 dtypes and 2 convolutions on 15 dtypes"
    );

    let listed = |operation: &str, dtype: &str| {
        REDUCTION_REFUSALS
            .iter()
            .find(|entry| entry.operation == operation && entry.dtype == dtype)
    };

    for entry in &observations {
        let (operation, dtype) = (entry.operation, entry.dtype);
        let forward = !libtorch_answers(operation, dtype)
            || listed(operation, dtype).is_some_and(|row| row.forward);
        assert_eq!(
            entry.forward_refused, forward,
            "forward {operation} on {dtype}"
        );

        if dtype == "f32" || dtype == "f64" {
            assert!(!forward, "{operation} must answer on {dtype}");
        }

        // An index or mask output has no autograd graph: the shim returns an empty gradient set for
        // a float operand, so its backward pass is neither an answer nor a refusal to observe.
        if forward || entry.backward == Backward::HostDependent || !output_has_gradient(operation) {
            continue;
        }

        let backward =
            !can_require_grad(dtype) || listed(operation, dtype).is_some_and(|row| row.backward);
        assert_eq!(
            entry.backward == Backward::Refused,
            backward,
            "backward {operation} on {dtype}"
        );
    }

    // Neither table holds a pair the probe did not observe (a stale row).
    let observed = |operation: &str, dtype: &str| {
        observations
            .iter()
            .any(|entry| entry.operation == operation && entry.dtype == dtype)
    };
    for entry in REDUCTION_REFUSALS {
        assert!(observed(entry.operation, entry.dtype), "{entry:?}");
        assert!(
            libtorch_answers(entry.operation, entry.dtype),
            "{entry:?} repeats a gap"
        );
    }

    let names: std::collections::BTreeSet<&str> = probes.iter().map(|probe| probe.name).collect();
    for gap in LIBTORCH_GAPS
        .iter()
        .filter(|gap| names.contains(gap.operation))
    {
        assert!(
            observations
                .iter()
                .any(|entry| entry.operation == gap.operation
                    && entry.dtype == gap.dtype
                    && entry.forward_refused),
            "{gap:?} is stale"
        );
        assert!(
            listed(gap.operation, gap.dtype).is_none(),
            "{gap:?} is listed twice"
        );
    }
}

fn entropy_float(dtype: &str, shape: &[i64], values: &[f64]) -> Packed {
    let identity = FixtureDtype::named(dtype).expect("floating dtype");
    let bytes = match dtype {
        "f64" => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        "f16" | "bf16" => values
            .iter()
            .flat_map(|&value| {
                if dtype == "f16" {
                    train_station::F16::from_f32(value as f32).to_bits()
                } else {
                    train_station::Bf16::from_f32(value as f32).to_bits()
                }
                .to_le_bytes()
            })
            .collect(),
        _ => unreachable!("cross entropy probe dtype"),
    };

    let mut stride = identity.width as i64;
    let mut strides = vec![stride; shape.len()];
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis];
    }

    Packed {
        code: identity.code,
        shape: shape.to_vec(),
        strides,
        bytes,
    }
}

#[test]
fn real_cross_entropy_native_accepts_new_dtypes_and_nonuniform_seeded_vjps() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).expect("shim context");
    for dtype in ["f64", "f16", "bf16"] {
        for reduction in [0, 1, 2] {
            for smoothing in [0.0f64, 0.25] {
                let inputs = [
                    entropy_float(
                        dtype,
                        &[3, 3],
                        &[0.0, 0.25, -0.5, 0.5, -0.25, 1.0, -1.0, 0.75, 0.25],
                    ),
                    packed("i64", &[0, -100, 2]),
                ];

                let attributes =
                    CrossEntropyWords([reduction, (-100i64) as u64, smoothing.to_bits()]).encode();
                let request = (
                    RecipeId::CrossEntropy,
                    inputs.as_slice(),
                    attributes.as_slice(),
                );

                let (code, shape, bytes) = run_shaped_in(&context, request).expect("native loss");
                let expected_shape = if reduction == 0 { vec![3] } else { vec![] };
                assert_eq!(shape, expected_shape, "{dtype}/{reduction}/{smoothing}");
                assert_eq!(code, FixtureDtype::named(dtype).unwrap().code);
                assert_eq!(
                    bytes.len(),
                    shape.iter().product::<i64>() as usize
                        * FixtureDtype::named(dtype).unwrap().width
                );

                let seeds = if reduction == 0 {
                    &[-1.0, 0.25, 1.5][..]
                } else {
                    &[-0.75][..]
                };
                let seed = entropy_float(dtype, &shape, seeds);
                run_vjp_in(&context, request, (&[true, false], &seed)).expect("seeded native VJP");
            }
        }
    }
}

#[test]
fn real_half_sum_default_and_explicit_f32_outputs_preserve_seeded_leaf_gradients() {
    use crate::worker::{
        CaseRequest, EncodedTensor, GradSlot, ProtocolLimits, RunKind, WorkerOutcome,
        probe_native_case,
    };
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).expect("shim context");
    let seed = -0.7503f32;
    for dtype in ["f16", "bf16"] {
        let inputs = [entropy_float(dtype, &[3], &[0.5, 0.25, -0.125])];
        let fixture = Fixture::new(
            vec![StorageBase::typed(
                "input",
                dtype,
                (vec![3], inputs[0].bytes.clone()),
            )],
            vec![FixtureTensor::new(
                "input",
                TensorLayout {
                    shape: vec![3],
                    byte_strides: vec![2],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "input".into(),
                    leaf_id: Some("leaf-input".into()),
                    view_recipe: ViewRecipe::Identity,
                },
            )],
        );

        for explicit_f32 in [false, true] {
            let (name, recipe, attributes, output_dtype, expected) = if explicit_f32 {
                let mut attributes = reduce_attributes(&[]);
                attributes.extend_from_slice(b"\xfff32\x001.0.0");
                (
                    "sum_dims",
                    RecipeId::SumDims,
                    attributes,
                    "f32",
                    0.625f32.to_le_bytes().to_vec(),
                )
            } else {
                (
                    "sum",
                    RecipeId::Sum,
                    Vec::new(),
                    dtype,
                    entropy_float(dtype, &[], &[0.625]).bytes,
                )
            };

            let (code, shape, bytes) =
                run_shaped_in(&context, (recipe, &inputs, &attributes)).unwrap();
            assert_eq!(
                code,
                FixtureDtype::named(output_dtype).unwrap().code,
                "{dtype}/{name}"
            );
            assert!(shape.is_empty(), "{dtype}/{name}");
            assert_eq!(bytes, expected, "{dtype}/{name}");

            // The public worker wire stores a real seed in F32; native autograd takes
            // the actual output precision before broadcasting it to the half leaf.
            let request = CaseRequest::new(
                format!("{dtype}-{name}-seeded-dtype"),
                (name, "1.0.0"),
                (attributes, fixture.encode().unwrap()),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(vec![], seed.to_le_bytes().to_vec()));
            let WorkerOutcome::Checked { outputs, grads, .. } =
                probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap()
            else {
                panic!("native {dtype}/{name} did not return checked results");
            };

            assert_eq!(outputs.len(), 1);
            assert!(outputs[0].shape().is_empty());
            assert_eq!(outputs[0].bytes(), expected);

            let [GradSlot::Defined(gradient)] = grads.as_slice() else {
                panic!("native {dtype}/{name} did not return one leaf gradient");
            };

            assert_eq!(gradient.shape(), [3]);
            assert_eq!(
                gradient.bytes(),
                entropy_float(dtype, &[3], &[f64::from(seed); 3]).bytes
            );
        }
    }
}
