//! Downstream inference and derivatives use only the public shape vocabulary.

use train_station::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{DEFAULT_KERNEL_PRIORITY, KernelIdentity, KernelSpec};
use train_station::kernels::{AddCpuScalarKernel, SumDimsCpuScalarKernel};
use train_station::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
    shape::{
        ReducedShape, attention_shape, broadcast_shapes, is_valid_shape, normalization_shape,
        wrap_dim,
    },
};
use train_station::runtime::{CPU_DEVICE, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    AttentionOptions, BuiltinCpuProvider, ErrorKind, F32_DTYPE, GradientOptions, ReduceOptions,
    Runtime, Tensor, TensorError,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct BroadcastAdd;

#[derive(Clone, Debug, Eq, PartialEq)]
struct DimsSum(ReduceOptions);

impl Operation for BroadcastAdd {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let [left, right] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "broadcast add requires two inputs",
            ));
        };

        let shape = broadcast_shapes(&[left.shape(), right.shape()])?;

        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(&shape, 4)?,
            CPU_DEVICE,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for BroadcastAdd {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);

    fn vjp(_: &(), saved: &[SavedValue], seeds: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        saved
            .iter()
            .map(|input| seeds[0].sum_to_size(input.layout().shape()))
            .collect()
    }
}

impl Operation for DimsSum {
    type Attributes = ReduceOptions;
    type Output = Tensor;

    fn attributes(&self) -> &ReduceOptions {
        &self.0
    }

    fn infer(
        options: &ReduceOptions,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "dims sum requires one input",
            ));
        };

        let reduced = ReducedShape::prepare(input.shape(), options)?;

        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(reduced.output_shape(), 4)?,
            CPU_DEVICE,
        )))
    }

    fn key(_: &ReduceOptions) -> Option<OperationKey> {
        None
    }
}

impl Differentiation for DimsSum {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        options: &ReduceOptions,
        saved: &[SavedValue],
        seeds: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let shape = saved[0].layout().shape();
        let reduced = ReducedShape::prepare(shape, options)?;
        let mut seed = seeds[0].clone();

        if !reduced.keepdim() {
            for &axis in reduced.reduced() {
                seed = seed.unsqueeze(axis as isize)?;
            }
        }

        Ok(vec![seed.expand(shape)?])
    }
}

fn runtime() -> Runtime {
    const DTYPES: &[train_station::dtype::DtypeIdentity] = &[F32_DTYPE.identity()];
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let provider = ProviderIdentity::of::<BroadcastAdd>("1");

    let spec = |name, arity| OperationSpec {
        identity: OperationIdentity { name, version: "1" },
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(DTYPES),
            devices: DeviceDomain::OneOf(&[CPU_DEVICE]),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(arity),
        aliases: &[OutputAlias::Fresh],
    };

    let binary = spec("extension_broadcast", 2);
    let reduction = spec("extension_reduction", 1);

    let kernel = |operation, name| KernelSpec {
        operation,
        identity: KernelIdentity { name, version: "1" },
        priority: DEFAULT_KERNEL_PRIORITY,
        provider,
    };

    builder.register_operation::<BroadcastAdd>(binary).unwrap();
    builder.register_operation::<DimsSum>(reduction).unwrap();
    // Reuse public scalar kernels; only inference and differentiation are authored here.
    builder
        .register_kernel(
            kernel(binary.identity, "extension_broadcast_cpu"),
            AddCpuScalarKernel,
        )
        .unwrap();
    builder
        .register_kernel(
            kernel(reduction.identity, "extension_reduction_cpu"),
            SumDimsCpuScalarKernel,
        )
        .unwrap();

    builder.register_differentiation::<BroadcastAdd>().unwrap();
    builder.register_differentiation::<DimsSum>().unwrap();

    builder.build().unwrap()
}

fn ramp(shape: &[usize]) -> Tensor {
    let count = shape.iter().product();
    Tensor::from_iter((0..count).map(|index| index as f32 + 1.0), shape).unwrap()
}

fn compare(output: &Tensor, expected: &Tensor, inputs: &[&Tensor]) {
    assert_eq!(output.shape(), expected.shape());
    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        expected.to_vec::<f32>().unwrap()
    );

    let seed = ramp(output.shape());
    let gradients = |output| {
        Tensor::gradients(
            &[output],
            inputs,
            GradientOptions::new()
                .with_seeds(vec![seed.clone()])
                .with_create_graph(false),
        )
        .unwrap()
    };

    for (actual, expected) in gradients(output).into_iter().zip(gradients(expected)) {
        let actual = actual.expect("extension gradient");
        let expected = expected.expect("builtin gradient");

        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(
            actual.to_vec::<f32>().unwrap(),
            expected.to_vec::<f32>().unwrap()
        );
    }
}

#[test]
fn downstream_broadcast_matches_add_forward_and_seeded_backward() {
    runtime().enter(|| {
        for (left, right) in [
            (&[][..], &[][..]),
            (&[2, 3], &[3]),
            (&[2, 1, 3], &[4, 1]),
            (&[0, 3], &[1, 3]),
            (&[2, 0, 3], &[3]),
            (&[1, 1, 1, 1, 1, 1, 1, 1, 2], &[2]),
        ] {
            let left = ramp(left).requires_grad(true).unwrap();
            let right = ramp(right).requires_grad(true).unwrap();
            let output = left.apply_inputs(BroadcastAdd, &[&right]).unwrap();
            compare(&output, &left.add(&right).unwrap(), &[&left, &right]);
        }

        let left = ramp(&[2, 3]);
        let right = ramp(&[2, 2]);

        assert_eq!(
            left.apply_inputs(BroadcastAdd, &[&right])
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
        assert_eq!(left.add(&right).unwrap_err().kind(), ErrorKind::Shape);
    });
}

#[test]
fn downstream_reduction_matches_sum_dims_forward_and_seeded_backward() {
    runtime().enter(|| {
        for shape in [&[][..], &[2, 3], &[0, 3], &[2, 0, 3]] {
            let input = ramp(shape).requires_grad(true).unwrap();
            for dims in [
                vec![],
                vec![-1],
                vec![0],
                vec![0, -1],
                vec![0, -2],
                vec![0, 0],
                vec![4],
                vec![-5],
            ] {
                for keepdim in [false, true] {
                    let options = ReduceOptions::new(dims.clone(), keepdim);
                    let output = input.apply(DimsSum(options.clone()));
                    let expected = input.sum_dims(&options);
                    match (output, expected) {
                        (Ok(output), Ok(expected)) => compare(&output, &expected, &[&input]),
                        (Err(actual), Err(expected)) => assert_eq!(actual.kind(), expected.kind()),
                        pair => panic!("shape {shape:?}, options {options:?}: {pair:?}"),
                    }
                }
            }
        }

        assert_eq!(wrap_dim(-1, 3).unwrap(), 2);
        assert_eq!(wrap_dim(-1, 0).unwrap(), 0);
        assert_eq!(wrap_dim(3, 3).unwrap_err().kind(), ErrorKind::Index);
    });
}

#[test]
fn nary_broadcast_resolves_empty_axes_before_geometry() {
    let huge = usize::MAX;
    for shapes in [
        [&[huge, 1][..], &[1, huge], &[0, 1]],
        [&[0, 1][..], &[huge, 1], &[1, huge]],
    ] {
        // A zero cannot broadcast with a non-singleton on the same axis.
        assert_eq!(
            broadcast_shapes(&shapes).unwrap_err().kind(),
            ErrorKind::Shape
        );
    }

    let shape = broadcast_shapes(&[&[1, huge, 1], &[1, 1, huge], &[0, 1, 1]]).unwrap();
    assert_eq!(shape, [0, huge, huge]);
    assert!(is_valid_shape(&shape, 4));
    assert!(!is_valid_shape(&[huge, huge], 4));
    assert!(!is_valid_shape(&[], 0));
    assert_eq!(broadcast_shapes(&[]).unwrap(), Vec::<usize>::new());
    assert_eq!(
        broadcast_shapes(&[&[0], &[2]]).unwrap_err().kind(),
        ErrorKind::Shape
    );
}

#[test]
fn reduced_shape_preserves_empty_and_scalar_domains() {
    let scalar = ReducedShape::prepare(&[], &ReduceOptions::new([-1isize], true)).unwrap();
    assert_eq!(scalar.output_shape(), &[] as &[usize]);
    assert_eq!((scalar.output_count(), scalar.reduced_extent()), (1, 1));
    assert!(!scalar.empty_domain());

    let empty = ReducedShape::prepare(&[0, 3], &ReduceOptions::new([0isize], false)).unwrap();
    assert_eq!(empty.kept(), &[1]);
    assert_eq!(empty.output_shape(), &[3]);
    assert!(empty.empty_domain());

    let no_outputs = ReducedShape::prepare(
        &[0, usize::MAX, usize::MAX],
        &ReduceOptions::new([1isize, 2], false),
    )
    .unwrap();
    assert_eq!(no_outputs.output_count(), 0);
    assert_eq!(no_outputs.reduced_extent(), usize::MAX);
    assert!(!no_outputs.empty_domain());
}

#[test]
fn normalization_shape_refusals_match_every_supported_dtype() {
    for dtype in [
        &train_station::F32_DTYPE,
        &train_station::F64_DTYPE,
        &train_station::F16_DTYPE,
        &train_station::BF16_DTYPE,
        &train_station::C64_DTYPE,
        &train_station::C128_DTYPE,
    ] {
        let input = ramp(&[2, 3]).cast(dtype).unwrap();

        for normalized in [&[][..], &[2], &[1, 2, 3]] {
            assert_eq!(
                normalization_shape(input.shape(), normalized, [])
                    .unwrap_err()
                    .kind(),
                ErrorKind::Shape
            );
            assert_eq!(
                input.rms_norm(normalized, None).unwrap_err().kind(),
                ErrorKind::Shape
            );
            if !dtype.caps().complex {
                assert_eq!(
                    input.layer_norm(normalized, None, None).unwrap_err().kind(),
                    ErrorKind::Shape
                );
            }
        }

        let weight = ramp(&[1, 3]).cast(dtype).unwrap();
        assert_eq!(
            normalization_shape(input.shape(), &[3], [weight.shape()])
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
        assert_eq!(
            input.rms_norm(&[3], Some(&weight)).unwrap_err().kind(),
            ErrorKind::Shape
        );

        if !dtype.caps().complex {
            assert_eq!(
                input
                    .layer_norm(&[3], Some(&weight), None)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Shape
            );
        }

        assert_eq!(
            normalization_shape(input.shape(), &[3], [&[3][..]]).unwrap(),
            &[2, 3]
        );
    }
}

#[test]
fn attention_shape_agrees_across_dtype_and_gqa_routes() {
    for dtype in [
        &train_station::F32_DTYPE,
        &train_station::F64_DTYPE,
        &train_station::F16_DTYPE,
        &train_station::BF16_DTYPE,
    ] {
        for gqa in [false, true] {
            let options = AttentionOptions::new().with_enable_gqa(gqa);
            let query = ramp(&[2, 2, 3, 4]).cast(dtype).unwrap();
            let key = ramp(&[2, 2, 5, 4]).cast(dtype).unwrap();
            let value = ramp(&[2, 2, 5, 6]).cast(dtype).unwrap();

            let expected =
                attention_shape((query.shape(), key.shape(), value.shape()), None, gqa).unwrap();
            assert_eq!(expected, [2, 2, 3, 6]);

            let output = query
                .scaled_dot_product_attention_with(&key, &value, None, options)
                .unwrap();
            assert_eq!(output.shape(), expected);
            output.eval().unwrap();

            let mask = ramp(&[2]).cast(dtype).unwrap();
            let helper = attention_shape(
                (query.shape(), key.shape(), value.shape()),
                Some(mask.shape()),
                gqa,
            )
            .unwrap_err();
            let actual = query
                .scaled_dot_product_attention_with(&key, &value, Some(&mask), options)
                .unwrap_err();

            assert_eq!(actual.kind(), helper.kind());
            assert_eq!(actual.kind(), ErrorKind::Shape);

            let bad_key = ramp(&[2, 2, 5, 7]).cast(dtype).unwrap();
            assert_eq!(
                attention_shape((query.shape(), bad_key.shape(), value.shape()), None, gqa)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Shape
            );
            assert_eq!(
                query
                    .scaled_dot_product_attention_with(&bad_key, &value, None, options)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Shape
            );
        }
    }
}

#[test]
fn empty_attention_shape_skips_unused_geometry_across_dtype_routes() {
    for dtype in [
        &train_station::F32_DTYPE,
        &train_station::F64_DTYPE,
        &train_station::F16_DTYPE,
        &train_station::BF16_DTYPE,
    ] {
        for gqa in [false, true] {
            let options = AttentionOptions::new().with_enable_gqa(gqa);
            let query = ramp(&[2, 3, 0, 4]).cast(dtype).unwrap();
            let key = ramp(&[2, 2, 5, 7]).cast(dtype).unwrap();
            let value = ramp(&[2, 2, 6, 8]).cast(dtype).unwrap();
            let mask = ramp(&[9]).cast(dtype).unwrap();

            let expected = attention_shape(
                (query.shape(), key.shape(), value.shape()),
                Some(mask.shape()),
                gqa,
            )
            .unwrap();
            assert_eq!(expected, [2, 3, 0, 8]);

            let output = query
                .scaled_dot_product_attention_with(&key, &value, Some(&mask), options)
                .unwrap();
            assert_eq!(output.shape(), expected);
            output.eval().unwrap();
        }
    }
}
