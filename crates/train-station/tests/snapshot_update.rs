//! `cast`/`cast_with` pair, identity and failure contracts, and the snapshot
//! updates `copy_` and `fill_` (every refusal, view, special bit, alias and gradient case).
use train_station::dtype::{DtypeCaps, DtypeIdentity, DtypeSpec};
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bool, BuiltinCpuProvider, C64, C64_DTYPE, C128_DTYPE, CastMode,
    CastOptions, Dtype, ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, I128_DTYPE, Runtime, Tensor, TensorOptions, U8_DTYPE, U16_DTYPE,
    U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

const DTYPES: [&Dtype; 17] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
    &BOOL_DTYPE,
    &I8_DTYPE,
    &I16_DTYPE,
    &I32_DTYPE,
    &I64_DTYPE,
    &I128_DTYPE,
    &U8_DTYPE,
    &U16_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &U128_DTYPE,
];

const SHAPES: [&[usize]; 5] = [
    &[],
    &[0],
    &[2, 0, 3],
    &[3, 4],
    &[2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
];

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn tracked(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

mod cast {
    use super::*;

    #[test]
    fn every_builtin_pair_keeps_shape_and_zero_at_empty_scalar_and_rank_ten() {
        for shape in SHAPES {
            for source in DTYPES {
                let zeros = Tensor::zeros_with(shape, TensorOptions::new(source)).unwrap();
                for target in DTYPES {
                    let cast = zeros.cast(target).unwrap();
                    assert_eq!(cast.dtype().identity(), target.identity());
                    assert_eq!(cast.shape(), shape);

                    // Saturate never fails; a zero of any dtype tests false, so this also
                    // evaluates the pair's own result.
                    let flags = cast
                        .cast_with(
                            &BOOL_DTYPE,
                            CastOptions {
                                mode: CastMode::Saturate,
                            },
                        )
                        .unwrap()
                        .to_vec::<Bool>()
                        .unwrap();
                    assert_eq!(flags, vec![Bool(0); shape.iter().product()]);
                }
            }
        }
    }

    #[test]
    fn the_same_identity_returns_the_handle_and_a_conflicting_descriptor_is_refused() {
        let leaf = tracked(&[1.0, -0.0, f32::NAN]);
        let same = leaf.cast(&F32_DTYPE).unwrap();

        assert_eq!(
            leaf.host_read::<f32>().unwrap().as_ref().as_ptr(),
            same.host_read::<f32>().unwrap().as_ref().as_ptr()
        );

        same.sum().unwrap().backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [1.0; 3]);

        // The F32 identity with another representation never reuses the F32 handle.
        let lookalike = Dtype::try_new(DtypeSpec {
            identity: F32_DTYPE.identity(),
            width: 8,
            alignment: 8,
            element_stride: 8,
            caps: F32_DTYPE.caps(),
            zero: &[0; 8],
        })
        .unwrap();

        for mode in [CastMode::Exact, CastMode::Truncate, CastMode::Saturate] {
            let error = leaf
                .cast_with(&lookalike, CastOptions { mode })
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Dtype);
        }

        // A new identity outside the catalog and a lookalike of another built-in are refused
        // for the same reason, from every source dtype.
        let outsider = Dtype::try_new(DtypeSpec {
            identity: DtypeIdentity {
                name: "outsider",
                version: "1.0.0",
            },
            width: 4,
            alignment: 4,
            element_stride: 4,
            caps: DtypeCaps {
                host_native: true,
                real_float: true,
                complex: false,
                integer: false,
                boolean: false,
            },
            zero: &[0; 4],
        })
        .unwrap();

        for source in DTYPES {
            let zeros = Tensor::zeros_with(&[2], TensorOptions::new(source)).unwrap();
            assert_eq!(
                zeros.cast(&outsider).err().unwrap().kind(),
                ErrorKind::Dtype
            );
            assert_eq!(
                zeros.cast(&lookalike).err().unwrap().kind(),
                ErrorKind::Dtype
            );
        }

        // The refusals left the leaf and its gradient usable.
        assert_eq!(bits(&leaf)[..2], [1.0f32.to_bits(), (-0.0f32).to_bits()]);
    }

    #[test]
    fn a_rejected_value_publishes_nothing_and_the_source_converts_again_in_every_mode() {
        let source = Tensor::from_slice(&[1.0f32, 2.5, -3.0]).unwrap();
        for _ in 0..2 {
            let exact = source.cast(&I32_DTYPE).unwrap();
            assert_eq!(
                exact.to_vec::<i32>().map(|_| ()).unwrap_err().kind(),
                ErrorKind::Execution
            );

            // The failed result stays failed; it never turns into a partial value.
            assert!(exact.to_vec::<i32>().is_err());

            let truncated = source
                .cast_with(
                    &I32_DTYPE,
                    CastOptions {
                        mode: CastMode::Truncate,
                    },
                )
                .unwrap();
            assert_eq!(truncated.to_vec::<i32>().unwrap(), [1, 2, -3]);
        }

        let saturated = Tensor::from_slice(&[f32::NAN, 3.0e9, -3.0e9])
            .unwrap()
            .cast_with(
                &I32_DTYPE,
                CastOptions {
                    mode: CastMode::Saturate,
                },
            )
            .unwrap();
        assert_eq!(saturated.to_vec::<i32>().unwrap(), [0, i32::MAX, i32::MIN]);
        assert_eq!(source.to_vec::<f32>().unwrap(), [1.0, 2.5, -3.0]);
    }

    #[test]
    fn a_complex_source_keeps_exact_f32_bits_through_a_real_widening_round_trip() {
        let values = [
            C64::new(f32::from_bits(0x7fc0_0001), -0.0),
            C64::new(1.0e-45, f32::INFINITY),
        ];
        let wide = Tensor::from_slice(&values)
            .unwrap()
            .cast(&C128_DTYPE)
            .unwrap();
        let back = wide.cast(&C64_DTYPE).unwrap().to_vec::<C64>().unwrap();

        for (left, right) in values.iter().zip(&back) {
            assert_eq!(left.re.to_bits(), right.re.to_bits());
            assert_eq!(left.im.to_bits(), right.im.to_bits());
        }
    }
}

mod copy {
    use super::*;

    const SPECIAL: [f32; 6] = [
        f32::from_bits(0x7fc0_0001),
        -0.0,
        0.0,
        1.0e-45,
        f32::INFINITY,
        f32::MIN,
    ];

    #[test]
    fn shape_and_runtime_refusals_keep_the_destination_and_dtype_conversion_succeeds() {
        let mut target = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
        let before = target.clone();
        let shape = Tensor::from_slice(&[9.0f32, 9.0]).unwrap();
        assert_eq!(target.copy_(&shape).unwrap_err().kind(), ErrorKind::Shape);

        let other = runtime().enter(|| Tensor::from_slice(&[9.0f32, 9.0, 9.0]).unwrap());
        assert_eq!(
            target.copy_(&other).unwrap_err().kind(),
            ErrorKind::Execution
        );

        assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
        assert_eq!(before.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);

        // An incompatible broadcast is refused even when conversion is available.
        let both = Tensor::from_slice(&[9i32, 9]).unwrap();
        assert_eq!(target.copy_(&both).unwrap_err().kind(), ErrorKind::Shape);
        target
            .copy_(&Tensor::from_slice(&[9i32, 8, 7]).unwrap())
            .unwrap();
        assert_eq!(target.to_vec::<f32>().unwrap(), [9.0, 8.0, 7.0]);
        assert_eq!(before.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn f32_snapshot_keeps_special_bits_at_every_shape_and_takes_each_view_in_logical_order() {
        for shape in SHAPES {
            let count: usize = shape.iter().product();
            let values: Vec<f32> = (0..count).map(|index| SPECIAL[index % 6]).collect();
            let source = Tensor::from_iter(values.clone(), shape).unwrap();
            let mut target = Tensor::zeros(shape).unwrap();
            let old = target.clone();

            target.copy_(&source).unwrap();
            assert_eq!(target.shape(), shape);
            assert_eq!(
                bits(&target),
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert!(target.layout().is_contiguous());

            // A snapshot: the earlier handle still sees the old values, and the source
            // handle is unchanged and independent of the destination's storage.
            assert_eq!(bits(&old), vec![0; count]);

            let mut source = source;
            source.fill_(7.0).unwrap();
            assert_eq!(
                bits(&target),
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        let base = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let mut target = Tensor::zeros(&[3, 2]).unwrap();
        target.copy_(&base.transpose(0, 1).unwrap()).unwrap();
        assert_eq!(
            target.to_vec::<f32>().unwrap(),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );

        let row = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
        let mut grid = Tensor::zeros(&[2, 3]).unwrap();
        grid.copy_(&row.unsqueeze(0).unwrap().expand(&[2, 3]).unwrap())
            .unwrap();
        assert_eq!(
            grid.to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        );

        // A strided destination becomes the packed result and its base is untouched.
        let mut view = base.transpose(0, 1).unwrap();
        view.copy_(&Tensor::zeros(&[3, 2]).unwrap()).unwrap();
        assert!(view.layout().is_contiguous());
        assert_eq!(view.to_vec::<f32>().unwrap(), [0.0; 6]);
        assert_eq!(
            base.to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn bool_and_every_integer_width_copy_their_extremes_and_empty_shapes() {
        let mut flags = Tensor::from_bool_slice(&[false, true, false]).unwrap();
        flags
            .copy_(&Tensor::from_bool_slice(&[true, true, false]).unwrap())
            .unwrap();

        assert_eq!(flags.to_vec::<Bool>().unwrap(), [Bool(1), Bool(1), Bool(0)]);

        macro_rules! integers {
            ($($ty:ty),*) => {$(
                let mut target = Tensor::from_slice(&[0 as $ty; 3]).unwrap();
                target
                    .copy_(&Tensor::from_slice(&[<$ty>::MIN, 1, <$ty>::MAX]).unwrap())
                    .unwrap();
                assert_eq!(target.to_vec::<$ty>().unwrap(), [<$ty>::MIN, 1, <$ty>::MAX]);
                let mut empty = Tensor::from_slice::<$ty>(&[]).unwrap();
                empty.copy_(&Tensor::from_slice::<$ty>(&[]).unwrap()).unwrap();
                assert_eq!(empty.shape(), &[0]);
            )*};
        }

        integers!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);
    }

    #[test]
    fn f64_half_and_complex_copy_and_the_materializer_still_packs_f64_and_half() {
        for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &C64_DTYPE, &C128_DTYPE] {
            let mut target = Tensor::zeros_with(&[2, 3], TensorOptions::new(dtype)).unwrap();
            let source = Tensor::from_slice(&[1u8, 2, 3])
                .unwrap()
                .cast(dtype)
                .unwrap();
            target.copy_(&source).unwrap();

            assert_eq!(target.shape(), &[2, 3]);
            assert_eq!(target.dtype().identity(), dtype.identity());
            assert_eq!(
                target.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
            );
        }

        let wide = Tensor::from_iter([1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let packed = wide.transpose(0, 1).unwrap().contiguous().unwrap();
        assert_eq!(packed.to_vec::<f64>().unwrap(), [1.0, 3.0, 2.0, 4.0]);

        let half = Tensor::from_iter(
            [F16(0x3c00), F16(0x4000), F16(0x4200), F16(0x4400)],
            &[2, 2],
        )
        .unwrap();
        let packed = half.transpose(0, 1).unwrap().contiguous().unwrap();
        assert_eq!(
            packed.to_vec::<F16>().unwrap(),
            [F16(0x3c00), F16(0x4200), F16(0x4000), F16(0x4400)]
        );
    }

    #[test]
    fn the_gradient_reaches_only_the_source_and_a_leaf_destination_is_refused() {
        let source = tracked(&[1.0, 2.0, 3.0]);
        let mut target = Tensor::zeros(&[3]).unwrap();

        target.copy_(&source).unwrap();
        target
            .mul(&target)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        assert_eq!(
            source.grad().unwrap().to_vec::<f32>().unwrap(),
            [2.0, 4.0, 6.0]
        );

        // A non-leaf destination's history is replaced: only the source receives gradient.
        let origin = tracked(&[5.0, 5.0, 5.0]);
        let mut derived = origin.mul(&origin).unwrap();
        let second = tracked(&[1.0, 1.0, 1.0]);

        derived.copy_(&second).unwrap();
        derived.sum().unwrap().backward().unwrap();

        assert_eq!(second.grad().unwrap().to_vec::<f32>().unwrap(), [1.0; 3]);
        assert!(origin.grad().is_none());

        let mut leaf = tracked(&[1.0, 2.0, 3.0]);
        let error = leaf.copy_(&Tensor::zeros(&[3]).unwrap()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Gradient);
        assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
    }
}

mod fill {
    use super::*;

    #[test]
    fn special_values_fill_every_logical_element_at_every_shape_class() {
        for shape in SHAPES {
            let count: usize = shape.iter().product();
            for value in [
                f32::from_bits(0x7fc0_0001),
                -0.0,
                0.0,
                1.0e-45,
                f32::NEG_INFINITY,
                f32::MAX,
            ] {
                let mut target = Tensor::ones(shape).unwrap();
                let old = target.clone();

                target.fill_(value).unwrap();

                assert_eq!(target.shape(), shape);
                assert_eq!(bits(&target), vec![value.to_bits(); count]);
                assert_eq!(bits(&old), vec![1.0f32.to_bits(); count]);
            }
        }
    }

    #[test]
    fn a_view_destination_becomes_a_packed_tensor_and_never_writes_its_base() {
        let base = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let mut transposed = base.transpose(0, 1).unwrap();

        transposed.fill_(-0.0).unwrap();

        assert!(transposed.layout().is_contiguous());
        assert_eq!(bits(&transposed), vec![(-0.0f32).to_bits(); 6]);

        let mut broadcast = Tensor::scalar(2.0f32).unwrap().expand(&[2, 2]).unwrap();
        broadcast.fill_(8.0).unwrap();
        assert_eq!(broadcast.shape(), &[2, 2]);
        assert_eq!(broadcast.to_vec::<f32>().unwrap(), [8.0; 4]);

        assert_eq!(
            base.to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn fill_preserves_every_destination_dtype_and_its_alias() {
        for dtype in DTYPES {
            let mut target = Tensor::zeros_with(&[3], TensorOptions::new(dtype)).unwrap();
            let alias = target.clone();

            target.fill_(1.0).unwrap();

            assert_eq!(target.dtype().identity(), dtype.identity());
            assert_eq!(target.shape(), &[3]);
            assert_eq!(
                target.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
                [1.0; 3]
            );
            assert_eq!(
                alias.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
                [0.0; 3]
            );
        }
    }

    #[test]
    fn filling_a_non_leaf_has_a_defined_zero_gradient_and_a_leaf_is_refused() {
        let origin = tracked(&[3.0, 3.0]);
        let mut derived = origin.mul(&origin).unwrap();

        derived.fill_(4.0).unwrap();
        let weight = tracked(&[2.0, 5.0]);
        derived
            .mul(&weight)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        assert_eq!(weight.grad().unwrap().to_vec::<f32>().unwrap(), [4.0, 4.0]);
        assert_eq!(origin.grad().unwrap().to_vec::<f32>().unwrap(), [0.0; 2]);

        let mut leaf = tracked(&[1.0, 2.0]);
        assert_eq!(leaf.fill_(0.0).unwrap_err().kind(), ErrorKind::Gradient);
        assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    }
}
