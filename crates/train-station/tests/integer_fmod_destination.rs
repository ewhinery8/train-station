//! In-place `fmod_` on integer, Bool and complex targets, against the LibTorch 2.14
//! `fmod_.Tensor` probe. An integer target accepts every integer or Bool
//! source (a wider integer included, rank-zero or dimensioned), computes the truncated remainder
//! in the promoted dtype and converts once into the target, which never changes a value. A float
//! or complex source is a cast refusal, Bool and complex targets have no kernel, and the shape
//! (including an expansion of the target) is reported before the cast and the zero divisor.
//! Native leaves a partial write after a same-dtype zero divisor; snapshot rebind keeps the
//! target, its aliases and its version unchanged, and that guarantee is preserved.
use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, BuiltinCpuProvider, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Runtime, Tensor,
    U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE, no_grad,
};

/// The integer targets LibTorch implements (Byte, Char, Short, Int, Long).
const NATIVE_TARGETS: [&Dtype; 5] = [&U8_DTYPE, &I8_DTYPE, &I16_DTYPE, &I32_DTYPE, &I64_DTYPE];
/// Every integer width the workspace implements.
const INTEGERS: [&Dtype; 10] = [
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
const REFUSED_SOURCES: [&Dtype; 5] = [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &C64_DTYPE];

fn integer_tensor(values: &[i64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<i64> {
    tensor.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap()
}

/// 7 stored in each element, so a call that leaves the target alone is visible.
fn sevens(shape: &[usize], dtype: &Dtype) -> Tensor {
    integer_tensor(&vec![7; shape.iter().product()], shape, dtype)
}

/// Native accepts every integer or Bool source for the five native targets, and a rank-zero
/// source of any category at most integer; a float or complex source is a cast refusal. Bool
/// and complex targets refuse every source. Each refusal keeps dtype, value and alias.
#[test]
fn permission_follows_the_native_matrix() {
    for target_dtype in NATIVE_TARGETS {
        for source_dtype in NATIVE_TARGETS
            .into_iter()
            .chain([&BOOL_DTYPE])
            .chain(REFUSED_SOURCES)
        {
            for shape in [&[3][..], &[][..]] {
                let mut target = sevens(&[2, 3], target_dtype);
                let alias = target.clone();
                let label = format!("{} {} {shape:?}", target_dtype.name(), source_dtype.name());
                let is_bool = source_dtype.identity() == BOOL_DTYPE.identity();
                let value = if is_bool { 1 } else { 4 };
                let source =
                    integer_tensor(&vec![value; shape.iter().product()], shape, source_dtype);

                let result = target.fmod_(&source);

                if REFUSED_SOURCES.contains(&source_dtype) {
                    assert_eq!(
                        result.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                    assert_eq!(read(&target), [7; 6], "{label}");
                } else {
                    result.expect(&label);
                    // A Bool source is true (1): 7 % 1 = 0.
                    let wanted = if is_bool { 0 } else { 3 };
                    assert_eq!(read(&target), [wanted; 6], "{label}");
                }

                assert_eq!(
                    target.dtype().identity(),
                    target_dtype.identity(),
                    "{label}"
                );
                assert_eq!(read(&alias), [7; 6], "{label}");
            }
        }

        // A rank-zero source of a width LibTorch lacks still follows the dimensioned target.
        for source_dtype in [&U16_DTYPE, &U32_DTYPE, &U64_DTYPE] {
            let mut target = sevens(&[2], target_dtype);
            target
                .fmod_(&integer_tensor(&[4], &[], source_dtype))
                .unwrap();
            assert_eq!(
                read(&target),
                [3, 3],
                "{} {}",
                target_dtype.name(),
                source_dtype.name()
            );
        }
    }

    for target_dtype in [&BOOL_DTYPE, &C64_DTYPE, &C128_DTYPE] {
        for source_dtype in NATIVE_TARGETS
            .into_iter()
            .chain([&BOOL_DTYPE, &C64_DTYPE, &C128_DTYPE])
            .chain(REFUSED_SOURCES)
        {
            for shape in [&[2][..], &[][..]] {
                let mut target = integer_tensor(&[1, 1], &[2], target_dtype);
                let source = integer_tensor(&vec![1; shape.iter().product()], shape, source_dtype);
                let label = format!("{} {} {shape:?}", target_dtype.name(), source_dtype.name());

                assert_eq!(
                    target.fmod_(&source).expect_err(&label).kind(),
                    ErrorKind::Dtype,
                    "{label}"
                );
                assert_eq!(read(&target), [1, 1], "{label}");
            }
        }

        // The refusal is the kernel domain: an empty target is refused too.
        let mut empty = integer_tensor(&[], &[0], target_dtype);
        let source = integer_tensor(&[1], &[], target_dtype);
        assert_eq!(empty.fmod_(&source).unwrap_err().kind(), ErrorKind::Dtype);
    }
}

/// Literal results beside the native probe: promoted computation, the dividend's sign and
/// `MIN % -1 = 0`; the destination conversion never changes a value.
#[test]
fn promoted_remainders_keep_the_dividend_sign_and_convert_once() {
    let mut narrow = integer_tensor(&[-128, 127, 100], &[3], &I8_DTYPE);
    narrow
        .fmod_(&integer_tensor(&[257, -257, 7], &[3], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&narrow), [-128, 127, 2]);

    let mut unsigned = integer_tensor(&[200, 7, 255], &[3], &U8_DTYPE);
    unsigned
        .fmod_(&integer_tensor(&[-3, -2, 256], &[3], &I16_DTYPE))
        .unwrap();
    assert_eq!(read(&unsigned), [2, 1, 255]);

    let mut signs = integer_tensor(&[7, -7, 7, -7, 0, -1, 1], &[7], &I32_DTYPE);
    signs
        .fmod_(&integer_tensor(&[2, 2, -2, -2, 5, 2, -2], &[7], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&signs), [1, -1, 1, -1, 0, -1, 1]);

    let mut minimum = integer_tensor(&[i64::from(i32::MIN), 9], &[2], &I32_DTYPE);
    minimum
        .fmod_(&integer_tensor(&[-1, 4_294_967_297], &[2], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&minimum), [0, 9]);

    // Beyond double precision on the 64-bit width, same dtype.
    let mut long = integer_tensor(
        &[9_007_199_254_740_993, -9_007_199_254_740_993],
        &[2],
        &I64_DTYPE,
    );
    long.fmod_(&integer_tensor(&[2, 2], &[2], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&long), [1, -1]);

    let mut scalar = integer_tensor(&[9, -9, 10, -10], &[2, 2], &I16_DTYPE);
    scalar
        .fmod_(&integer_tensor(&[4], &[], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&scalar), [1, -1, 2, -2]);

    // The widths LibTorch lacks keep exact expectations.
    let mut wide = integer_tensor(&[200, 9], &[2], &U16_DTYPE);
    wide.fmod_(&integer_tensor(&[7, 4], &[2], &U32_DTYPE))
        .unwrap();
    assert_eq!(read(&wide), [4, 1]);
}

/// ATen infers the broadcast first, so a shape that does not broadcast or would expand the
/// target is reported before the cast refusal and the zero divisor, for every target.
#[test]
fn shape_precedes_cast_and_zero_divisor() {
    for target_dtype in INTEGERS
        .into_iter()
        .chain([&BOOL_DTYPE, &C64_DTYPE, &C128_DTYPE])
    {
        for source_dtype in [&I32_DTYPE, &I64_DTYPE, &BOOL_DTYPE, &F32_DTYPE, &C64_DTYPE] {
            for shape in [&[3][..], &[2, 2][..]] {
                let mut target = integer_tensor(&[1, 1], &[2], target_dtype);
                let source = integer_tensor(&vec![0; shape.iter().product()], shape, source_dtype);
                let label = format!("{} {} {shape:?}", target_dtype.name(), source_dtype.name());

                assert_eq!(
                    target.fmod_(&source).expect_err(&label).kind(),
                    ErrorKind::Shape,
                    "{label}"
                );
                assert_eq!(read(&target), [1, 1], "{label}");
            }
        }
    }

    // The cast refusal precedes the zero divisor, which is reached only by an integer source.
    let mut target = sevens(&[2], &I32_DTYPE);
    let zeros = integer_tensor(&[0, 0], &[2], &F32_DTYPE);
    assert_eq!(target.fmod_(&zeros).unwrap_err().kind(), ErrorKind::Dtype);
    let zeros = integer_tensor(&[0, 0], &[2], &I64_DTYPE);
    assert_eq!(
        target.fmod_(&zeros).unwrap_err().kind(),
        ErrorKind::Execution
    );
}

/// An in-place failure publishes nothing: the target, its alias and an earlier snapshot keep
/// their value after a same-dtype or a promoted zero divisor, repeated failures change nothing
/// and the next valid update succeeds. Out of place the failure is deferred to realization.
#[test]
fn zero_divisor_failure_is_transactional_and_recoverable() {
    for dtype in INTEGERS {
        for wide in [false, true] {
            let mut target = integer_tensor(&[7, 8, 10, 12], &[4], dtype);
            let alias = target.clone();
            let divisor_dtype = if wide && dtype.identity() != I128_DTYPE.identity() {
                &I128_DTYPE
            } else {
                dtype
            };
            let divisor = integer_tensor(&[2, 0, 2, 0], &[4], divisor_dtype);
            let label = format!("{} {}", dtype.name(), divisor_dtype.name());

            for _ in 0..2 {
                let error = target.fmod_(&divisor);
                // Unsigned targets promote against a signed divisor only where an integer
                // promotion exists; the failure is then a dtype refusal, never a write.
                let kind = error.expect_err(&label).kind();
                assert!(
                    matches!(kind, ErrorKind::Execution | ErrorKind::Dtype),
                    "{label}"
                );
                assert_eq!(read(&target), [7, 8, 10, 12], "{label}");
                assert_eq!(read(&alias), [7, 8, 10, 12], "{label}");
            }

            target.fmod_(&integer_tensor(&[2; 4], &[4], dtype)).unwrap();
            assert_eq!(read(&target), [1, 0, 0, 0], "{label}");
            assert_eq!(read(&alias), [7, 8, 10, 12], "{label}");
        }
    }

    macro_rules! signed {
        ($($integer:ty),*) => {$({
            let mut target = Tensor::from_slice(&[<$integer>::MIN, 7, <$integer>::MIN]).unwrap();
            let alias = target.clone();
            target.fmod_(&Tensor::from_slice(&[-1 as $integer, -3, -1]).unwrap()).unwrap();
            assert_eq!(target.to_vec::<$integer>().unwrap(), [0, 1, 0]);
            assert_eq!(alias.to_vec::<$integer>().unwrap(), [<$integer>::MIN, 7, <$integer>::MIN]);
        })*};
    }
    signed!(i8, i16, i32, i64, i128);
}

/// A same-dtype failure reports the Execution kind at the lowest zero divisor.
#[test]
fn a_zero_divisor_is_an_execution_error_at_the_lowest_position() {
    for dtype in NATIVE_TARGETS {
        let mut target = sevens(&[2, 3], dtype);
        let divisor = integer_tensor(&[2, 3, 0, 0, 2, 0], &[2, 3], dtype);
        let error = target.fmod_(&divisor).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Execution, "{}", dtype.name());
        assert!(
            error.message().contains("fmod: division by zero"),
            "{error}"
        );
        assert!(error.message().ends_with("index 2"), "{error}");
        assert_eq!(read(&target), [7; 6], "{}", dtype.name());
    }
}

/// A view handle rebinds and the base keeps its value; the broadcast target, rank nine and
/// empty targets follow the probe.
#[test]
fn views_broadcasts_and_empty_targets_follow_the_probe() {
    for dtype in INTEGERS {
        let base = integer_tensor(&[7, 8, 9, 10], &[2, 2], dtype);
        let mut view = base.transpose(0, 1).unwrap();
        let alias = view.clone();
        view.fmod_(&integer_tensor(&[3], &[], &I64_DTYPE)).unwrap();
        assert_eq!(read(&view), [1, 0, 2, 1]);
        assert_eq!(read(&base), [7, 8, 9, 10]);
        assert_eq!(read(&alias), [7, 9, 8, 10]);
        assert!(view.grad().is_none());

        let shape = [2, 1, 3, 1, 2, 1, 1, 1, 1];
        let mut deep = sevens(&shape, dtype);
        deep.fmod_(&integer_tensor(
            &[2, 4],
            &[1, 1, 1, 1, 2, 1, 1, 1, 1],
            dtype,
        ))
        .unwrap();
        assert_eq!(deep.shape(), shape);
        assert_eq!(read(&deep), [1, 3].repeat(6));

        let mut empty = integer_tensor(&[], &[0, 3], dtype);
        empty
            .fmod_(&integer_tensor(&[0, 0, 0], &[3], dtype))
            .unwrap();
        assert_eq!(empty.shape(), [0, 3]);
        let mut rank_zero_zero = integer_tensor(&[], &[0], dtype);
        rank_zero_zero
            .fmod_(&integer_tensor(&[0], &[], dtype))
            .unwrap();

        // Cast is checked on an empty target.
        assert_eq!(
            rank_zero_zero
                .fmod_(&integer_tensor(&[], &[0], &F32_DTYPE))
                .unwrap_err()
                .kind(),
            ErrorKind::Dtype
        );
    }
}

/// An integer tensor cannot be a tracked leaf, and a differentiable float divisor into an integer
/// target is refused without recording a graph or touching either tensor. A tracked complex
/// leaf reports the leaf-mutation refusal before the kernel domain, and `no_grad` reaches the
/// domain refusal.
#[test]
fn gradient_state_is_untouched_by_integer_and_complex_targets() {
    assert!(sevens(&[2], &I32_DTYPE).requires_grad(true).is_err());
    let divisor = Tensor::from_slice(&[2.0_f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let mut target = sevens(&[2], &I32_DTYPE);
    assert_eq!(target.fmod_(&divisor).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(read(&target), [7, 7]);
    assert!(divisor.grad().is_none());
    assert_eq!(divisor.to_vec::<f32>().unwrap(), [2.0, 2.0]);

    let mut leaf = Tensor::from_slice(&[1.0_f32, 2.0])
        .unwrap()
        .cast(&C64_DTYPE)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let source = Tensor::from_slice(&[2.0_f32, 2.0])
        .unwrap()
        .cast(&C64_DTYPE)
        .unwrap();
    assert_eq!(leaf.fmod_(&source).unwrap_err().kind(), ErrorKind::Gradient);
    {
        let _guard = no_grad();
        assert_eq!(leaf.fmod_(&source).unwrap_err().kind(), ErrorKind::Dtype);
    }
}

/// The promoted in-place computation runs on the forced portable integer schedule with inputs
/// built inside the forcing runtime; one, two and four workers give identical bits and the same
/// lowest-position failure, and a failed call leaves the target as it was.
#[test]
fn forced_portable_schedules_agree_for_a_promoted_in_place_update() {
    let mut schedules = vec![("serial-scalar-cleanup", 1)];
    if cfg!(feature = "parallel") {
        // A three-core host (a macOS ARM64 runner) grants no team of four.
        let probe = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .build()
            .unwrap();
        let granted = probe.cpu_executor().client_worker_limit(probe.cpu_client());
        schedules.extend(
            [("team2-scalar-cleanup", 2), ("team4-scalar-cleanup", 4)]
                .into_iter()
                .filter(|&(_, workers)| workers as usize <= granted),
        );
    }
    let mut baseline = None;
    for (schedule, workers) in schedules {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_trace_limit(16)
            .dispatch_mode(DispatchMode::force_schedule(
                ("fmod_int_cpu_portable", "1.0.0"),
                (schedule, workers),
            ))
            .build()
            .unwrap();

        runtime.enter(|| {
            let count = 100_003;
            let values: Vec<i32> = (0..count).map(|index| (index % 31) as i32 - 15).collect();
            let mut target = Tensor::from_slice(&values).unwrap();
            let divisor = Tensor::from_slice(&vec![3_i64; count]).unwrap();

            target.fmod_(&divisor).unwrap();
            let output = target.to_vec::<i32>().unwrap();
            assert_eq!(
                output,
                values.iter().map(|value| value % 3).collect::<Vec<_>>()
            );

            let paths: Vec<_> = runtime
                .selected_paths()
                .into_iter()
                .filter(|path| path.name == "fmod_int_cpu_portable")
                .collect();
            assert_eq!(paths.len(), 1, "{paths:?}");
            assert_eq!(paths[0].workers(), workers);

            if let Some(baseline) = &baseline {
                assert_eq!(&output, baseline);
            } else {
                baseline = Some(output);
            }

            let mut zeros = vec![3_i64; count];
            zeros[60_000] = 0;
            zeros[99_000] = 0;
            let error = target
                .fmod_(&Tensor::from_slice(&zeros).unwrap())
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Execution);
            assert!(error.to_string().ends_with("index 60000"), "{error}");
            assert_eq!(target.to_vec::<i32>().unwrap(), baseline.clone().unwrap());
        });
    }
}
