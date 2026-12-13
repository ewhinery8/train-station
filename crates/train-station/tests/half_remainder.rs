//! Half floor `remainder` consumers: the in-place snapshot form and `%=`, their failed-call and
//! gradient state, bitwise invariance of every forced ISA entry and worker budget over the layout
//! classes against the once-narrowed F32 remainder, and the fused and unfused forms of the same
//! remainder.
use train_station::kernel::DispatchMode;
use train_station::operation::TensorSpec;
use train_station::ops::Remainder;
use train_station::plan::Fusion;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BackwardOptions, Bf16, BuiltinCpuProvider, C64_DTYPE, Dtype, ErrorKind, F16,
    F16_DTYPE, F32_DTYPE, Runtime, SliceRange, Tensor,
};

const HALVES: [&Dtype; 2] = [&F16_DTYPE, &BF16_DTYPE];

fn half(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

/// The exact bit patterns of a half tensor, with every NaN folded to one pattern.
fn bits(tensor: &Tensor) -> Vec<u16> {
    let canonical = |word: u16, nan: bool, quiet: u16| if nan { quiet } else { word };
    if tensor.dtype().identity() == F16_DTYPE.identity() {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| canonical(value.0, value.to_f32().is_nan(), 0x7e00))
            .collect()
    } else {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .iter()
            .map(|value| canonical(value.0, value.to_f32().is_nan(), 0x7fc0))
            .collect()
    }
}

fn kernel_names() -> Vec<&'static str> {
    let features = CpuFeatures::detect();
    let mut names = vec!["remainder_cpu_scalar"];
    if features.sse2() {
        names.push("remainder_cpu_sse");
    }
    if features.avx2() && features.fma() {
        names.push("remainder_cpu_avx2");
    }
    if features.avx512f() && features.fma() {
        names.push("remainder_cpu_avx512");
    }
    names
}

fn forced(kernel: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(train_station::runtime::CpuFeatures::ALL)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// The panic message of `call`, which must panic.
fn panic_text(call: impl FnOnce()) -> String {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_err();

    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .unwrap()
}

/// An in-place call and `%=` keep the half, rebind a snapshot and leave earlier aliases
/// untouched; their value equals the out-of-place remainder for a same-half, broadcast, rank-zero
/// F32 and rank-zero integer divisor.
#[test]
fn in_place_remainder_keeps_the_half_and_rebinds_a_snapshot() {
    for dtype in HALVES {
        let dividend = [7.5, -2.0, 0.3, 1e-5, 65_000.0, -0.0];
        let rows = half(&dividend, &[3, 2], dtype);
        let divisors = [
            half(&[2.0, -0.7, 3.3, 0.1, 5.5, 1.0], &[3, 2], dtype),
            half(&[2.5, -0.9], &[1, 2], dtype),
            half(&[0.1], &[], &F32_DTYPE),
            Tensor::from_slice(&[3i32]).unwrap().reshape(&[]).unwrap(),
        ];

        for divisor in &divisors {
            let expected = rows.remainder(divisor).unwrap();
            assert_eq!(expected.dtype().identity(), dtype.identity());
            assert_eq!(bits(&(&rows % divisor)), bits(&expected));

            let mut target = rows.clone();
            let alias = target.clone();
            target.remainder_(divisor).unwrap();

            assert_eq!(target.dtype().identity(), dtype.identity());
            assert_eq!(target.shape(), [3, 2]);
            assert_eq!(bits(&target), bits(&expected));
            assert_eq!(bits(&alias), bits(&rows));

            let mut operator = rows.clone();
            operator %= divisor;
            assert_eq!(bits(&operator), bits(&expected));
            let mut owned = rows.clone();
            owned %= divisor.clone();
            assert_eq!(bits(&owned), bits(&expected));
        }
    }
}

/// A call that promotes past the half, expands the target or cannot run leaves the handle, its
/// aliases and the gradient state as they were, and the handle serves the next call; `%=` and
/// `%` panic with the error text of the method.
#[test]
fn a_failed_in_place_remainder_leaves_the_handle_aliases_and_gradients_unchanged() {
    for dtype in HALVES {
        let other = if dtype.identity() == F16_DTYPE.identity() {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };
        let mut target = half(&[7.5, -2.0, 3.0], &[3], dtype);
        let alias = target.clone();
        let before = bits(&target);

        // A dimensioned F32 divisor or the other half promotes the result past the half; ATen's
        // `canCast` lets a real float target take it and round the remainder once, so the
        // in-place form (and `%=`) accepts it. Only the shape refusals remain.
        let wider = [
            half(&[2.0, 2.0, 2.0], &[3], &F32_DTYPE),
            half(&[2.0, 2.0, 2.0], &[3], other),
        ];
        for divisor in &wider {
            let mut widened = half(&[7.5, -2.0, 3.0], &[3], dtype);
            let wanted = bits(&widened.remainder(divisor).unwrap().cast(dtype).unwrap());
            widened.remainder_(divisor).unwrap();
            assert_eq!(bits(&widened), wanted);
            assert_eq!(widened.dtype().identity(), dtype.identity());
        }

        let refusals = [
            // The target never expands.
            (half(&[2.0; 6], &[2, 3], dtype), ErrorKind::Shape),
            (half(&[2.0, 2.0], &[2], dtype), ErrorKind::Shape),
        ];
        for (divisor, kind) in &refusals {
            let message = target.remainder_(divisor).unwrap_err();
            assert_eq!(message.kind(), *kind);
            assert_eq!(bits(&target), before);
            assert_eq!(bits(&alias), before);
            assert_eq!(target.dtype().identity(), dtype.identity());

            let text = panic_text(|| target %= divisor);
            assert_eq!(text, format!("{:?}: {}", message.kind(), message.message()));
            assert_eq!(bits(&target), before);
            assert_eq!(bits(&alias), before);
        }

        target.remainder_(&half(&[2.0], &[], dtype)).unwrap();
        assert_eq!(bits(&alias), before);
        assert_ne!(bits(&target), before);

        // A complex divisor is outside the domain: the method refuses and `%` panics with its text.
        let complex_divisor = half(&[1.0, 1.0, 1.0], &[3], dtype)
            .cast(&C64_DTYPE)
            .unwrap();
        let error = alias.remainder(&complex_divisor).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        assert_eq!(
            panic_text(|| drop(&alias % &complex_divisor)),
            format!("{:?}: {}", error.kind(), error.message())
        );

        // A requires-grad leaf refuses the update with its value and an empty gradient intact,
        // and still differentiates afterwards.
        let mut leaf = half(&[7.5, -2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let divisor = half(&[2.0], &[], dtype);

        for divisor in [&divisor, &wider[0]] {
            assert!(leaf.remainder_(divisor).is_err());
            assert_eq!(bits(&leaf), before);
            assert!(leaf.grad().is_none());
        }

        leaf.remainder(&divisor)
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(half(
                &[f32::NAN, 1.0, -4.0],
                &[3],
                dtype,
            )))
            .unwrap();

        let gradient = leaf.grad().unwrap();
        assert_eq!(gradient.dtype().identity(), dtype.identity());
        assert_eq!(gradient.shape(), [3]);
        assert_eq!(
            bits(&gradient),
            bits(&half(&[f32::NAN, 1.0, -4.0], &[3], dtype))
        );
    }
}

/// A tracked nonleaf target takes the replacement history: the in-place chain gives the leaves
/// the same half gradients, in their own dtype and shape, as the same chain out of place.
#[test]
fn an_in_place_remainder_of_a_tracked_value_records_the_new_history() {
    for dtype in HALVES {
        let seed = half(&[1.0, 2.0, -4.0], &[3], dtype);

        let chain = |in_place: bool| {
            let leaf = half(&[7.5, -2.0, 3.0], &[3], dtype)
                .requires_grad(true)
                .unwrap();
            let divisor = half(&[2.0, 4.0, -8.0], &[3], dtype)
                .requires_grad(true)
                .unwrap();
            let mut value = leaf.remainder(&half(&[5.0], &[], dtype)).unwrap();
            if in_place {
                value.remainder_(&divisor).unwrap();
            } else {
                value = value.remainder(&divisor).unwrap();
            }
            assert_eq!(value.dtype().identity(), dtype.identity());
            value
                .backward_with(BackwardOptions::new().with_seed(seed.clone()))
                .unwrap();

            [leaf.grad().unwrap(), divisor.grad().unwrap()]
        };

        let expected = chain(false);
        let actual = chain(true);

        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(actual.dtype().identity(), dtype.identity());
            assert_eq!(actual.shape(), [3]);
            assert_eq!(bits(actual), bits(expected));
        }

        // The dividend gradient is the seed; the divisor gradient is -seed * div_floor(7.5 % 5, d).
        assert_eq!(bits(&actual[0]), bits(&seed));
        assert!(bits(&actual[1]).iter().any(|&word| word != 0));
    }
}

/// Layout classes of one half pair: packed with an offset and every tail length, transposed,
/// row and column broadcast, one-element, rank-zero and expanded divisors, and rank nine.
fn layout_cases(dtype: &Dtype) -> Vec<(String, Tensor, Tensor, bool)> {
    let dividend = |index: usize| match index % 13 {
        0 => f32::NAN,
        1 => -0.0,
        2 => f32::INFINITY,
        3 => f32::NEG_INFINITY,
        _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
    };
    let divisor = |index: usize| match index % 17 {
        0 => 0.0,
        1 => -0.0,
        2 => f32::INFINITY,
        3 => f32::NAN,
        other => [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][other % 6],
    };

    let count = 8 * 67;
    let left = half(
        &(0..count).map(dividend).collect::<Vec<_>>(),
        &[8, 67],
        dtype,
    );
    let right = half(
        &(0..count).map(divisor).collect::<Vec<_>>(),
        &[8, 67],
        dtype,
    );

    let flat = |tensor: &Tensor, start: usize, length: usize| {
        tensor
            .reshape(&[count])
            .unwrap()
            .slice(0, SliceRange::new(start, start + length))
            .unwrap()
    };

    let mut cases = Vec::new();
    for length in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
        cases.push((
            format!("packed/{length}/offset=1"),
            flat(&left, 1, length),
            flat(&right, 1, length),
            false,
        ));
    }

    let element = flat(&right, 5, 1);
    cases.push((
        "transposed".into(),
        left.transpose(0, 1).unwrap(),
        right.transpose(0, 1).unwrap(),
        false,
    ));
    cases.push((
        "row broadcast".into(),
        left.clone(),
        right.slice(0, SliceRange::new(0, 1)).unwrap(),
        false,
    ));
    cases.push((
        "column broadcast".into(),
        left.clone(),
        right.slice(1, SliceRange::new(0, 1)).unwrap(),
        false,
    ));
    cases.push(("one element".into(), left.clone(), element.clone(), true));
    cases.push((
        "rank zero".into(),
        left.clone(),
        element.reshape(&[]).unwrap(),
        true,
    ));
    cases.push((
        "expanded".into(),
        flat(&left, 0, 33),
        element.expand(&[33]).unwrap(),
        true,
    ));

    let high = [2usize; 9];
    let order: Vec<isize> = (0..9).rev().collect();
    cases.push((
        "rank9 permuted".into(),
        flat(&left, 0, 512)
            .reshape(&high)
            .unwrap()
            .permute(&order)
            .unwrap(),
        flat(&right, 0, 512).reshape(&high).unwrap(),
        false,
    ));

    cases
}

/// Every forced ISA entry at one and four workers, and the default dispatch, give bit for bit
/// the same half remainder, equal to the F32 remainder of the exactly widened operands narrowed
/// once (the half rule has no single-element class).
#[test]
fn forced_entries_and_worker_budgets_agree_bitwise_over_every_layout_class() {
    let default = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    for dtype in HALVES {
        let cases = layout_cases(dtype);
        let expected: Vec<_> = default.enter(|| {
            cases
                .iter()
                .map(|(_, first, second, _)| bits(&first.remainder(second).unwrap()))
                .collect()
        });

        for kernel in kernel_names() {
            for workers in [1, 4] {
                let runtime = forced(kernel, workers);
                for ((name, first, second, _), wanted) in cases.iter().zip(&expected) {
                    let actual = runtime.enter(|| first.remainder(second).unwrap());
                    assert_eq!(actual.dtype().identity(), dtype.identity());
                    assert_eq!(&bits(&actual), wanted, "{kernel}/{workers}/{name}");
                }
            }
        }

        default.enter(|| {
            let widened = |tensor: &Tensor| tensor.cast(&F32_DTYPE).unwrap();
            for ((name, first, second, _), wanted) in cases.iter().zip(&expected) {
                let staged = widened(first)
                    .remainder(&widened(second))
                    .unwrap()
                    .cast(dtype)
                    .unwrap();
                assert_eq!(&bits(&staged), wanted, "staged {name}");
            }
        });
    }
}

/// An explicit fusion node of `Remainder` over half operands runs fused and unfused to the bits
/// of the eager call.
#[test]
fn a_fusion_node_of_a_half_remainder_agrees_with_the_eager_call() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for dtype in HALVES {
            let dividend = half(&[7.5, -2.0, 0.3, 65_000.0, -0.0, 9.0], &[6], dtype);
            let divisor = half(&[2.0, -0.7, 3.3, 0.1, 5.5, 0.0], &[6], dtype);

            let spec = |input: &Tensor| {
                TensorSpec::new(
                    input.dtype().identity(),
                    input.layout().clone(),
                    input.device().identity(),
                )
            };

            let mut builder = Fusion::builder(&runtime);
            let left = builder.input(spec(&dividend)).unwrap();
            let right = builder.input(spec(&divisor)).unwrap();
            let remainder = builder.operation(Remainder, &[left, right]).unwrap()[0];
            let fusion = builder.finish(&[remainder]).unwrap();

            let inputs = [&dividend, &divisor];
            let fused = fusion.apply(&runtime, &inputs).unwrap();
            let source = fusion.apply_unfused(&runtime, &inputs).unwrap();
            let eager = dividend.remainder(&divisor).unwrap();

            assert_eq!(fused[0].dtype().identity(), dtype.identity());
            assert_eq!(bits(&fused[0]), bits(&eager));
            assert_eq!(bits(&source[0]), bits(&eager));
        }
    });
}
