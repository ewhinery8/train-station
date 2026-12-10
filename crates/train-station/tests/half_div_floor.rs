//! Half `div_floor` consumers: the in-place snapshot form and its failed-call state, bitwise
//! invariance of every forced ISA entry and worker budget over the layout classes, and the
//! fused and unfused forms of the same quotient.
use train_station::{
    BF16_DTYPE, BackwardOptions, Bf16, BuiltinCpuProvider, C64_DTYPE, CpuExecutionOptions,
    CpuFeatures, DispatchMode, DivFloor, Dtype, ErrorKind, F16, F16_DTYPE, F32_DTYPE, Fusion,
    Runtime, SliceRange, Tensor, TensorSpec,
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
    let mut names = vec!["div_floor_cpu_scalar"];

    if features.sse2() {
        names.push("div_floor_cpu_sse");
    }
    if features.avx2() && features.fma() {
        names.push("div_floor_cpu_avx2");
    }
    if features.avx512f() && features.fma() {
        names.push("div_floor_cpu_avx512");
    }

    names
}

fn forced(kernel: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(train_station::CpuFeatures::ALL)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// An in-place call keeps the half, rebinds a snapshot and leaves earlier aliases untouched; its
/// value equals the out-of-place quotient for a same-half, broadcast, original-scalar and
/// integer divisor.
#[test]
fn in_place_division_keeps_the_half_and_rebinds_a_snapshot() {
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
            let expected = rows.div_floor(divisor).unwrap();
            assert_eq!(expected.dtype().identity(), dtype.identity());

            let mut target = rows.clone();
            let alias = target.clone();
            target.div_floor_(divisor).unwrap();

            assert_eq!(target.dtype().identity(), dtype.identity());
            assert_eq!(target.shape(), [3, 2]);
            assert_eq!(bits(&target), bits(&expected));
            assert_eq!(bits(&alias), bits(&rows));
        }
    }
}

/// A call that promotes past the half, expands the target or cannot run leaves the handle,
/// its aliases and the gradient state as they were, and the handle serves the next call.
#[test]
fn a_failed_in_place_division_leaves_the_handle_aliases_and_gradients_unchanged() {
    for dtype in HALVES {
        let other = if dtype.identity() == F16_DTYPE.identity() {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };
        let mut target = half(&[7.5, -2.0, 3.0], &[3], dtype);
        let alias = target.clone();
        let before = bits(&target);

        let refusals = [
            // A complex divisor cannot be cast into a real half target.
            (half(&[2.0, 2.0, 2.0], &[3], &C64_DTYPE), ErrorKind::Dtype),
            // The target never expands.
            (half(&[2.0; 6], &[2, 3], dtype), ErrorKind::Shape),
            (half(&[2.0, 2.0], &[2], dtype), ErrorKind::Shape),
        ];

        for (divisor, kind) in &refusals {
            assert_eq!(target.div_floor_(divisor).unwrap_err().kind(), *kind);
            assert_eq!(bits(&target), before);
            assert_eq!(bits(&alias), before);
            assert_eq!(target.dtype().identity(), dtype.identity());
        }

        target.div_floor_(&half(&[2.0], &[], dtype)).unwrap();
        assert_eq!(bits(&alias), before);
        assert_ne!(bits(&target), before);

        // ATen's `canCast` admits a wider or cross-half divisor: the quotient floors in the
        // promoted dtype and rounds once into the half target (R03.03b04h).
        for divisor_dtype in [&F32_DTYPE, other] {
            let mut widened = half(&[7.5, -2.0, 3.0], &[3], dtype);
            widened
                .div_floor_(&half(&[2.0, 2.0, 2.0], &[3], divisor_dtype))
                .unwrap();
            assert_eq!(widened.dtype().identity(), dtype.identity());
            assert_eq!(bits(&widened), bits(&half(&[3.0, -1.0, 1.0], &[3], dtype)));
        }

        // A requires-grad leaf refuses the update with its value and an empty gradient intact,
        // and still differentiates afterwards.
        let mut leaf = half(&[7.5, -2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let divisor = half(&[2.0], &[], dtype);

        for divisor in [&divisor, &refusals[0].0] {
            assert!(leaf.div_floor_(divisor).is_err());
            assert_eq!(bits(&leaf), before);
            assert!(leaf.grad().is_none());
        }

        let quotient = leaf.div_floor(&divisor).unwrap();
        let seed = half(&[f32::NAN, 1.0, -4.0], &[3], dtype);
        quotient
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();

        let gradient = leaf.grad().unwrap();
        assert_eq!(gradient.dtype().identity(), dtype.identity());
        assert_eq!(gradient.shape(), [3]);
        assert!(bits(&gradient).iter().all(|&word| word == 0));
    }
}

/// A tracked nonleaf target takes the replacement history, so the zero gradient still reaches
/// the leaf in its own half dtype and shape.
#[test]
fn an_in_place_division_of_a_tracked_value_records_the_new_history() {
    for dtype in HALVES {
        let leaf = half(&[7.5, -2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let divisor = half(&[2.0, 4.0, -8.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let mut value = leaf.div_floor(&half(&[1.0], &[], dtype)).unwrap();
        value.div_floor_(&divisor).unwrap();

        assert_eq!(value.dtype().identity(), dtype.identity());

        value
            .backward_with(BackwardOptions::new().with_seed(half(
                &[1.0, f32::INFINITY, -4.0],
                &[3],
                dtype,
            )))
            .unwrap();

        for input in [&leaf, &divisor] {
            let gradient = input.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), dtype.identity());
            assert_eq!(gradient.shape(), [3]);
            assert!(bits(&gradient).iter().all(|&word| word == 0));
        }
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
/// the same half quotient; a single-element divisor equals the staged F32 floor quotient with
/// one narrowing, and the two divisor classes differ on a nonempty set of cases.
#[test]
fn forced_entries_and_worker_budgets_agree_bitwise_over_every_layout_class() {
    let default = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let mut contrast = 0;
    for dtype in HALVES {
        let cases = layout_cases(dtype);

        let expected: Vec<_> = default.enter(|| {
            cases
                .iter()
                .map(|(_, first, second, _)| bits(&first.div_floor(second).unwrap()))
                .collect()
        });

        for kernel in kernel_names() {
            for workers in [1, 4] {
                let runtime = forced(kernel, workers);
                for ((name, first, second, _), wanted) in cases.iter().zip(&expected) {
                    let actual = runtime.enter(|| first.div_floor(second).unwrap());
                    assert_eq!(actual.dtype().identity(), dtype.identity());
                    assert_eq!(&bits(&actual), wanted, "{kernel}/{workers}/{name}");
                }
            }
        }

        default.enter(|| {
            let widened = |tensor: &Tensor| tensor.cast(&F32_DTYPE).unwrap();

            for ((name, first, second, single), wanted) in cases.iter().zip(&expected) {
                let staged = widened(first)
                    .div_floor(&widened(second))
                    .unwrap()
                    .cast(dtype)
                    .unwrap();
                if *single {
                    assert_eq!(&bits(&staged), wanted, "single class {name}");
                } else if &bits(&staged) != wanted {
                    contrast += 1;
                }
            }
        });
    }

    assert!(contrast > 0, "no case separates the two divisor classes");
}

/// An explicit fusion node of `DivFloor` over half operands runs fused and unfused to the bits
/// of the eager call, and a floor quotient chained with other operations agrees too.
#[test]
fn a_fusion_node_of_a_half_floor_quotient_agrees_with_the_eager_call() {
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
            let quotient = builder.operation(DivFloor, &[left, right]).unwrap()[0];
            let fusion = builder.finish(&[quotient]).unwrap();

            let inputs = [&dividend, &divisor];
            let fused = fusion.apply(&runtime, &inputs).unwrap();
            let source = fusion.apply_unfused(&runtime, &inputs).unwrap();
            let eager = dividend.div_floor(&divisor).unwrap();

            assert_eq!(fused[0].dtype().identity(), dtype.identity());
            assert_eq!(bits(&fused[0]), bits(&eager));
            assert_eq!(bits(&source[0]), bits(&eager));
        }
    });
}

/// First-call (cold) and median-of-101 (warm) nanoseconds of `call` on a fresh runtime, each
/// including the evaluation of the result.
fn cost(runtime: &Runtime, call: impl Fn() -> Tensor) -> (u128, u128) {
    runtime.enter(|| {
        let start = std::time::Instant::now();
        let first = call();
        first.eval().unwrap();
        let cold = start.elapsed().as_nanos();
        drop(first);

        let mut samples: Vec<u128> = (0..101)
            .map(|_| {
                let start = std::time::Instant::now();
                let result = call();
                result.eval().unwrap();
                let elapsed = start.elapsed().as_nanos();
                drop(result);
                elapsed
            })
            .collect();
        samples.sort_unstable();

        (cold, samples[50])
    })
}

/// Focused cold and warm cost of the half quotient beside its own forced scalar entry and the
/// F32 quotient of the same elements. Measured on this host in the release profile; it reports
/// and claims no acceptance (d06j owns paired timing).
#[test]
#[ignore = "release-profile focused cost; run alone"]
#[allow(clippy::print_stdout)]
fn half_floor_quotient_cold_and_warm_cost_against_its_scalar_reference() {
    let count = 65_537;
    let values: Vec<f32> = (0..count)
        .map(|index| ((index * 37) % 401) as f32 * 0.37 - 60.0)
        .collect();
    let divisors: Vec<f32> = (0..count)
        .map(|index| [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][index % 6])
        .collect();

    for dtype in HALVES {
        let left = half(&values, &[count], dtype);
        let general = half(&divisors, &[count], dtype);
        let single = half(&divisors[..1], &[], dtype);
        let wide_left = half(&values, &[count], &F32_DTYPE);
        let wide_general = half(&divisors, &[count], &F32_DTYPE);
        let wide_single = half(&divisors[..1], &[], &F32_DTYPE);

        for (name, divisor, wide) in [
            ("general", &general, &wide_general),
            ("single", &single, &wide_single),
        ] {
            let fresh = |kernel: Option<&str>| match kernel {
                Some(kernel) => forced(kernel, 1),
                None => Runtime::builder()
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
            };

            let default = cost(&fresh(None), || left.div_floor(divisor).unwrap());
            let scalar = cost(&fresh(Some("div_floor_cpu_scalar")), || {
                left.div_floor(divisor).unwrap()
            });
            let control = cost(&fresh(None), || wide_left.div_floor(wide).unwrap());

            println!(
                "half_div_floor_cost\tdtype={}\tclass={name}\tn={count}\tdefault(cold,warm)={default:?}\tscalar={scalar:?}\tf32_control={control:?}",
                dtype.identity().name
            );
        }
    }
}
