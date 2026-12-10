//! Accumulator width, modular overflow, axis geometry and integer mean contracts.
use train_station::{Bool, ErrorKind, ReduceOptions, Tensor};

#[test]
fn every_integer_widens_before_sum_and_product() {
    macro_rules! check {
        ($source:ty, $acc:ty) => {{
            let input = Tensor::from_slice(&[<$source>::MAX, 2 as $source]).unwrap();
            let sum = input.sum().unwrap();
            assert_eq!(
                sum.to_vec::<$acc>().unwrap(),
                vec![(<$source>::MAX as $acc).wrapping_add(2)],
                "{}: sum",
                stringify!($source)
            );
            assert_eq!(
                input.product().unwrap().to_vec::<$acc>().unwrap(),
                vec![(<$source>::MAX as $acc).wrapping_mul(2)],
                "{}: product",
                stringify!($source)
            );
            assert_eq!(
                sum.backward().expect_err("integer result").kind(),
                ErrorKind::Gradient,
                "{}: backward",
                stringify!($source)
            );
        }};
    }
    check!(i8, i64);
    check!(i16, i64);
    check!(i32, i64);
    check!(i64, i64);
    check!(u8, i64);
    check!(u16, i64);
    check!(u32, i64);
    check!(u64, i64);
    check!(i128, i128);
    check!(u128, u128);

    let flags = Tensor::from_slice(&[
        Bool::from_bool(true),
        Bool::from_bool(false),
        Bool::from_bool(true),
    ])
    .unwrap();

    assert_eq!(flags.sum().unwrap().to_vec::<i64>().unwrap(), vec![2]);
    assert_eq!(flags.product().unwrap().to_vec::<i64>().unwrap(), vec![0]);
}

#[test]
fn bool_and_every_integer_of_at_most_64_bits_sum_and_multiply_to_i64() {
    // ATen promotes Bool and the integers up to 64 bits to `kLong`; 128-bit integers keep their
    // width. The unsigned total is the same modular value read as I64.
    let flags = Tensor::from_slice(&[Bool(1), Bool(0), Bool(1)]).unwrap();
    let all = ReduceOptions::all();
    let rows = ReduceOptions::new([0isize], true);

    for result in [
        flags.sum().unwrap(),
        flags.sum_dims(&rows).unwrap(),
        flags.product_dims(&all).unwrap(),
        Tensor::from_slice(&[1u8, 2]).unwrap().sum().unwrap(),
        Tensor::from_slice(&[1u16, 2]).unwrap().sum().unwrap(),
        Tensor::from_slice(&[1u32, 2])
            .unwrap()
            .sum_dims(&rows)
            .unwrap(),
        Tensor::from_slice(&[1u64, 2])
            .unwrap()
            .product_dims(&all)
            .unwrap(),
        Tensor::from_slice(&[1i8, 2]).unwrap().sum().unwrap(),
    ] {
        assert_eq!(
            result.dtype().identity(),
            train_station::I64_DTYPE.identity()
        );
    }

    assert_eq!(
        Tensor::from_slice(&[1u128, 2])
            .unwrap()
            .sum()
            .unwrap()
            .dtype()
            .identity(),
        train_station::U128_DTYPE.identity()
    );

    assert_eq!(
        Tensor::from_slice(&[1i128, 2])
            .unwrap()
            .sum()
            .unwrap()
            .dtype()
            .identity(),
        train_station::I128_DTYPE.identity()
    );

    // The trap this closes: a mask count combined with an I64 index stays I64 (a U64 count made
    // the pair I128).
    let index = Tensor::from_slice(&[10i64]).unwrap();
    let combined = flags.sum().unwrap().add(&index).unwrap();
    assert_eq!(
        combined.dtype().identity(),
        train_station::I64_DTYPE.identity()
    );
    assert_eq!(combined.to_vec::<i64>().unwrap(), vec![12]);

    // A u64 total of 2^63 or more reads as the wrapped negative value, as in ATen.
    let large = Tensor::from_slice(&[u64::MAX, 3]).unwrap();
    assert_eq!(large.sum().unwrap().to_vec::<i64>().unwrap(), vec![2]);
    let half = Tensor::from_slice(&[1u64 << 63, 0]).unwrap();
    assert_eq!(half.sum().unwrap().to_vec::<i64>().unwrap(), vec![i64::MIN]);

    // Empty and rank-zero reductions of an unsigned input keep the I64 identity.
    let empty = Tensor::from_iter(std::iter::empty::<u8>(), &[0]).unwrap();
    assert_eq!(empty.sum().unwrap().to_vec::<i64>().unwrap(), vec![0]);
    assert_eq!(
        empty.product_dims(&all).unwrap().to_vec::<i64>().unwrap(),
        vec![1]
    );
    let scalar = Tensor::scalar(200u8).unwrap();
    assert_eq!(scalar.sum().unwrap().to_vec::<i64>().unwrap(), vec![200]);

    // The mean of an integer stays F32 and divides the unsigned total (not the I64 reading).
    assert_eq!(
        Tensor::from_slice(&[200u8, 100])
            .unwrap()
            .mean_dims(&all)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        vec![150.0]
    );
}

#[test]
fn integer_axes_keepdim_and_live_layouts() {
    let input = Tensor::from_iter([1i16, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let rows = ReduceOptions::new([-1isize], true);
    let sum = input.sum_dims(&rows).unwrap();
    assert_eq!(sum.shape(), &[2, 1]);
    assert_eq!(sum.to_vec::<i64>().unwrap(), vec![6, 15]);
    assert_eq!(
        input.product_dims(&rows).unwrap().to_vec::<i64>().unwrap(),
        vec![6, 120]
    );
    assert_eq!(
        input.mean_dims(&rows).unwrap().to_vec::<f32>().unwrap(),
        vec![2.0, 5.0]
    );

    let transposed = input.transpose(0, 1).unwrap();
    let cols = ReduceOptions::new([1isize], false);
    assert_eq!(
        transposed.sum_dims(&cols).unwrap().to_vec::<i64>().unwrap(),
        vec![5, 7, 9]
    );
    assert_eq!(transposed.sum().unwrap().to_vec::<i64>().unwrap(), vec![21]);
    assert_eq!(
        transposed.product().unwrap().to_vec::<i64>().unwrap(),
        vec![720]
    );

    let expanded = Tensor::from_slice(&[3u8, 7, 11])
        .unwrap()
        .reshape(&[1, 3])
        .unwrap()
        .expand(&[4, 3])
        .unwrap();
    assert_eq!(
        expanded
            .sum_dims(&ReduceOptions::new([0isize], false))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        vec![12, 28, 44]
    );

    let offset = Tensor::from_slice(&[999i128, 1, 2, 3])
        .unwrap()
        .slice(0, train_station::SliceRange::new(1, 4))
        .unwrap();
    assert_eq!(offset.sum().unwrap().to_vec::<i128>().unwrap(), vec![6]);

    assert_eq!(
        input
            .sum_dims(&ReduceOptions::new([0isize, 0], false))
            .expect_err("invalid axes")
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        input
            .sum_dims(&ReduceOptions::new([2isize], false))
            .expect_err("invalid axes")
            .kind(),
        ErrorKind::Index
    );
}

#[test]
fn empty_integer_domains_and_mean_of_modular_sum() {
    let empty = Tensor::from_iter(std::iter::empty::<u128>(), &[3, 0]).unwrap();
    let rows = ReduceOptions::new([1isize], false);
    assert_eq!(
        empty.sum_dims(&rows).unwrap().to_vec::<u128>().unwrap(),
        vec![0; 3]
    );
    assert_eq!(
        empty.product_dims(&rows).unwrap().to_vec::<u128>().unwrap(),
        vec![1; 3]
    );
    assert!(
        empty
            .mean_dims(&rows)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );
    assert_eq!(
        empty
            .sum_dims(&ReduceOptions::new([0isize], false))
            .unwrap()
            .numel(),
        0
    );

    let scalar = Tensor::from_slice(&[-7i64]).unwrap().reshape(&[]).unwrap();
    assert_eq!(scalar.sum().unwrap().to_vec::<i64>().unwrap(), vec![-7]);
    assert_eq!(scalar.mean().unwrap().to_vec::<f32>().unwrap(), vec![-7.0]);
    let overflow = Tensor::from_slice(&[u64::MAX, 1]).unwrap();
    assert_eq!(overflow.mean().unwrap().to_vec::<f32>().unwrap(), vec![0.0]);
}

#[test]
fn integer_position_vectors_make_exact_causal_masks() {
    let rows = Tensor::arange(train_station::Arange::new(0i64, 5, 1))
        .unwrap()
        .reshape(&[5, 1])
        .unwrap();
    let cols = Tensor::arange(train_station::Arange::new(0i64, 5, 1))
        .unwrap()
        .reshape(&[1, 5])
        .unwrap();
    let mask = cols.le(&rows).unwrap().to_vec::<Bool>().unwrap();

    for row in 0..5 {
        for col in 0..5 {
            assert_eq!(mask[row * 5 + col], Bool::from_bool(col <= row));
        }
    }

    assert_eq!(
        Tensor::arange(train_station::Arange::new(7i64, -4, -3))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [7, 4, 1, -2]
    );
    assert_eq!(
        Tensor::arange(train_station::Arange::new(i64::MIN, i64::MAX, i64::MAX))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [i64::MIN, -1, i64::MAX - 1]
    );
    assert!(Tensor::arange(train_station::Arange::new(0, 7, 0)).is_err());
    assert_eq!(
        Tensor::arange(train_station::Arange::new(0i64, -1, 1))
            .unwrap()
            .numel(),
        0
    );
    assert_eq!(
        Tensor::arange(train_station::Arange::new(0i64, 0, 1))
            .unwrap()
            .numel(),
        0
    );

    let positions = Tensor::arange(train_station::Arange::new(
        9_007_199_254_740_992i64,
        9_007_199_254_740_995,
        1,
    ))
    .unwrap();
    assert_eq!(
        positions
            .eq(&Tensor::from_slice(&[9_007_199_254_740_993i64]).unwrap())
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        [
            Bool::from_bool(false),
            Bool::from_bool(true),
            Bool::from_bool(false)
        ]
    );
}

#[test]
fn integer_comparison_candidates_keep_native_values_indices_and_worker_tails() {
    use train_station::{
        BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, DispatchMode, Runtime,
    };

    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());
    let cores = probe
        .cpu_executor()
        .hardware()
        .physical_core_count()
        .map_or(limit, |count| count as usize);
    let host = CpuFeatures::detect();

    for operation in ["min", "max", "argmin", "argmax"] {
        for (suffix, available) in [
            ("scalar", true),
            ("sse", host.sse2()),
            ("avx2", host.avx2() && host.fma()),
        ] {
            if !available || (suffix != "scalar" && !cfg!(target_arch = "x86_64")) {
                continue;
            }
            for workers in [1, 2, 4] {
                if workers as usize > limit.min(cores) {
                    continue;
                }

                let schedule = match workers {
                    1 => "serial-reduction-tree",
                    2 => "team2-reduction-tree",
                    _ => "team4-reduction-tree",
                };

                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .fusion(false)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_mode(DispatchMode::force_schedule(
                        (format!("{operation}_cpu_{suffix}"), "1.0.0"),
                        (schedule, workers),
                    ))
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    macro_rules! check {
                        ($($element:ty),*) => {$(
                            comparison_candidate::<$element>(operation, [<$element>::MIN, <$element>::MAX, 1]);
                        )*};
                    }
                    check!(i8, u8, i16, u16, i32, u32, i64, u64);
                    comparison_candidate(operation, [Bool(0), Bool(1), Bool(1)]);
                });
            }
        }
    }
}

fn comparison_candidate<E: train_station::Element + std::fmt::Debug + Eq>(
    operation: &str,
    values: [E; 3],
) {
    for independent in [false, true] {
        let (rows, extent) = if independent {
            (129, 2049)
        } else {
            (4, 65_537)
        };

        let storage: Vec<_> = (0..rows * extent)
            .map(|flat| {
                let step = if independent {
                    flat / rows
                } else {
                    flat % extent
                };
                if step == 1 || step == extent - 1 {
                    values[0]
                } else if step == 2 || step == extent - 2 {
                    values[1]
                } else {
                    values[2]
                }
            })
            .collect();

        let shape = if independent {
            [extent, rows]
        } else {
            [rows, extent]
        };

        let input = Tensor::from_iter(storage, &shape).unwrap();
        let axis = if independent { 0 } else { 1 };

        let output = match operation {
            "min" => input.min_dims(&ReduceOptions::new([axis], false)),
            "max" => input.max_dims(&ReduceOptions::new([axis], false)),
            "argmin" => input.argmin(Some(axis), false),
            _ => input.argmax(Some(axis), false),
        }
        .unwrap();

        let minimum = operation == "min" || operation == "argmin";

        if operation.starts_with("arg") {
            // Bool's greatest value also fills the row, so its first maximum is zero.
            let index = if minimum {
                1
            } else if values[1] == values[2] {
                0
            } else {
                2
            };
            assert_eq!(
                output.to_vec::<i64>().unwrap(),
                vec![index; rows],
                "{operation}"
            );
        } else {
            assert_eq!(
                output.to_vec::<E>().unwrap(),
                vec![values[usize::from(!minimum)]; rows],
                "{operation}"
            );
        }
    }
}
