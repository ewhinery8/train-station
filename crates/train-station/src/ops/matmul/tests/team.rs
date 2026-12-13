use crate::kernel::{DispatchMode, IsaLane, PackingChoice};
use crate::memory::MemoryPolicy;
use crate::ops::matmul::tests::{host_runs_avx2, scalar_bits};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

/// The operation whose AVX2 kernel a test forces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Call {
    /// `left.matmul(right)` with the right operand stored a column to a row.
    Matmul,
    /// `left.linear(weight, bias)` with a bias vector.
    Linear,
}

/// A runtime of four workers with `schedule` of the AVX2 kernel of `call` forced, or
/// `None` when the host cannot run it.
fn forced(call: Call, schedule: &'static str) -> Option<Runtime> {
    let kernel = match call {
        Call::Matmul => ("matmul_cpu_avx2", "1.0.0"),
        Call::Linear => ("linear_cpu_avx2", "1.0.0"),
    };
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_mode(DispatchMode::force_schedule(kernel, (schedule, 4)))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());

    (host_runs_avx2() && limit >= 4).then_some(runtime)
}

/// Row-major values of a `[rows, k]` left operand and a `[k, columns]` right operand.
fn operands((rows, k, columns): (usize, usize, usize)) -> (Vec<f32>, Vec<f32>) {
    let left = (0..rows * k).map(|i| (i % 13) as f32 * 0.375 - 2.0);
    let right = (0..k * columns).map(|i| (i % 11) as f32 * 0.3 - 1.5);
    (left.collect(), right.collect())
}

/// `values` of a `[k, columns]` matrix stored a column to a row: a linear weight, and
/// transposed a right operand whose K rows a tile cannot read as adjacent elements.
fn weight(values: &[f32], k: usize, columns: usize) -> Tensor {
    let stored = (0..columns * k).map(|flat| values[(flat % k) * columns + flat / k]);
    Tensor::from_iter(stored, &[columns, k]).unwrap()
}

fn strided_right(values: &[f32], k: usize, columns: usize) -> Tensor {
    weight(values, k, columns).transpose(0, 1).unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Runs the product of `shape` under the forced `schedule` of `call` and returns what its
/// workers pack and how many right elements they packed. With `refuse_packs` the pool
/// has room for the output and for no pack.
fn team_product(
    (call, schedule): (Call, &'static str),
    shape: (usize, usize, usize),
    refuse_packs: bool,
) -> Option<(PackingChoice, usize)> {
    let runtime = forced(call, schedule)?;
    let (rows, k, columns) = shape;
    let (left_values, right_values) = operands(shape);
    let bias_values: Vec<f32> = (0..columns).map(|i| (i % 7) as f32 * 0.15 - 0.4).collect();

    let (values, checkouts, packed) = runtime.enter(|| {
        let left = Tensor::from_iter(left_values.iter().copied(), &[rows, k]).unwrap();
        let right = match call {
            Call::Matmul => strided_right(&right_values, k, columns),
            Call::Linear => weight(&right_values, k, columns),
        };
        let bias = Tensor::from_iter(bias_values.iter().copied(), &[columns]).unwrap();
        for operand in [&left, &right, &bias] {
            operand.eval().unwrap();
        }
        if refuse_packs {
            // Twice the output is the most the pool charges for it, and the smallest
            // pair of packs is larger than the rest.
            let limit = runtime.memory_stats().backing_charge() + 8 * rows * columns + 4096;
            runtime.set_memory_policy(MemoryPolicy::bounded(limit, 0).unwrap());
        }

        crate::ops::matmul::kernels::pack::begin_pack_count();
        let output = match call {
            Call::Matmul => left.matmul(&right),
            Call::Linear => left.linear(&right, Some(&bias)),
        };
        let values = output.unwrap().to_vec::<f32>().unwrap();
        let checkouts = crate::ops::matmul::kernels::pack::pack_checkouts();
        (
            values,
            checkouts,
            crate::ops::matmul::kernels::pack::end_pack_count(),
        )
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.configuration().name(), schedule, "{call:?} {shape:?}");
    assert_eq!(path.workers(), 4, "{call:?} {shape:?}");
    assert_eq!(checkouts == 0, packed == 0, "{call:?} {shape:?}");

    // The chain of each output, then one rounded bias add.
    let mut expected = scalar_bits(shape, &left_values, &right_values);
    if call == Call::Linear {
        for (index, value) in expected.iter_mut().enumerate() {
            *value += bias_values[index % columns];
        }
    }
    assert_eq!(bits(&values), bits(&expected), "{call:?} {shape:?}");

    Some((path.parameters().packing(), packed))
}

#[test]
#[cfg(feature = "parallel")]
fn every_team_share_runs_the_scalar_chain() {
    use Call::{Linear, Matmul};
    use PackingChoice::{Direct, PrivatePanel, SharedPanel};
    const TILES: &str = "team4-mnk-edge-tile";
    const PANELS: &str = "team4-mnk-packed-dynamic";
    const BOTH: [Call; 2] = [Matmul, Linear];

    // The calls and `(rows, k, columns)`, the forced schedule, what its workers pack, and
    // the fewest and the most columns of the packed operand they pack. Both calls reach
    // the whole-product drivers; a linear call of fewer rows than features runs the
    // transposed product, whose packed operand is the input and whose columns are its rows.
    type Case = (
        &'static [Call],
        (usize, usize, usize),
        &'static str,
        PackingChoice,
        (usize, usize),
    );
    let cases: [Case; 19] = [
        // A few rows run across the right operand: output tiles are claimed and read the
        // operands in place.
        (&BOTH, (4, 96, 1400), TILES, Direct, (0, 0)),
        (&BOTH, (6, 96, 700), TILES, Direct, (0, 0)),
        (&BOTH, (7, 96, 700), TILES, Direct, (0, 0)),
        (&BOTH, (12, 80, 400), TILES, Direct, (0, 0)),
        // Private panels: four column windows, each packed once by the worker that
        // claims it. The transposed product has one window of the thirteen input rows,
        // packed by each of the four workers that share its rows.
        (&[Matmul], (13, 80, 400), TILES, PrivatePanel, (400, 400)),
        (&[Linear], (13, 80, 400), TILES, PrivatePanel, (13, 52)),
        // Windows that do not fill the rounds: four equal shares of the rows of five
        // windows, and of the three of the transposed product. Every window a share
        // reaches is packed for it, unless its worker already holds that window.
        (&[Matmul], (45, 300, 67), TILES, PrivatePanel, (67, 115)),
        (&[Linear], (45, 300, 67), TILES, PrivatePanel, (45, 180)),
        // One window: four shares of its rows, packed once by each worker that claims any.
        (&BOTH, (1300, 33, 7), TILES, PrivatePanel, (7, 28)),
        // Packing the one window three times more is the most a team of four repays.
        (&BOTH, (47, 600, 16), TILES, Direct, (0, 0)),
        (&BOTH, (48, 600, 16), TILES, PrivatePanel, (16, 64)),
        // A shared pack between barriers, packed once by the team.
        (&[Matmul], (13, 80, 400), PANELS, SharedPanel, (400, 400)),
        (&[Linear], (13, 80, 400), PANELS, SharedPanel, (13, 13)),
        // A few rows under a forced pack run the packed product of their rows.
        (&BOTH, (9, 80, 400), PANELS, SharedPanel, (400, 400)),
        (&BOTH, (131, 300, 67), PANELS, SharedPanel, (67, 67)),
        (&BOTH, (1300, 33, 7), PANELS, SharedPanel, (7, 7)),
        (&BOTH, (512, 40, 33), PANELS, SharedPanel, (33, 33)),
        // More rows than features with the bias added by the tile, on both schedules.
        (&[Linear], (400, 80, 9), TILES, PrivatePanel, (9, 36)),
        (&[Linear], (400, 80, 9), PANELS, SharedPanel, (9, 9)),
    ];

    let mut wrong = Vec::new();
    for (calls, shape, schedule, packing, (least, most)) in cases {
        for &call in calls {
            let Some((packed_as, packed)) = team_product((call, schedule), shape, false) else {
                return;
            };
            let columns = packed / shape.1;
            if packed_as != packing
                || !packed.is_multiple_of(shape.1)
                || !(least..=most).contains(&columns)
            {
                wrong.push(format!(
                    "{call:?} {shape:?} {schedule}: {packed_as:?} packed {packed}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
#[cfg(feature = "parallel")]
fn a_refused_pack_falls_back_to_claimed_tiles() {
    for call in [Call::Matmul, Call::Linear] {
        for schedule in ["team4-mnk-edge-tile", "team4-mnk-packed-dynamic"] {
            let Some((packing, packed)) = team_product((call, schedule), (13, 80, 400), true)
            else {
                return;
            };

            assert_ne!(packing, PackingChoice::Direct, "{call:?} {schedule}");
            assert_eq!(packed, 0, "{call:?} {schedule}");
        }
    }
}

#[test]
fn leading_axes_fold_when_their_strides_chain() {
    use crate::ops::matmul::kernels::gemm::setup::folded_rows;
    use crate::tensor::Layout;

    let out = |shape: &[usize]| Layout::from_shape(shape, 4).unwrap();
    let view = |shape: &[usize], strides: &[isize]| {
        Layout::with_offset_strides(shape, 8, strides, 4).unwrap()
    };

    // `(shape, byte strides)` of the left operand, and its rows and their stride.
    type Case = (&'static [usize], &'static [isize], Option<(usize, isize)>);
    let cases: [Case; 14] = [
        (&[2, 3, 5], &[60, 20, 4], Some((6, 20))),
        (&[2, 3, 4, 5], &[240, 80, 20, 4], Some((24, 20))),
        // Extents of one in each position chain whatever their strides.
        (&[1, 3, 5], &[999, 20, 4], Some((3, 20))),
        (&[2, 1, 5], &[20, 999, 4], Some((2, 20))),
        (&[1, 1, 5], &[999, 20, 4], Some((1, 20))),
        (&[2, 1, 3, 1, 5], &[60, 999, 20, 999, 4], Some((6, 20))),
        // K terms and rows narrowed or stepped keep one row stride.
        (&[2, 3, 5], &[96, 32, 4], Some((6, 32))),
        (&[2, 3, 5], &[120, 40, 8], Some((6, 40))),
        // A row repeated along every leading axis.
        (&[4, 3, 5], &[0, 0, 4], Some((12, 0))),
        // Transposed, expanded and narrowed leading axes do not chain.
        (&[2, 3, 5], &[20, 40, 4], None),
        (&[4, 3, 5], &[0, 20, 4], None),
        (&[2, 2, 5], &[60, 20, 4], None),
        (&[2, 3, 4, 5], &[80, 240, 20, 4], None),
        // A matrix has no leading axes to fold.
        (&[3, 5], &[20, 4], None),
    ];
    for (shape, strides, expected) in cases {
        let mut output = shape.to_vec();
        *output.last_mut().unwrap() = 7;
        assert_eq!(
            folded_rows(&view(shape, strides), &out(&output)),
            expected,
            "{shape:?} {strides:?}"
        );
    }

    // An output that is not row-major keeps the batch walk.
    let stepped = Layout::with_offset_strides(&[2, 3, 7], 0, &[168, 56, 8], 4).unwrap();
    assert_eq!(folded_rows(&out(&[2, 3, 5]), &stepped), None);
}

#[test]
#[cfg(feature = "parallel")]
fn a_batch_is_one_launch_shared_by_matrices() {
    let Some(runtime) = forced(Call::Matmul, "team4-mnk-edge-tile") else {
        return;
    };
    // Sixteen products of 13 by 400 over 80 terms: each is large enough to pack and has
    // more rows than run across the right operand.
    let (batch, rows, k, columns) = (16, 13, 80, 400);
    let shape = (rows, k, columns);
    let (left_values, right_values) = operands((batch * rows, k, columns));
    let (_, shared_right) = operands(shape);
    // The right matrix of each product when every product has its own.
    let own_right = |matrix: usize| -> Vec<f32> {
        (0..k * columns)
            .map(|flat| right_values[(matrix * 131 + flat) % right_values.len()])
            .collect()
    };

    let (shared, own) = runtime.enter(|| {
        // Leading axes stored rows first, so they cannot fold into rows of one product.
        let stored = (0..batch * rows * k).map(|flat| {
            let (row, matrix, term) = (flat / (batch * k), flat / k % batch, flat % k);
            left_values[(matrix * rows + row) * k + term]
        });
        let left = Tensor::from_iter(stored, &[rows, batch, k])
            .unwrap()
            .transpose(0, 1)
            .unwrap();

        let right = strided_right(&shared_right, k, columns);
        crate::ops::matmul::kernels::pack::begin_pack_count();
        let values = left.matmul(&right).unwrap().to_vec::<f32>().unwrap();
        let shared = (values, crate::ops::matmul::kernels::pack::end_pack_count());

        let stored = (0..batch * columns * k).map(|flat| {
            let (matrix, column, term) = (flat / (columns * k), flat / k % columns, flat % k);
            right_values[(matrix * 131 + term * columns + column) % right_values.len()]
        });
        let right = Tensor::from_iter(stored, &[batch, columns, k])
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        crate::ops::matmul::kernels::pack::begin_pack_count();
        let values = left.matmul(&right).unwrap().to_vec::<f32>().unwrap();
        (
            shared,
            (values, crate::ops::matmul::kernels::pack::end_pack_count()),
        )
    });

    let expected = |right: &dyn Fn(usize) -> Vec<f32>| -> Vec<u32> {
        (0..batch)
            .flat_map(|matrix| {
                let left = &left_values[matrix * rows * k..][..rows * k];
                bits(&scalar_bits(shape, left, &right(matrix)))
            })
            .collect()
    };

    // One right matrix for every product: each worker packs it once and keeps it. Without a
    // known last-level cache its columns split into blocks that every product packs again.
    assert_eq!(bits(&shared.0), expected(&|_| shared_right.clone()));
    let reports_l3 = runtime
        .cpu_hardware()
        .cache_groups()
        .iter()
        .any(|group| group.level() >= 3 && group.size_bytes().is_some());
    let most = if reports_l3 { 4 } else { batch };
    assert!(
        (1..=most).contains(&(shared.1 / (k * columns))),
        "{}",
        shared.1
    );
    assert_eq!(shared.1 % (k * columns), 0);

    // A right matrix for each product: every one is packed once.
    assert_eq!(bits(&own.0), expected(&own_right));
    assert_eq!(own.1, batch * k * columns);

    for path in runtime.selected_paths() {
        assert_eq!(path.parameters().packing(), PackingChoice::PrivatePanel);
        // A window is a whole matrix once the batch gives every worker its claims, when a
        // known last-level cache holds it.
        if reports_l3 {
            assert_eq!(usize::from(path.tile_n()), columns);
        }
    }
}

#[test]
#[cfg(feature = "parallel")]
fn grain_omitted_team_matches_scalar() {
    if !host_runs_avx2() {
        return;
    }
    let shape = (8usize, 8, 8);
    let (rows, k, columns) = shape;
    let left: Vec<f32> = (0..rows * k)
        .map(|index| (index % 7) as f32 - 3.0)
        .collect();
    let right: Vec<f32> = (0..k * columns).map(|index| (index % 5) as f32).collect();
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .dispatch_mode(DispatchMode::force_schedule(
            ("matmul_cpu_avx2", "1.0.0"),
            ("team2-mnk-packed-dynamic", 2),
        ))
        .build()
        .expect("runtime");
    let values = runtime.enter(|| {
        let left = Tensor::from_iter(left.clone(), &[rows, k]).expect("left");
        let right = Tensor::from_iter(right.clone(), &[k, columns]).expect("right");
        left.matmul(&right).unwrap().to_vec::<f32>().unwrap()
    });
    assert_eq!(
        runtime.selected_paths()[0].configuration().name(),
        "team2-mnk-packed-dynamic"
    );
    assert_eq!(values, scalar_bits(shape, &left, &right));
    let automatic = Runtime::builder()
        .dispatch_trace_limit(1)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("automatic runtime");
    // A product below 512 Ki flops, counting one row more for reading the right operand,
    // stays on one worker; at the floor a team may form.
    for (rows, k, columns, maximum) in [
        (128, 15, 128, 1),
        (128, 16, 128, 4),
        (128, 17, 128, 4),
        (512, 3, 128, 1),
        (512, 4, 128, 4),
        (512, 5, 128, 4),
    ] {
        let shape = (rows, k, columns);
        let left: Vec<f32> = (0..rows * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let right: Vec<f32> = (0..k * columns).map(|i| (i % 5) as f32 * 0.25).collect();
        automatic.clear_selected_paths();
        let values = automatic.enter(|| {
            let left = Tensor::from_iter(left.iter().copied(), &[rows, k]).expect("left");
            let right = Tensor::from_iter(right.iter().copied(), &[k, columns]).expect("right");
            left.matmul(&right).unwrap().to_vec::<f32>().unwrap()
        });
        let expected = scalar_bits(shape, &left, &right);
        for (value, expected) in values.iter().zip(expected) {
            assert_eq!(value.to_bits(), expected.to_bits());
        }
        let path = automatic.selected_paths()[0];
        assert!(path.workers() <= maximum);
        assert_eq!(path.estimated_flops(), (2 * rows * k * columns) as u64);
        assert!(matches!(path.isa(), IsaLane::Avx2 | IsaLane::Avx512));
    }
}

/// A pool with no room for the scratch product of `W Xᵀ`, nor for a pack, leaves a
/// linear call of fewer rows than features to `X Wᵀ` on its operands where they lie: every
/// output is still its chain and one bias add.
#[test]
fn a_refused_scratch_product_runs_the_rows_in_place() {
    if !host_runs_avx2() {
        return;
    }

    // The output is a whole pool class, so the pool charges exactly its bytes.
    let shape = (16, 64, 1024);
    let (rows, k, columns) = shape;
    let (left_values, right_values) = operands(shape);
    let bias_values: Vec<f32> = (0..columns).map(|i| (i % 7) as f32 * 0.15 - 0.4).collect();
    let mut expected = scalar_bits(shape, &left_values, &right_values);
    for (index, value) in expected.iter_mut().enumerate() {
        *value += bias_values[index % columns];
    }

    for refuse in [false, true] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        let values = runtime.enter(|| {
            let left = Tensor::from_iter(left_values.iter().copied(), &[rows, k]).unwrap();
            let right = weight(&right_values, k, columns);
            let bias = Tensor::from_iter(bias_values.iter().copied(), &[columns]).unwrap();
            for operand in [&left, &right, &bias] {
                operand.eval().unwrap();
            }
            if refuse {
                // Room for the output and a page: the scratch product, as large as the
                // output, and every pack are refused.
                let limit = runtime.memory_stats().backing_charge() + 4 * rows * columns + 4096;
                runtime.set_memory_policy(MemoryPolicy::bounded(limit, 0).unwrap());
            }

            left.linear(&right, Some(&bias))
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });

        assert_eq!(bits(&values), bits(&expected), "refuse {refuse}");
    }
}
