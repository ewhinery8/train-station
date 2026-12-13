pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, U8_DTYPE, U16_DTYPE,
    U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

/// Every built-in numeric storage dtype accepted by joins.
pub const JOINABLE: [&Dtype; 17] = [
    &F32_DTYPE,
    &BOOL_DTYPE,
    &I64_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &I16_DTYPE,
    &U16_DTYPE,
    &I32_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &I128_DTYPE,
    &U128_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
];

pub fn stack_runtime(inner_runs: bool) -> train_station::Runtime {
    use train_station::kernel::DispatchMode;
    use train_station::runtime::CpuExecutionOptions;
    use train_station::{BuiltinCpuProvider, Runtime};

    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_trace_limit(64)
        .dispatch_mode(DispatchMode::force_schedule(
            ("stack_cpu", "1.0.0"),
            (
                if inner_runs {
                    "stack-inner-runs-serial"
                } else {
                    "opaque-serial"
                },
                1,
            ),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

pub fn kind<T>(result: Result<T, train_station::TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

/// Distinct element values of one input.
pub fn values(seed: usize, count: usize) -> Vec<f32> {
    (0..count).map(|at| (seed * 1000 + at + 1) as f32).collect()
}

/// Values below 100 so every dtype, I8 included, holds them exactly; Bool alternates.
pub fn small_values(seed: usize, count: usize, boolean: bool) -> Vec<f32> {
    (0..count)
        .map(|at| {
            let value = (seed * 37 + at * 3 + 1) % 100;
            if boolean {
                (value % 2) as f32
            } else {
                value as f32
            }
        })
        .collect()
}

pub fn typed(seed: usize, shape: &[usize], dtype: &Dtype) -> Tensor {
    let count = shape.iter().product();
    let boolean = dtype.identity() == BOOL_DTYPE.identity();
    Tensor::from_iter(small_values(seed, count, boolean), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub fn as_f32(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}

/// Output index of every element of every input, by the row-major concatenation formula.
pub fn concatenate_positions(shapes: &[Vec<usize>], dim: usize) -> (Vec<usize>, Vec<Vec<usize>>) {
    let first = &shapes[0];
    let outer: usize = first[..dim].iter().product();
    let inner: usize = first[dim + 1..].iter().product();
    let total: usize = shapes.iter().map(|shape| shape[dim]).sum();
    let mut output_shape = first.clone();
    output_shape[dim] = total;
    let mut offset = 0;
    let positions = shapes
        .iter()
        .map(|shape| {
            let extent = shape[dim];
            let mut map = Vec::new();
            for block in 0..outer {
                for step in 0..extent {
                    for at in 0..inner {
                        map.push((block * total + offset + step) * inner + at);
                    }
                }
            }
            offset += extent;
            map
        })
        .collect();

    (output_shape, positions)
}

/// Output index of every element of every input, by the row-major stacking formula.
pub fn stack_positions(shape: &[usize], count: usize, dim: usize) -> (Vec<usize>, Vec<Vec<usize>>) {
    let outer: usize = shape[..dim].iter().product();
    let inner: usize = shape[dim..].iter().product();
    let mut output_shape = shape.to_vec();
    output_shape.insert(dim, count);
    let positions = (0..count)
        .map(|piece| {
            let mut map = Vec::new();
            for block in 0..outer {
                for at in 0..inner {
                    map.push((block * count + piece) * inner + at);
                }
            }
            map
        })
        .collect();

    (output_shape, positions)
}

/// Joins fresh inputs with `join`, then checks shape, values and the distinct-weight gradient
/// of every input against `(output_shape, positions)`.
pub fn check_join(
    shapes: &[Vec<usize>],
    (output_shape, positions): (Vec<usize>, Vec<Vec<usize>>),
    join: impl Fn(&[&Tensor]) -> Tensor,
) {
    let leaves: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(seed, shape)| {
            Tensor::from_iter(values(seed, shape.iter().product()), shape)
                .unwrap()
                .requires_grad(true)
                .unwrap()
        })
        .collect();
    let refs: Vec<&Tensor> = leaves.iter().collect();
    let joined = join(&refs);
    assert_eq!(joined.shape(), output_shape);

    let count: usize = output_shape.iter().product();
    let mut expected = vec![f32::NAN; count];
    for (seed, map) in positions.iter().enumerate() {
        for (at, &position) in map.iter().enumerate() {
            expected[position] = values(seed, map.len())[at];
        }
    }
    assert_eq!(joined.to_vec::<f32>().unwrap(), expected);

    let weights = Tensor::from_iter((0..count).map(|at| (at + 1) as f32), &output_shape).unwrap();
    joined
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    for ((leaf, shape), map) in leaves.iter().zip(shapes).zip(&positions) {
        let gradient = leaf.grad().expect("input gradient");
        assert_eq!(gradient.shape(), shape.as_slice());
        let want: Vec<f32> = map.iter().map(|&position| (position + 1) as f32).collect();
        assert_eq!(gradient.to_vec::<f32>().unwrap(), want);
    }
}

pub fn concatenate_cases() -> Vec<(Vec<Vec<usize>>, usize)> {
    vec![
        (vec![vec![3], vec![1], vec![2]], 0),
        (vec![vec![2, 3], vec![4, 3]], 0),
        (vec![vec![2, 3], vec![2, 1], vec![2, 2]], 1),
        (vec![vec![2, 3, 2], vec![1, 3, 2], vec![3, 3, 2]], 0),
        (vec![vec![2, 1, 2], vec![2, 4, 2]], 1),
        (vec![vec![2, 3, 1], vec![2, 3, 3], vec![2, 3, 2]], 2),
        // Zero-extent pieces contribute nothing, on the join axis and beside it.
        (vec![vec![0], vec![2], vec![0], vec![1]], 0),
        (vec![vec![2, 0, 3], vec![2, 2, 3], vec![2, 0, 3]], 1),
        (vec![vec![0, 3], vec![0, 3]], 0),
        (vec![vec![2, 0], vec![2, 0]], 1),
        // Rank 10 spills the inline layout metadata to the heap.
        (
            vec![
                vec![2, 1, 1, 1, 1, 1, 1, 1, 1, 2],
                vec![2, 1, 1, 1, 1, 1, 1, 1, 3, 2],
            ],
            8,
        ),
        (
            vec![
                vec![1, 2, 1, 1, 1, 1, 1, 1, 1, 2],
                vec![3, 2, 1, 1, 1, 1, 1, 1, 1, 2],
            ],
            0,
        ),
    ]
}
