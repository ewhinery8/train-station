pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, IndexSpec, Scatter, Tensor,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

pub const ALL: [&Dtype; 17] = [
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

/// The twelve host dtypes of the structural contracts (`HOST_DTYPES`); scatter, `scatter_add` and the selection operations admit all 17 (`ALL`).
pub const HOST: [&Dtype; 12] = [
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
];

pub fn kind<T>(result: Result<T, train_station::TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

pub fn linear(shape: &[usize], coordinate: &[usize]) -> usize {
    coordinate
        .iter()
        .zip(shape)
        .fold(0, |index, (&at, &extent)| index * extent + at)
}

/// Row-major coordinates of `shape`.
pub fn coordinates(shape: &[usize]) -> Vec<Vec<usize>> {
    let count: usize = shape.iter().product();
    (0..count)
        .map(|mut index| {
            let mut coordinate = vec![0; shape.len()];
            for axis in (0..shape.len()).rev() {
                coordinate[axis] = index % shape[axis];
                index /= shape[axis];
            }
            coordinate
        })
        .collect()
}

pub fn distinct(count: usize) -> Vec<f32> {
    (0..count).map(|at| 1.0 + at as f32 * 0.5).collect()
}

/// Values below 100 so every host dtype holds them exactly; Bool alternates.
pub fn small(count: usize, boolean: bool) -> Vec<f32> {
    (0..count)
        .map(|at| {
            let value = (at * 3 + 1) % 100;
            if boolean {
                (value % 2) as f32
            } else {
                value as f32
            }
        })
        .collect()
}

pub fn typed(shape: &[usize], dtype: &Dtype) -> Tensor {
    let count = shape.iter().product();
    let boolean = dtype.identity() == BOOL_DTYPE.identity();
    Tensor::from_iter(small(count, boolean), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub fn as_f32(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}

pub fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub fn ints(values: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

pub fn selection_indices(values: &[i64], shape: &[usize]) -> [Tensor; 2] {
    [
        Tensor::from_iter(values.iter().map(|&value| value as i32), shape).unwrap(),
        ints(values, shape),
    ]
}

/// One gather/scatter case: a table shape, an axis and an index shape, with the I64 index values.
pub struct Case {
    pub table: Vec<usize>,
    pub dim: usize,
    pub index_shape: Vec<usize>,
    pub picks: Vec<i64>,
}

impl Case {
    pub fn new(table: &[usize], dim: usize, index_shape: &[usize]) -> Self {
        let count: usize = index_shape.iter().product();
        let bound = table[dim].max(1);
        // Deterministic and repeating: more positions than slots forces duplicates.
        let picks = (0..count).map(|at| ((at * 7 + 3) % bound) as i64).collect();
        Case {
            table: table.to_vec(),
            dim,
            index_shape: index_shape.to_vec(),
            picks,
        }
    }

    /// Destination coordinate along the table of every index position, in row-major order.
    pub fn destinations(&self) -> Vec<Vec<usize>> {
        coordinates(&self.index_shape)
            .into_iter()
            .zip(&self.picks)
            .map(|(mut coordinate, &pick)| {
                coordinate[self.dim] = pick as usize;
                coordinate
            })
            .collect()
    }

    pub fn index(&self) -> Tensor {
        ints(&self.picks, &self.index_shape)
    }

    pub fn source_shape(&self, grow: usize) -> Vec<usize> {
        self.index_shape
            .iter()
            .map(|extent| extent + grow)
            .collect()
    }
}

pub fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let tables: [&[usize]; 6] = [
        &[5],
        &[3, 4],
        &[2, 3, 4],
        &[2, 0, 3],
        &[1, 3],
        &[2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
    ];
    for table in tables {
        for dim in 0..table.len() {
            if table[dim] == 0 {
                continue;
            }
            // Longer than the axis along dim, the full table, and strictly smaller elsewhere.
            let mut longer = table.to_vec();
            longer[dim] = table[dim] * 2 + 1;
            cases.push(Case::new(table, dim, &longer));
            cases.push(Case::new(table, dim, table));

            let mut smaller = table.to_vec();
            for (axis, extent) in smaller.iter_mut().enumerate() {
                if axis != dim && *extent > 1 {
                    *extent -= 1;
                }
            }
            smaller[dim] = 1;
            cases.push(Case::new(table, dim, &smaller));
        }
    }

    cases
}
