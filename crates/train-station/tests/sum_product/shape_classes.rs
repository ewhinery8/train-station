//! Small logical fixtures shared by the typed reduction integration sweeps.
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128, C128_DTYPE, Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};

pub(crate) fn dtypes() -> [&'static Dtype; 17] {
    [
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
    ]
}

pub(crate) fn differentiable(dtype: &Dtype) -> bool {
    dtype.caps().real_float || dtype.caps().complex
}

pub(crate) fn tensor(values: &[C128], shape: &[usize], dtype: &Dtype) -> Tensor {
    if dtype.caps().complex {
        Tensor::from_iter(values.iter().copied(), shape)
            .unwrap()
            .cast(dtype)
            .unwrap()
    } else {
        Tensor::from_iter(values.iter().map(|value| value.re), shape)
            .unwrap()
            .cast(dtype)
            .unwrap()
    }
}

pub(crate) fn read(input: &Tensor) -> Vec<C128> {
    input.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap()
}

pub(crate) fn assert_values(actual: &Tensor, expected: &[C128]) {
    let rounded = tensor(expected, actual.shape(), actual.dtype());
    let tolerance = match actual.dtype().identity().name {
        "f64" | "c128" => 2.0e-12,
        "f16" => 0.002,
        "bf16" => 0.016,
        _ => 4.0e-6,
    };

    let actual_values = read(actual);
    let expected_values = read(&rounded);
    assert_eq!(actual_values.len(), expected_values.len());

    for (index, (actual, expected)) in actual_values.iter().zip(expected_values).enumerate() {
        for (got, want) in [(actual.re, expected.re), (actual.im, expected.im)] {
            assert!(
                got == want
                    || (got.is_nan() && want.is_nan())
                    || (got.is_finite()
                        && want.is_finite()
                        && (got - want).abs() <= tolerance * want.abs().max(1.0)),
                "{} element {index}: got {actual:?}, expected {expected:?}",
                rounded.dtype().identity().name
            );
        }
    }
}

pub(crate) struct Class {
    pub(crate) leaf: Tensor,
    pub(crate) input: Tensor,
    pub(crate) values: Vec<C128>,
    /// Stored leaf position of each logical input position.
    pub(crate) source: Vec<usize>,
}

pub(crate) fn shape_classes(dtype: &Dtype) -> Vec<Class> {
    let shapes: &[&[usize]] = &[
        &[],
        &[1],
        &[7],
        &[8],
        &[2, 4],
        &[2, 2, 4],
        &[4, 1, 2],
        &[16, 1],
        &[1, 1, 1],
        &[2, 2, 5, 3, 2],
        &[2, 3],
        &[2, 3, 4],
        &[4, 1, 3],
        &[3, 17],
        &[37, 33],
        &[2, 1, 2, 1, 2, 1, 2, 1, 3],
        &[0],
        &[2, 0],
        &[0, 3],
    ];

    let make = |shape: &[usize]| {
        let values: Vec<C128> = (0..shape.iter().product())
            .map(|index| {
                if dtype.caps().complex {
                    [
                        C128::new(1.0, 0.0),
                        C128::new(0.0, 1.0),
                        C128::new(-1.0, 0.0),
                        C128::new(0.0, -1.0),
                    ][index % 4]
                } else if differentiable(dtype) {
                    C128::new(if index % 3 == 0 { -1.0 } else { 1.0 }, 0.0)
                } else {
                    C128::new((index % 2) as f64, 0.0)
                }
            })
            .collect();

        let leaf = tensor(&values, shape, dtype)
            .requires_grad(differentiable(dtype))
            .unwrap();

        Class {
            input: leaf.clone(),
            source: (0..values.len()).collect(),
            leaf,
            values,
        }
    };

    let mut classes: Vec<Class> = shapes.iter().map(|shape| make(shape)).collect();
    let mut transposed = make(&[3, 4]);
    transposed.input = transposed.leaf.transpose(0, 1).unwrap();
    transposed.source = (0..12).map(|index| (index % 3) * 4 + index / 3).collect();
    classes.push(transposed);

    let mut offset = make(&[3, 4]);
    offset.input = offset.leaf.narrow(0, 1, 2).unwrap();
    offset.source = (4..12).collect();
    classes.push(offset);

    let mut expanded = make(&[1, 4]);
    expanded.input = expanded.leaf.expand(&[3, 4]).unwrap();
    expanded.source = (0..12).map(|index| index % 4).collect();
    classes.push(expanded);

    classes
}

pub(crate) fn axes(shape: &[usize]) -> Vec<Vec<isize>> {
    if shape.is_empty() {
        return vec![vec![], vec![0], vec![-1]];
    }

    let rank = shape.len() as isize;
    let mut axes = vec![vec![]];

    for axis in 0..rank {
        axes.push(vec![axis]);
        axes.push(vec![axis - rank]);
        for other in axis + 1..rank.min(3) {
            axes.push(vec![axis, other]);
            axes.push(vec![other, axis]);
            axes.push(vec![axis - rank, other - rank]);
        }
    }

    if rank == 3 {
        axes.push(vec![2, 0, 1]);
    }
    if rank == 5 {
        axes.push(vec![0, 4]);
        axes.push(vec![1, 3]);
    }

    axes.push((0..rank).collect());
    axes.push((0..rank).rev().collect());

    if shape.len() == 9 {
        axes.push(vec![1, 4, 8]);
        axes.push(vec![0, 2, 4, 6]);
    }

    axes
}

/// Scalar-coordinate definition of the output slot and reduction cardinality.
pub(crate) fn groups(shape: &[usize], dims: &[isize]) -> (Vec<usize>, usize, usize) {
    let reduced: Vec<bool> = (0..shape.len())
        .map(|axis| {
            dims.is_empty()
                || dims
                    .iter()
                    .any(|&dim| dim.rem_euclid(shape.len() as isize) as usize == axis)
        })
        .collect();
    let count = shape
        .iter()
        .enumerate()
        .filter(|(axis, _)| !reduced[*axis])
        .map(|(_, &extent)| extent)
        .product();
    let extent = shape
        .iter()
        .enumerate()
        .filter(|(axis, _)| reduced[*axis])
        .map(|(_, &extent)| extent)
        .product();
    let slots = (0..shape.iter().product())
        .map(|mut flat| {
            let mut slot = 0;
            let mut stride = 1;

            for axis in (0..shape.len()).rev() {
                let coordinate = flat % shape[axis];
                flat /= shape[axis];
                if !reduced[axis] {
                    slot += coordinate * stride;
                    stride *= shape[axis];
                }
            }

            slot
        })
        .collect();

    (slots, count, extent)
}

pub(crate) fn seed(output: &Tensor) -> (Tensor, Vec<C128>) {
    let values: Vec<C128> = (0..output.numel())
        .map(|index| {
            C128::new(
                [0.5, -1.0, 1.5, -0.25][index % 4],
                if output.dtype().caps().complex {
                    [0.25, -0.5][index % 2]
                } else {
                    0.0
                },
            )
        })
        .collect();

    (tensor(&values, output.shape(), output.dtype()), values)
}

pub(crate) fn assert_axis_errors(
    dtype: &Dtype,
    apply: impl Fn(&Tensor, &[isize]) -> Result<Tensor, train_station::TensorError>,
) {
    use train_station::ErrorKind;

    for shape in [&[][..], &[2, 0], &[1; 9]] {
        let input = Tensor::zeros(shape).unwrap().cast(dtype).unwrap();
        let rank = shape.len().max(1) as isize;

        for (dims, expected) in [
            (vec![rank], ErrorKind::Index),
            (vec![-rank - 1], ErrorKind::Index),
            (vec![0, -rank], ErrorKind::Shape),
        ] {
            assert_eq!(
                apply(&input, &dims).map(|_| ()).unwrap_err().kind(),
                expected
            );
        }
    }
}
