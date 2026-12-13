//! Metadata getters, the reshape family, `permute`/`transpose`/`expand` and
//! `narrow`/`slice`/`select`/`unfold`: values and gradients against coordinate references,
//! argument bounds, strict reshape, empty and heap-rank shapes, and storage aliasing.
//!
//! Strict view API DIV:
//! - `reshape` and `flatten` refuse a non-compact row-major source;
//! - `reshape` and `expand` take unsigned extents, with no `-1` inference;
//! - `slice` bounds are strict and never clamp (`index` slices clamp).
//!
//! `narrow(dim, start, length)` follows the PyTorch signature.
use train_station::runtime::CPU_DEVICE;
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, SliceRange, Tensor,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE, Unfold,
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

const SHAPES: [&[usize]; 6] = [
    &[],
    &[1],
    &[0],
    &[2, 0, 3],
    &[3, 4],
    &[2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
];

fn values(count: usize) -> Vec<f32> {
    (0..count).map(|value| value as f32 * 0.25 + 1.0).collect()
}

fn leaf(shape: &[usize]) -> Tensor {
    Tensor::from_iter(values(shape.iter().product()), shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn plain(shape: &[usize]) -> Tensor {
    Tensor::from_iter(values(shape.iter().product()), shape).unwrap()
}

/// Row-major coordinates of `shape`.
fn coordinates(shape: &[usize]) -> Vec<Vec<usize>> {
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

fn linear(shape: &[usize], coordinate: &[usize]) -> usize {
    coordinate
        .iter()
        .zip(shape)
        .fold(0, |index, (&at, &extent)| index * extent + at)
}

fn kind<T>(result: Result<T, train_station::TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

/// Builds the view of a requires-grad leaf, then checks its shape, its values against the
/// source coordinate map, and the gradient of a distinct-weight sum against the same map.
fn check_view(
    (base_shape, view_shape): (&[usize], &[usize]),
    view: impl Fn(&Tensor) -> Tensor,
    source: impl Fn(&[usize]) -> Vec<usize>,
) {
    let base = leaf(base_shape);
    let output = view(&base);
    assert_eq!(output.shape(), view_shape);

    let map: Vec<usize> = coordinates(view_shape)
        .iter()
        .map(|coordinate| linear(base_shape, &source(coordinate)))
        .collect();
    let source_values = values(base.numel());
    let expected: Vec<f32> = map.iter().map(|&index| source_values[index]).collect();
    assert_eq!(output.to_vec::<f32>().unwrap(), expected);

    let weights = Tensor::from_iter((0..map.len()).map(|at| (at + 1) as f32), view_shape).unwrap();
    output
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let mut gradient = vec![0.0f32; base.numel()];
    for (at, &index) in map.iter().enumerate() {
        gradient[index] += (at + 1) as f32;
    }

    let seen = base.grad().expect("leaf gradient");
    assert_eq!(seen.shape(), base_shape);
    assert_eq!(seen.to_vec::<f32>().unwrap(), gradient);
}

/// Source coordinate of a compact reshape: the row-major index is kept.
fn unravel(shape: &[usize], index: usize) -> Vec<usize> {
    coordinates(shape).swap_remove(index)
}

mod axis_views;
mod errors;
mod flatten_ranges;
mod getters;
mod reshape_family;
mod windows;
