//! Complex `copy_host`: the complex `contiguous` materializer.
//!
//! `Tensor::contiguous` applies the registered host copy to a strided complex view, so the
//! registry declares C64 and C128 for it; `copy_public` covers the public snapshot `copy_`.
//! Each scenario is one forward row (the view's logical content, bit for bit: both zeros,
//! subnormals, the largest finite values, infinities and NaN in either component) and one seeded
//! VJP row (the cotangent returns unchanged to the source's layout, an expanded view summing its
//! repeats), judged against an independent real-coordinate expectation and LibTorch's clone. The
//! destination operand is unused and untracked, as in the half rows.
use super::{Pair, Scenario, encode};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

/// How the source is read from its storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum View {
    Packed,
    /// Storage is `[cols, rows]`; the view is its transpose `[rows, cols]`.
    Transposed,
    /// One leading sentinel element; the view is the rest.
    Offset,
    /// Storage `[1, n]`, viewed as `[REPEATS, n]`.
    Expanded,
}

/// A name, the source's logical shape and how it is viewed.
const SHAPES: [(&str, &[usize], View); 8] = [
    ("packed", &[6], View::Packed),
    ("transposed", &[3, 4], View::Transposed),
    ("tiles", &[33, 65], View::Transposed),
    ("offset", &[17], View::Offset),
    ("expanded", &[1, 5], View::Expanded),
    ("scalar", &[], View::Packed),
    ("empty", &[0, 3], View::Packed),
    ("large", &[256, 256], View::Transposed),
];

/// The expanded view's row count.
const REPEATS: usize = 4;

/// Components whose copy would change a bit if flushed, rounded or sign-flipped, exact in the
/// dtype's own component width.
fn edges(narrow: bool) -> [f64; 9] {
    if narrow {
        [
            0.0,
            -0.0,
            f64::from(f32::from_bits(1)),
            f64::from(f32::MIN_POSITIVE),
            f64::from(f32::MAX),
            -f64::from(f32::MAX),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]
    } else {
        [
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]
    }
}

/// Source elements: every edge in each component first, then ordinary dyadic values.
fn data(count: usize, narrow: bool) -> Vec<Pair> {
    let edge = edges(narrow);
    (0..count)
        .map(|index| {
            if index < edge.len() {
                (edge[index], edge[(index + 3) % edge.len()])
            } else {
                (
                    ((index % 13) as f64 - 6.0) / 8.0,
                    ((index % 7) as f64 - 3.0) / 4.0,
                )
            }
        })
        .collect()
}

/// Cotangents with unequal components of alternating sign; finite, so repeats sum exactly.
fn seeds(count: usize) -> Vec<Pair> {
    (0..count)
        .map(|index| {
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            (
                sign * ((index % 17) as f64 + 1.0) * 0.125,
                -sign * ((index % 5) as f64 + 1.0) * 0.25,
            )
        })
        .collect()
}

fn strides(shape: &[usize], width: isize) -> Vec<isize> {
    let mut result = vec![width; shape.len()];
    let mut acc = width;

    for axis in (0..shape.len()).rev() {
        result[axis] = acc;
        acc *= shape[axis] as isize;
    }

    result
}

/// Moves row-major `[rows, cols]` elements to the `[cols, rows]` storage that transposes back.
fn transposed<T: Copy + Default>(values: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut result = vec![T::default(); values.len()];

    for row in 0..rows {
        for col in 0..cols {
            result[col * rows + row] = values[row * cols + col];
        }
    }

    result
}

fn leaf(
    name: &str,
    dtype: &str,
    base: (&[usize], Vec<u8>),
    layout: TensorLayout,
    identity: (Option<&str>, ViewRecipe),
) -> (StorageBase, FixtureTensor) {
    (
        StorageBase::typed(name, dtype, (base.0.to_vec(), base.1)),
        FixtureTensor::new(
            name,
            layout,
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: identity.0.map(str::to_string),
                view_recipe: identity.1,
            },
        ),
    )
}

fn scenario(label: &str, shape: &[usize], view: View, narrow: bool) -> Scenario {
    let dtype = if narrow { "c64" } else { "c128" };
    let width: isize = if narrow { 8 } else { 16 };
    let count: usize = shape.iter().product();
    let raw = data(count, narrow);

    // The logical output, then the storage the source is read from and its shape.
    let (logical_shape, logical, base_shape, base): (Vec<usize>, Vec<Pair>, Vec<usize>, Vec<Pair>) =
        match view {
            View::Packed => (shape.to_vec(), raw.clone(), shape.to_vec(), raw.clone()),
            View::Transposed => (
                shape.to_vec(),
                raw.clone(),
                vec![shape[1], shape[0]],
                transposed(&raw, shape[0], shape[1]),
            ),
            View::Offset => {
                let mut base = vec![(7.0, -7.0)];
                base.extend(&raw);
                (shape.to_vec(), raw.clone(), vec![count + 1], base)
            }
            View::Expanded => (
                vec![REPEATS, shape[1]],
                (0..REPEATS).flat_map(|_| raw.iter().copied()).collect(),
                shape.to_vec(),
                raw.clone(),
            ),
        };

    let out_count: usize = logical_shape.iter().product();
    let seed = seeds(out_count);

    // The gradient of the source's storage: the seed scattered back through the view.
    let gradient: Vec<Pair> = match view {
        View::Packed => seed.clone(),
        View::Transposed => transposed(&seed, shape[0], shape[1]),
        View::Offset => std::iter::once((0.0, 0.0))
            .chain(seed.iter().copied())
            .collect(),
        View::Expanded => (0..shape[1])
            .map(|col| {
                (0..REPEATS).fold((0.0, 0.0), |acc, row| {
                    let item = seed[row * shape[1] + col];
                    (acc.0 + item.0, acc.1 + item.1)
                })
            })
            .collect(),
    };

    let (view_strides, offset, recipe) = match view {
        View::Packed => (strides(shape, width), 0, ViewRecipe::Identity),
        View::Transposed => (
            vec![width, shape[0] as isize * width],
            0,
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ),
        View::Offset => (
            vec![width],
            width as usize,
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: count + 1,
            },
        ),
        View::Expanded => (
            vec![0, width],
            0,
            ViewRecipe::Expand {
                shape: logical_shape.clone(),
            },
        ),
    };

    let dest = leaf(
        "dest",
        dtype,
        (
            &logical_shape,
            encode(&vec![(0.0, 0.0); out_count], &logical_shape, narrow)
                .bytes()
                .to_vec(),
        ),
        TensorLayout {
            shape: logical_shape.clone(),
            byte_strides: strides(&logical_shape, width),
            byte_offset: 0,
        },
        (None, ViewRecipe::Identity),
    );

    let source = leaf(
        "source",
        dtype,
        (
            &base_shape,
            encode(&base, &base_shape, narrow).bytes().to_vec(),
        ),
        TensorLayout {
            shape: logical_shape.clone(),
            byte_strides: view_strides,
            byte_offset: offset,
        },
        (Some("leaf-source"), recipe),
    );

    Scenario {
        name: format!("complex_{dtype}_copy_{label}"),
        fixture: Fixture::new(vec![dest.0, source.0], vec![dest.1, source.1]),
        output: encode(&logical, &logical_shape, narrow),
        gradients: vec![encode(&gradient, &base_shape, narrow)],
        seed: encode(&seed, &logical_shape, narrow),
        attributes: Vec::new(),
        narrow,
    }
}

/// Every scenario of both widths.
pub(super) fn scenarios() -> Vec<Scenario> {
    [true, false]
        .into_iter()
        .flat_map(|narrow| {
            SHAPES
                .iter()
                .map(move |(label, shape, view)| scenario(label, shape, *view, narrow))
        })
        .collect()
}

#[cfg(test)]
mod tests;
