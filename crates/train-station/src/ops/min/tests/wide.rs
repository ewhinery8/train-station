//! Wide tie splits: packed rows, contiguous row groups, and a transposed gather.

use crate::dtype::{Bf16, F16};
use crate::gradtrack::BackwardOptions;
use crate::ops::min::tiles::Real;
use crate::ops::shared::reduction::ReduceOptions;
use crate::tensor::Tensor;

#[test]
fn wide_tie_scatter_matches_divide_then_mask() {
    for minimum in [true, false] {
        wide::<f32>(minimum);
        wide::<f64>(minimum);
        wide::<F16>(minimum);
        wide::<Bf16>(minimum);
    }
}

fn sample(row: usize, col: usize) -> f64 {
    if col == 1 || col == 3 {
        1.0
    } else if col == 5 || col == 12 || col == 14 {
        9.0
    } else if row <= 1 {
        2.0
    } else {
        4.0
    }
}

fn wide<E: Real>(minimum: bool) {
    let row_seeds: Vec<f64> = (0..9).map(|row| -((row + 1) as f64)).collect();
    let col_seeds: Vec<f64> = (0..17).map(|col| -0.5 * (col + 1) as f64).collect();
    let data: Vec<E> = (0..9)
        .flat_map(|row| (0..17).map(move |col| E::from_number(sample(row, col))))
        .collect();

    let contiguous = Tensor::from_iter(data.clone(), &[9, 17])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    assert_bits(
        &backward(contiguous, (1, minimum), &row_seeds),
        &expected::<E>([9, 17], sample, (1, &row_seeds, minimum)),
    );

    let contiguous = Tensor::from_iter(data.clone(), &[9, 17])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    assert_bits(
        &backward(contiguous, (0, minimum), &col_seeds),
        &expected::<E>([9, 17], sample, (0, &col_seeds, minimum)),
    );

    let viewed = Tensor::from_iter(data, &[9, 17])
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert!(!viewed.layout().is_contiguous());

    assert_bits(
        &backward(viewed, (0, minimum), &row_seeds),
        &expected::<E>(
            [17, 9],
            |row, col| sample(col, row),
            (0, &row_seeds, minimum),
        ),
    );
}

fn backward<E: Real>(input: Tensor, reduce: (usize, bool), seeds: &[f64]) -> Vec<E> {
    let (dim, minimum) = reduce;
    let seed =
        Tensor::from_iter(seeds.iter().copied().map(E::from_number), &[seeds.len()]).unwrap();

    let reduced = if minimum {
        input.min_dims(&ReduceOptions::new([dim as isize], false))
    } else {
        input.max_dims(&ReduceOptions::new([dim as isize], false))
    }
    .unwrap();

    reduced
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..BackwardOptions::default()
        })
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.dtype().identity(), input.dtype().identity());

    gradient.to_vec().unwrap()
}

fn expected<E: Real>(
    shape: [usize; 2],
    value: impl Fn(usize, usize) -> f64,
    reduce: (usize, &[f64], bool),
) -> Vec<E> {
    let (dim, seeds, minimum) = reduce;
    let (rows, cols) = (shape[0], shape[1]);
    let mut out = vec![E::from_number(0.0); rows * cols];

    if dim == 1 {
        for row in 0..rows {
            let line: Vec<f64> = (0..cols).map(|col| value(row, col)).collect();
            for (col, element) in split::<E>(&line, seeds[row], minimum)
                .into_iter()
                .enumerate()
            {
                out[row * cols + col] = element;
            }
        }
    } else {
        for col in 0..cols {
            let line: Vec<f64> = (0..rows).map(|row| value(row, col)).collect();
            for (row, element) in split::<E>(&line, seeds[col], minimum)
                .into_iter()
                .enumerate()
            {
                out[row * cols + col] = element;
            }
        }
    }

    out
}

fn split<E: Real>(values: &[f64], scale: f64, minimum: bool) -> Vec<E> {
    let mut selected = values[0];
    let mut ties = usize::from(!selected.is_nan());

    for &next in &values[1..] {
        let wins = !selected.is_nan()
            && (next.is_nan()
                || if minimum {
                    next < selected
                } else {
                    next > selected
                });
        if wins {
            selected = next;
            ties = usize::from(!selected.is_nan());
        } else if next == selected {
            ties += 1;
        }
    }

    let share = E::from_number(scale).divided(ties);
    let blank = E::from_number(share.number() * 0.0);
    values
        .iter()
        .map(|&item| if item == selected { share } else { blank })
        .collect()
}

fn assert_bits<E: Copy>(found: &[E], expected: &[E]) {
    assert_eq!(found.len(), expected.len());
    for (index, (got, want)) in found.iter().zip(expected).enumerate() {
        assert_eq!(storage_bits(got), storage_bits(want), "index {index}");
    }
}

fn storage_bits<E: Copy>(value: &E) -> u64 {
    let size = size_of::<E>();
    let mut bytes = [0u8; 8];

    // SAFETY: `value` is a live Copy element and `bytes` covers its size.
    unsafe {
        std::ptr::copy_nonoverlapping((value as *const E).cast::<u8>(), bytes.as_mut_ptr(), size);
    }

    bytes
        .iter()
        .take(size)
        .enumerate()
        .fold(0u64, |acc, (index, byte)| {
            acc | (u64::from(*byte) << (8 * index))
        })
}
