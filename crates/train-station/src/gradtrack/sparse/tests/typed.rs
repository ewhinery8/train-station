//! Dense-chain bit controls for every sparse accumulation transition.

use std::ops::Add;

use crate::dtype::{C64, C128};
use crate::gradtrack::sparse::tests::{observe, save};
use crate::gradtrack::sparse::{Contribution, ItemPosition, Pending, Write, copy_or_add};
use crate::tensor::Tensor;

fn check<E: crate::gradtrack::sparse::ItemScalar + Add<Output = E>>(
    values: &[E; 4],
    bits: fn(E) -> (u64, u64),
) {
    unaligned(values, bits);

    let parent = Tensor::from_iter(values.iter().copied(), &[2, 2]).unwrap();
    let zero = Tensor::zeros_like(&parent).unwrap().to_vec::<E>().unwrap()[0];
    let positions = [
        (ItemPosition::Slab { dim: 0, index: 0 }, vec![0, 1]),
        (ItemPosition::Slab { dim: 0, index: 0 }, vec![0, 1]),
        (ItemPosition::Slab { dim: 1, index: 0 }, vec![0, 2]),
        (ItemPosition::Element { index: 0 }, vec![0]),
        (ItemPosition::Element { index: 0 }, vec![0]),
        (ItemPosition::Slab { dim: 0, index: 1 }, vec![2, 3]),
        (ItemPosition::Slab { dim: 1, index: 1 }, vec![1, 3]),
        (ItemPosition::Slab { dim: 1, index: 0 }, vec![0, 2]),
    ];

    for narrow in [false, true] {
        for initial_dense in [false, true] {
            observe(narrow, || {
                let mut pending = Pending::Empty;
                let mut expected = vec![zero; 4];

                if initial_dense {
                    pending.add(Contribution::Dense(&parent)).unwrap();
                    expected.copy_from_slice(values);
                }

                for (step, (position, indices)) in positions.iter().enumerate() {
                    let mut part = vec![zero; 4];
                    for &index in indices {
                        part[index] = values[(step + index) % values.len()];
                    }

                    let shape: &[usize] = match position {
                        ItemPosition::Element { .. } => &[],
                        _ => &[2],
                    };
                    let gradient =
                        Tensor::from_iter(indices.iter().map(|&index| part[index]), shape).unwrap();

                    pending
                        .add(Contribution::Item(&save(&parent, *position), &gradient))
                        .unwrap();

                    if !initial_dense && step == 0 {
                        expected = part;
                    } else {
                        for (cell, part) in expected.iter_mut().zip(part) {
                            *cell = *cell + part;
                        }
                    }

                    let actual = match &mut pending {
                        Pending::Scatter(scatter) => scatter.cells::<E>().to_vec(),
                        _ => unreachable!("items remain sparse until the final dense contribution"),
                    };

                    assert_eq!(
                        actual.into_iter().map(bits).collect::<Vec<_>>(),
                        expected.iter().copied().map(bits).collect::<Vec<_>>()
                    );
                }

                // Scatter-to-dense preserves the same primal-dtype addition chain.
                pending.add(Contribution::Dense(&parent)).unwrap();
                for (cell, value) in expected.iter_mut().zip(values) {
                    *cell = *cell + *value;
                }

                let actual = pending.into_tensor().unwrap().to_vec::<E>().unwrap();
                assert_eq!(
                    actual.into_iter().map(bits).collect::<Vec<_>>(),
                    expected.into_iter().map(bits).collect::<Vec<_>>()
                );
            });
        }
    }
}

#[repr(align(16))]
#[derive(Debug)]
struct Bytes([u8; 33]);

fn unaligned<E: crate::gradtrack::sparse::ItemScalar + Add<Output = E>>(
    values: &[E; 4],
    bits: fn(E) -> (u64, u64),
) {
    let mut bytes = Bytes([0; 33]);
    let mut target = [values[2], values[3]];
    assert!(2 * size_of::<E>() < bytes.0.len());

    // SAFETY: the byte buffer after its prefix spans two initialized E encodings, and is
    // separate from both the source values and the aligned, initialized target array.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr().cast::<u8>(),
            bytes.0.as_mut_ptr().add(1),
            2 * size_of::<E>(),
        );
        let source = bytes.0.as_ptr().add(1);
        assert!(!source.cast::<E>().is_aligned());
        copy_or_add(source, &mut target, Write::Add);
        assert_eq!(
            target.map(bits),
            [values[2] + values[0], values[3] + values[1]].map(bits)
        );
        copy_or_add(source, &mut target, Write::Store);
    }

    assert_eq!(target.map(bits), [values[0], values[1]].map(bits));
}

#[test]
fn f64_sparse_transitions_match_the_dense_arrival_chain_bit_for_bit() {
    check(&[-0.0, 1.0 + 2f64.powi(-35), -2.5, 4.0], |value| {
        (value.to_bits(), 0)
    });
}

#[test]
fn complex_sparse_transitions_normalize_and_add_both_native_components() {
    check(
        &[
            C64::new(-0.0, -0.0),
            C64::new(1.25, -2.5),
            C64::new(-3.0, 0.5),
            C64::new(4.0, -1.0),
        ],
        |value| (u64::from(value.re.to_bits()), u64::from(value.im.to_bits())),
    );
    check(
        &[
            C128::new(-0.0, -0.0),
            C128::new(1.0 + 2f64.powi(-35), -2.5 + 2f64.powi(-36)),
            C128::new(-3.0, 0.5),
            C128::new(4.0, -1.0),
        ],
        |value| (value.re.to_bits(), value.im.to_bits()),
    );
}
