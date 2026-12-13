//! The encoded key: fingerprint quality, the window sink, the repeated-identity
//! marker and the exact compare.

use super::super::digest::fold_bytes;
use super::super::key::{AttributeKey, KeyFacts};
use crate::kernel::KernelSignature;
use crate::operation::{Numerics, OperationIdentity, TensorSpec};
use crate::plan::Identity;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{F32_DTYPE, F64_DTYPE};

const ADD: OperationIdentity = OperationIdentity {
    name: "add",
    version: "1.0.0",
};

fn spec(elements: usize, wide: bool) -> TensorSpec<Layout> {
    let (dtype, width) = if wide {
        (F64_DTYPE.identity(), 8)
    } else {
        (F32_DTYPE.identity(), 4)
    };
    TensorSpec::new(
        dtype,
        Layout::from_shape(&[elements], width).unwrap(),
        CPU_DEVICE,
    )
}

/// The key bytes of an operation over `inputs` and `outputs`, or `None` past the window.
fn key(
    inputs: &[TensorSpec<Layout>],
    outputs: &[TensorSpec<Layout>],
    window: usize,
) -> Option<Vec<u8>> {
    let inputs: Vec<_> = inputs.iter().map(TensorSpec::as_borrowed).collect();
    let outputs: Vec<_> = outputs.iter().map(TensorSpec::as_borrowed).collect();
    let facts = KeyFacts {
        operation: ADD,
        attributes: AttributeKey::Unit,
        signature: KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        worker_limit: 4,
        preferred_numa: None,
    };
    let mut bytes = vec![0u8; window];
    let mut identity = Identity::windowed(&mut bytes);
    facts.encode(&mut identity);
    let (length, valid) = (identity.len(), identity.is_valid());
    valid.then(|| bytes[..length].to_vec())
}

#[test]
fn the_fingerprint_is_a_stable_pure_function_of_the_bytes() {
    assert_eq!(fold_bytes(b""), fold_bytes(b""));
    assert_ne!(fold_bytes(b""), fold_bytes(&[0]));
    assert_ne!(fold_bytes(&[0]), fold_bytes(&[0, 0]));
    assert_ne!(fold_bytes(&[0; 31]), fold_bytes(&[0; 32]));
    assert_ne!(fold_bytes(&[0; 32]), fold_bytes(&[0; 33]));
    // Pinned so that an exported table survives a refactor of the hash: it is never
    // read back from a blob, but equal bytes must keep indexing the same set.
    assert_eq!(
        fold_bytes(b"train-station tuning key"),
        0x6b73_4d4d_f021_745b
    );
}

#[test]
fn every_single_bit_flip_changes_the_fingerprint() {
    for length in [1usize, 7, 8, 9, 31, 32, 33, 63, 64, 65, 300, 444, 1024] {
        let base: Vec<u8> = (0..length).map(|index| (index * 31 + 7) as u8).collect();
        let reference = fold_bytes(&base);
        for position in 0..length {
            for bit in 0..8 {
                let mut flipped = base.clone();
                flipped[position] ^= 1 << bit;
                assert_ne!(
                    fold_bytes(&flipped),
                    reference,
                    "length {length} byte {position} bit {bit}"
                );
            }
        }
    }
}

#[test]
fn the_low_bits_that_index_a_table_are_spread() {
    let mut sets = [0u32; 64];
    for elements in 0..4096usize {
        let bytes = key(
            &[spec(elements + 1, false)],
            &[spec(elements + 1, false)],
            1024,
        )
        .unwrap();
        sets[fold_bytes(&bytes) as usize & 63] += 1;
    }
    // 4096 keys over 64 sets: the expected load is 64; a good hash stays well inside 2x.
    assert!(
        sets.iter().all(|&load| (24..=140).contains(&load)),
        "{sets:?}"
    );
}

#[test]
fn a_repeated_identity_costs_one_marker_and_a_changed_one_names_itself() {
    let same = key(
        &[spec(4096, false), spec(4096, false)],
        &[spec(4096, false)],
        1024,
    )
    .unwrap();
    let single = key(&[spec(4096, false)], &[spec(4096, false)], 1024).unwrap();
    let widened = key(
        &[spec(4096, false), spec(4096, true)],
        &[spec(4096, false)],
        1024,
    )
    .unwrap();
    assert!(
        same.len() <= 320,
        "a three-spec add key is compact: {}",
        same.len()
    );
    assert!(
        same.len() < single.len() + 80,
        "the third spec adds layout words only"
    );
    assert_ne!(
        same, widened,
        "another dtype in the same position is another key"
    );
    assert!(
        widened.len() > same.len(),
        "a new identity is named in full"
    );
    let swapped = key(
        &[spec(4096, true), spec(4096, false)],
        &[spec(4096, false)],
        1024,
    )
    .unwrap();
    assert_ne!(widened, swapped, "order is part of the key");
    let other_shape = key(
        &[spec(4097, false), spec(4096, false)],
        &[spec(4096, false)],
        1024,
    )
    .unwrap();
    assert_ne!(same, other_shape);
}

#[test]
fn a_key_longer_than_its_window_is_invalid_not_truncated() {
    let inputs = [spec(4096, false), spec(4096, false)];
    let outputs = [spec(4096, false)];
    let full = key(&inputs, &outputs, 1024).unwrap();
    assert!(key(&inputs, &outputs, full.len()).is_some());
    for window in [0, 1, full.len() / 2, full.len() - 1] {
        assert!(key(&inputs, &outputs, window).is_none(), "window {window}");
    }
}
