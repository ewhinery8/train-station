//! The sample archive shared by the selection, fault, limit and file tests.
use train_station::Tensor;
use train_station::io::{ArchiveOptions, write_archive};

use super::{borrowed, from_wire, hex};

/// Four f32 entries of distinct sizes plus a wide entry.
pub fn sample(digests: bool) -> Vec<u8> {
    let tensors = sample_tensors();
    let options = ArchiveOptions::default().with_digests(digests);
    let mut out = Vec::new();
    write_archive(&mut out, &borrowed(&tensors), &options).unwrap();
    out
}

pub fn sample_tensors() -> Vec<(&'static str, Tensor)> {
    let fill = |count: usize, seed: u32| {
        Tensor::from_iter(
            (0..count).map(|index| f32::from_bits(0x3f000000 + seed + index as u32)),
            &[count],
        )
        .unwrap()
    };

    vec![
        ("w1", fill(5000, 10)),
        ("w2", fill(300, 20)),
        ("w3", fill(70_000, 30)),
        ("w4", fill(2, 40)),
        (
            "wide",
            from_wire(
                "i128",
                &[3],
                &hex(&"0102030405060708090a0b0c0d0e0f10 ".repeat(3)),
            ),
        ),
    ]
}
