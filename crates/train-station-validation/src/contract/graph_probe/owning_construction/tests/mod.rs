use train_station::Tensor;

use super::{OPCODE, apply};
use crate::contract::GraphWords;

fn words(mode: u32, count: u32) -> GraphWords {
    GraphWords::decode(
        &[OPCODE, 1, mode, count]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

#[test]
fn owning_import_preserves_bits_and_survives_source_mutation_and_drop() {
    for count in [0, 1, 16, 8192] {
        for mode in [0, 4] {
            let bits: Vec<_> = (0..count)
                .map(|index| match index % 4 {
                    0 => 0x8000_0000,
                    1 => 0x7fc0_1234,
                    2 => 1,
                    _ => 0x3f80_0000,
                })
                .collect();
            let mut input =
                Tensor::from_iter(bits.iter().copied().map(f32::from_bits), &[count]).unwrap();
            let copy = apply(std::slice::from_ref(&input), &words(mode, count as u32)).unwrap();

            if count != 0 {
                let source = input.host_read::<f32>().unwrap();
                let target = copy.host_read::<f32>().unwrap();
                assert_ne!(source.as_ref().as_ptr(), target.as_ref().as_ptr());
            }

            input.fill_(2.0).unwrap();
            drop(input);

            assert_eq!(
                copy.to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                bits
            );
        }
    }
}

#[test]
fn constructor_fill_completes_empty_singleton_and_tail_controls() {
    for count in [0, 1, 16, 8192] {
        for (mode, expected) in [(1, 0.0), (2, 1.0), (3, 0.25)] {
            let output = apply(&[], &words(mode, count)).unwrap();
            assert_eq!(output.shape(), [count as usize]);
            assert_eq!(
                output.to_vec::<f32>().unwrap(),
                vec![expected; count as usize]
            );
        }
    }

    assert!(apply(&[], &words(5, 16)).is_err());
    assert!(apply(&[], &words(0, 16)).is_err());
    assert!(apply(&[], &words(1, 17)).is_err());
    assert!(apply(&[Tensor::from_slice(&[1.0f64; 16]).unwrap()], &words(0, 16)).is_err());
}
