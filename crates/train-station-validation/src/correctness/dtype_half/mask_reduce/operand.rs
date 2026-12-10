//! Exact stored values paired with independent truth flags; no promotion or library conversion.

use crate::correctness::operand_view::Read;
use crate::{FixtureTensor, StorageBase};

#[derive(Clone, Debug)]
pub(super) struct Operand {
    pub(super) dtype: &'static str,
    pub(super) shape: Vec<usize>,
    values: Vec<(Vec<u8>, bool)>,
    pub(super) read: Read,
}

impl Operand {
    pub(super) fn new(dtype: &'static str, shape: &[usize], rotation: usize) -> Self {
        let pool = pool(dtype);
        let values = (0..shape.iter().product::<usize>())
            .map(|index| pool[(index + rotation) % pool.len()].clone())
            .collect();

        Self {
            dtype,
            shape: shape.to_vec(),
            values,
            read: Read::Identity,
        }
    }

    pub(super) fn shape(&self) -> Vec<usize> {
        self.read.view_shape(&self.shape)
    }

    pub(super) fn decisive(dtype: &'static str, all: bool, position: Option<usize>) -> Self {
        let pool = pool(dtype);
        let identity = pool.iter().find(|value| value.1 == all).unwrap().clone();
        let decisive = pool.iter().find(|value| value.1 != all).unwrap().clone();
        let mut operand = Self {
            dtype,
            shape: vec![33],
            values: vec![identity; 33],
            read: Read::Identity,
        };

        if let Some(position) = position {
            operand.values[position] = decisive;
        }

        operand
    }

    pub(super) fn truth(&self) -> Vec<bool> {
        let flags: Vec<bool> = self.values.iter().map(|value| value.1).collect();
        self.read.logical(&self.shape, &flags)
    }

    pub(super) fn tensors(&self, name: &str) -> (StorageBase, FixtureTensor) {
        let width = pool(self.dtype)[0].0.len();
        let values: Vec<&[u8]> = self.values.iter().map(|value| value.0.as_slice()).collect();
        let filler = vec![0; width];
        let bytes = self
            .read
            .arranged((&self.shape, &values), filler.as_slice())
            .concat();

        (
            StorageBase::typed(name, self.dtype, (self.read.base_shape(&self.shape), bytes)),
            self.read.tensor((&self.shape, width), (name, name, None)),
        )
    }
}

/// Flags are specified with the fixtures, independently of the kernel's integer sign masks.
pub(super) fn pool(dtype: &str) -> Vec<(Vec<u8>, bool)> {
    match dtype {
        "f16" | "bf16" => {
            let infinity = if dtype == "f16" { 0x7c00 } else { 0x7f80 };
            [0u16, 0x8000, 1, 0x8001, infinity, infinity | 1, 0xffff]
                .into_iter()
                .zip([false, false, true, true, true, true, true])
                .map(|(bits, flag)| (bits.to_le_bytes().to_vec(), flag))
                .collect()
        }
        "f32" | "c64" => {
            let parts: Vec<_> = [
                0.0f32,
                -0.0,
                f32::from_bits(1),
                -1.0,
                f32::INFINITY,
                f32::NAN,
            ]
            .into_iter()
            .zip([false, false, true, true, true, true])
            .map(|(value, flag)| (value.to_le_bytes().to_vec(), flag))
            .collect();

            if dtype == "c64" {
                complex(parts)
            } else {
                parts
            }
        }
        "f64" | "c128" => {
            let parts: Vec<_> = [
                0.0f64,
                -0.0,
                f64::from_bits(1),
                -1.0,
                f64::INFINITY,
                f64::NAN,
            ]
            .into_iter()
            .zip([false, false, true, true, true, true])
            .map(|(value, flag)| (value.to_le_bytes().to_vec(), flag))
            .collect();

            if dtype == "c128" {
                complex(parts)
            } else {
                parts
            }
        }
        "bool" => vec![(vec![0], false), (vec![1], true)],
        _ => {
            let width = match dtype {
                "i8" | "u8" => 1,
                "i16" | "u16" => 2,
                "i32" | "u32" => 4,
                "i64" | "u64" => 8,
                "i128" | "u128" => 16,
                _ => unreachable!("registered truth-reduction dtype"),
            };
            let mut high = vec![0; width];
            high[width - 1] = 0x80;
            let mut one = vec![0; width];
            one[0] = 1;

            vec![
                (vec![0; width], false),
                (one, true),
                (high, true),
                (vec![0xff; width], true),
            ]
        }
    }
}

fn complex(parts: Vec<(Vec<u8>, bool)>) -> Vec<(Vec<u8>, bool)> {
    parts
        .iter()
        .flat_map(|(real, real_truth)| {
            parts.iter().map(move |(imaginary, imaginary_truth)| {
                (
                    [real.as_slice(), imaginary.as_slice()].concat(),
                    *real_truth || *imaginary_truth,
                )
            })
        })
        .collect()
}
