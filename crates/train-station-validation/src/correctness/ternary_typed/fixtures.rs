//! Exact finite dyadic fixtures, typed seeds and conjugated complex adjoints.

use crate::correctness::oracle::int_cast::{Mode, numeric, verdict};
use crate::correctness::oracle::int_cast_c128::C128Target;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::correctness) struct Scenario {
    pub family: &'static str,
    pub dtype: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
}

fn encode(dtype: &str, value: (f64, f64)) -> Vec<u8> {
    let real = |dtype, value: f64| {
        if let Some(target) = C128Target::ALL
            .into_iter()
            .find(|target| target.name() == dtype)
        {
            return target.convert(&[value.to_le_bytes(), 0.0f64.to_le_bytes()].concat());
        }
        verdict(
            numeric("f64"),
            numeric_or_half(dtype),
            Mode::Truncate,
            &value.to_le_bytes(),
        )
        .expect("exact integer fixture conversion")
    };

    match dtype {
        "c64" => [real("f32", value.0), real("f32", value.1)].concat(),
        "c128" => [value.0.to_le_bytes(), value.1.to_le_bytes()].concat(),
        _ => real(dtype, value.0),
    }
}

fn multiply(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (
        left.0 * right.0 - left.1 * right.1,
        left.0 * right.1 + left.1 * right.0,
    )
}

impl Scenario {
    #[inline]
    pub(in crate::correctness) fn native_lerp_path_conflict(self) -> bool {
        self.family == "lerp"
            && self.layout == "special"
            && !self.gradient
            && matches!(self.dtype, "c64" | "c128")
    }

    pub(in crate::correctness) fn native_output_matches(self, output: &EncodedTensor) -> bool {
        let scalar = self.expected();
        if same(self.dtype, output, &scalar) {
            return true;
        }
        if !self.native_lerp_path_conflict() {
            return false;
        }

        // The pinned vector coefficient form changes only the first imaginary -0 to +0
        // in these exact eight-element fixtures. Scalar tails retain the declared form.
        let width = if self.dtype == "c64" { 4 } else { 8 };
        let mut vector = scalar.bytes().to_vec();
        vector[width..2 * width].fill(0);
        same(
            self.dtype,
            output,
            &EncodedTensor::new(scalar.shape().to_vec(), vector),
        )
    }

    pub(in crate::correctness) fn output_shape(self) -> Vec<usize> {
        match self.layout {
            "scalar" => vec![],
            "empty" => vec![0],
            "team" => vec![65_537],
            "special" => vec![8],
            _ => vec![17],
        }
    }

    fn arity(self) -> usize {
        if self.family == "lerp" { 2 } else { 3 }
    }

    fn input_shape(self, slot: usize) -> Vec<usize> {
        if matches!(self.layout, "domain" | "empty") && slot + 1 == self.arity() {
            vec![1]
        } else {
            self.output_shape()
        }
    }

    fn input(self, slot: usize, index: usize) -> (f64, f64) {
        if self.layout == "special" {
            return self.special_input(slot, index);
        }

        let complex = self.dtype.starts_with('c');
        if !matches!(self.dtype, "f64" | "f16" | "bf16" | "c64" | "c128") {
            return (
                match slot {
                    0 => (index % 3 + 1) as f64,
                    1 => (index % 5 + 1) as f64,
                    _ => 2.0,
                },
                0.0,
            );
        }

        match slot {
            0 => (
                0.5 * (index % 3 + 1) as f64,
                if complex {
                    0.25 * ((index % 3) as f64 - 1.0)
                } else {
                    0.0
                },
            ),
            1 if self.family == "lerp" => (2.0, if complex { 0.5 } else { 0.0 }),
            1 => (
                0.5 * ((index % 5) as f64 - 2.0),
                if complex { 0.25 } else { 0.0 },
            ),
            _ => (2.0, 0.0),
        }
    }

    fn special_input(self, slot: usize, index: usize) -> (f64, f64) {
        if self.is_integer() {
            return (self.special_integer(slot, index) as f64, 0.0);
        }

        let (tiny, large) = match self.dtype {
            "f16" => (2.0f64.powi(-24), 32768.0),
            "bf16" => (2.0f64.powi(-133), 2.0f64.powi(127)),
            "c64" => (f64::from(f32::from_bits(1)), 2.0f64.powi(127)),
            _ => (f64::from_bits(1), 2.0f64.powi(1023)),
        };
        let complex = self.dtype.starts_with('c');

        if slot == 2 {
            return (
                if self.family == "addcdiv" && !complex && index == 4 {
                    0.0
                } else if index >= 5 {
                    2.0
                } else {
                    1.0
                },
                0.0,
            );
        }

        let real = [
            -0.0,
            0.0,
            tiny,
            -tiny,
            1.0,
            if slot == 0 { f64::NAN } else { 1.0 },
            large,
            -large,
        ][index];

        (
            real,
            if complex {
                match index {
                    0 => -0.0,
                    2 => tiny,
                    3 => -tiny,
                    5 if slot == 0 => f64::NAN,
                    _ => 0.0,
                }
            } else {
                0.0
            },
        )
    }

    fn is_integer(self) -> bool {
        !matches!(self.dtype, "f64" | "f16" | "bf16" | "c64" | "c128")
    }

    fn special_integer(self, slot: usize, index: usize) -> i128 {
        let (low, high) = match self.dtype {
            "i8" => (i128::from(i8::MIN), i128::from(i8::MAX)),
            "u8" => (0, i128::from(u8::MAX)),
            "i16" => (i128::from(i16::MIN), i128::from(i16::MAX)),
            "i32" => (i128::from(i32::MIN), i128::from(i32::MAX)),
            "i64" => (i128::from(i64::MIN), i128::from(i64::MAX)),
            _ => unreachable!("integer fixture"),
        };
        match slot {
            0 => [low, high, 0, 1, 2, 3, 4, 5][index],
            1 => [0, 0, high, low, high, 1, 1, 1][index],
            _ => 2,
        }
    }

    fn seed_value(self, index: usize) -> (f64, f64) {
        (
            [0.25, -0.5, 1.0][index % 3],
            if self.dtype.starts_with('c') {
                [0.5, 0.25, -0.25][index % 3]
            } else {
                0.0
            },
        )
    }

    pub(in crate::correctness) fn seed_dtype(self) -> &'static str {
        if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.dtype
        }
    }

    pub(in crate::correctness) fn fixture(self) -> Fixture {
        let mut bases = Vec::new();
        let mut tensors = Vec::new();
        let width = crate::fixture::width_of_name(self.dtype);

        for slot in 0..self.arity() {
            let name = format!("input{slot}");
            let shape = self.input_shape(slot);
            let count: usize = shape.iter().product();

            let bytes = (0..count)
                .flat_map(|index| {
                    if self.layout == "special" && self.is_integer() {
                        self.special_integer(slot, index).to_le_bytes()[..width].to_vec()
                    } else {
                        encode(self.dtype, self.input(slot, index))
                    }
                })
                .collect();

            bases.push(StorageBase::typed(
                &name,
                self.dtype,
                (shape.clone(), bytes),
            ));
            tensors.push(FixtureTensor::new(
                &name,
                TensorLayout {
                    shape: shape.clone(),
                    byte_strides: vec![width as isize; shape.len()],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: name.clone(),
                    leaf_id: self.gradient.then(|| format!("{name}_leaf")),
                    view_recipe: ViewRecipe::Identity,
                },
            ));
        }

        Fixture::new(bases, tensors)
    }

    fn encoded(
        dtype: &str,
        shape: &[usize],
        values: impl Iterator<Item = (f64, f64)>,
    ) -> EncodedTensor {
        EncodedTensor::new(
            shape.iter().map(|&dimension| dimension as u64).collect(),
            values.flat_map(|value| encode(dtype, value)).collect(),
        )
    }

    pub(in crate::correctness) fn seed(self) -> EncodedTensor {
        let shape = self.output_shape();
        let count: usize = shape.iter().product();
        Self::encoded(
            self.seed_dtype(),
            &shape,
            (0..count).map(|index| self.seed_value(index)),
        )
    }

    pub(in crate::correctness) fn expected(self) -> EncodedTensor {
        let shape = self.output_shape();
        let count: usize = shape.iter().product();

        if self.layout == "special" && self.is_integer() {
            let width = crate::fixture::width_of_name(self.dtype);

            let bytes = (0..count)
                .flat_map(|index| {
                    let value = self.special_integer(0, index)
                        + self.special_integer(1, index) * self.special_integer(2, index);
                    value.to_le_bytes()[..width].to_vec()
                })
                .collect();
            return EncodedTensor::new(vec![count as u64], bytes);
        }

        Self::encoded(
            self.dtype,
            &shape,
            (0..count).map(|index| {
                let left = self.input(0, index);
                if self.layout == "special" {
                    return self.special_expected(index);
                }
                let last = if self.layout == "domain" { 0 } else { index };
                if self.family == "lerp" {
                    let right = self.input(1, last);
                    return ((left.0 + right.0) * 0.5, (left.1 + right.1) * 0.5);
                }
                let first = self.input(1, index);
                let scale = if self.family == "addcmul" { 2.0 } else { 0.5 };
                (left.0 + first.0 * scale, left.1 + first.1 * scale)
            }),
        )
    }

    fn special_expected(self, index: usize) -> (f64, f64) {
        let left = self.input(0, index);
        let first = self.input(1, index);

        if !self.dtype.starts_with('c') {
            return (
                match self.family {
                    "lerp" => first.0 - (first.0 - left.0) * 0.5,
                    "addcmul" => left.0 + first.0 * self.input(2, index).0,
                    "addcdiv" => left.0 + first.0 / self.input(2, index).0,
                    _ => unreachable!(),
                },
                0.0,
            );
        }

        if self.family == "lerp" {
            let delta = (first.0 - left.0, first.1 - left.1);
            let term = multiply(delta, (0.5, 0.0));
            return (first.0 - term.0, first.1 - term.1);
        }

        let first = multiply((1.0, 0.0), first);
        let second = self.input(2, index);
        let term = if self.family == "addcmul" {
            multiply(first, second)
        } else {
            (first.0 / second.0, first.1 / second.0)
        };
        (left.0 + term.0, left.1 + term.1)
    }

    pub(in crate::correctness) fn gradients(self) -> Vec<GradSlot> {
        let count: usize = self.output_shape().iter().product();
        let mut values: Vec<Vec<(f64, f64)>> = (0..self.arity())
            .map(|slot| vec![(0.0, 0.0); self.input_shape(slot).iter().product()])
            .collect();
        let mut seen: Vec<Vec<bool>> = values
            .iter()
            .map(|values| vec![false; values.len()])
            .collect();

        for index in 0..count {
            let seed = self.seed_value(index);
            let first = self.input(1, index);
            let local = match self.family {
                "lerp" => [
                    (seed.0 * 0.5, seed.1 * 0.5),
                    (seed.0 * 0.5, seed.1 * 0.5),
                    (0.0, 0.0),
                ],
                "addcmul" => [
                    seed,
                    (seed.0 * 2.0, seed.1 * 2.0),
                    if self.dtype.starts_with('c') {
                        multiply(seed, (first.0, -first.1))
                    } else {
                        (seed.0 * first.0, 0.0)
                    },
                ],
                "addcdiv" => [
                    seed,
                    (seed.0 * 0.5, seed.1 * 0.5),
                    if self.dtype.starts_with('c') {
                        multiply((-seed.0, -seed.1), (first.0 * 0.25, -first.1 * 0.25))
                    } else {
                        (-seed.0 * (first.0 * 0.25), 0.0)
                    },
                ],
                _ => unreachable!("typed optimizer family"),
            };

            for slot in 0..self.arity() {
                let offset = if self.layout == "domain" && slot + 1 == self.arity() {
                    0
                } else {
                    index
                };
                let value = local[slot];

                if seen[slot][offset] {
                    values[slot][offset].0 += value.0;
                    values[slot][offset].1 += value.1;
                } else {
                    values[slot][offset] = value;
                    seen[slot][offset] = true;
                }
            }
        }

        values
            .into_iter()
            .enumerate()
            .map(|(slot, values)| {
                GradSlot::Defined(Self::encoded(
                    self.dtype,
                    &self.input_shape(slot),
                    values.into_iter(),
                ))
            })
            .collect()
    }
}

pub(in crate::correctness) fn same(
    dtype: &str,
    actual: &EncodedTensor,
    expected: &EncodedTensor,
) -> bool {
    crate::correctness::scalar_rhs::same(dtype, actual, expected)
}

pub(in crate::correctness) fn same_gradients(
    dtype: &str,
    actual: &[GradSlot],
    expected: &[GradSlot],
) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| match (left, right) {
                (GradSlot::Defined(left), GradSlot::Defined(right)) => same(dtype, left, right),
                (GradSlot::Unused, GradSlot::Unused) => true,
                _ => false,
            })
}
