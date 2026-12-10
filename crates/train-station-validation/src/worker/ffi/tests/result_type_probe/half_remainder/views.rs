//! Operand views and fixture plumbing of the half `remainder` probe: logical values of a
//! fixture's strided, offset or broadcast operands, and the forward run of recipe 120 on it.

use std::mem::size_of;
use std::ptr;

use super::super::half_div_floor_hypotheses::{FORMATS, Format};
use super::super::half_fmod::export;
use crate::Fixture;
use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;
use crate::worker::ffi::{ABI_VERSION, CaseDescriptor, NativeContext, RunDescriptor};
use crate::worker::native::owned_literal_inputs;

/// One operand as stored: logical shape, element strides, element offset and decoded values.
pub(super) struct View {
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<isize>,
    pub(super) offset: usize,
    pub(super) storage: Vec<f32>,
}

impl View {
    /// A contiguous row-major view of `values`.
    pub(super) fn contiguous(shape: &[usize], values: Vec<f32>) -> Self {
        let mut strides = vec![0isize; shape.len()];
        let mut run = 1isize;
        for axis in (0..shape.len()).rev() {
            strides[axis] = run;
            run *= shape[axis] as isize;
        }

        Self {
            shape: shape.to_vec(),
            strides,
            offset: 0,
            storage: values,
        }
    }

    /// Whether this view is read as one flat run of the result (one element, or the result's own
    /// shape in row-major order).
    pub(super) fn is_flat(&self, result_shape: &[usize]) -> bool {
        if self.shape.iter().product::<usize>() == 1 {
            return true;
        }

        let row_major = Self::contiguous(&self.shape, Vec::new());
        let strides_agree = (0..self.shape.len())
            .all(|axis| self.shape[axis] == 1 || self.strides[axis] == row_major.strides[axis]);

        self.shape == result_shape && strides_agree
    }

    /// The elements of the view broadcast to `result_shape`, in row-major order.
    pub(super) fn broadcast(&self, result_shape: &[usize]) -> Vec<f32> {
        let count: usize = result_shape.iter().product();
        let leading = result_shape.len() - self.shape.len();

        (0..count)
            .map(|flat| {
                let mut remaining = flat;
                let mut position = self.offset as isize;
                for axis in (0..result_shape.len()).rev() {
                    let index = remaining % result_shape[axis];
                    remaining /= result_shape[axis];
                    if axis >= leading && self.shape[axis - leading] != 1 {
                        position += index as isize * self.strides[axis - leading];
                    }
                }

                self.storage[position as usize]
            })
            .collect()
    }
}

/// The broadcast shape of two shapes.
pub(super) fn broadcast_shape(shapes: [&[usize]; 2]) -> Vec<usize> {
    let rank = shapes[0].len().max(shapes[1].len());
    (0..rank)
        .map(|axis| {
            let extent = |shape: &[usize]| {
                (axis + shape.len() >= rank).then(|| shape[axis + shape.len() - rank])
            };
            match (
                extent(shapes[0]).unwrap_or(1),
                extent(shapes[1]).unwrap_or(1),
            ) {
                (1, other) | (other, 1) => other,
                (first, _) => first,
            }
        })
        .collect()
}

/// The native value of one stored element of a fixture base, before conversion to the result half.
fn element_value(dtype: &str, bytes: &[u8]) -> f32 {
    match dtype {
        "f16" => FORMATS[0].widen(u16::from_le_bytes(bytes.try_into().unwrap())),
        "bf16" => FORMATS[1].widen(u16::from_le_bytes(bytes.try_into().unwrap())),
        "f32" => f32::from_le_bytes(bytes.try_into().unwrap()),
        "f64" => f64::from_le_bytes(bytes.try_into().unwrap()) as f32,
        "bool" | "u8" => f32::from(bytes[0]),
        "i8" => f32::from(bytes[0] as i8),
        "i16" => f32::from(i16::from_le_bytes(bytes.try_into().unwrap())),
        "u16" => f32::from(u16::from_le_bytes(bytes.try_into().unwrap())),
        "i32" => i32::from_le_bytes(bytes.try_into().unwrap()) as f32,
        "u32" => u32::from_le_bytes(bytes.try_into().unwrap()) as f32,
        "i64" => i64::from_le_bytes(bytes.try_into().unwrap()) as f32,
        "u64" => u64::from_le_bytes(bytes.try_into().unwrap()) as f32,
        other => unreachable!("{other} is not a probed operand dtype"),
    }
}

/// The two operand views of a fixture, each value converted to `format` as the iterator does.
pub(super) fn fixture_views(fixture: &Fixture, format: Format) -> [View; 2] {
    [0, 1].map(|slot| {
        let tensor = &fixture.tensors()[slot];
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .unwrap();
        let width = FixtureDtype::named(base.dtype()).unwrap().width;
        let storage = base
            .bytes()
            .chunks_exact(width)
            .map(|bytes| format.widen(format.narrow(element_value(base.dtype(), bytes))))
            .collect();

        View {
            shape: tensor.shape().to_vec(),
            strides: tensor
                .byte_strides()
                .iter()
                .map(|&stride| stride / width as isize)
                .collect(),
            offset: tensor.byte_offset() / width,
            storage,
        }
    })
}

/// Runs recipe 120 forward on a fixture's tensors; the result dtype and bytes.
pub(super) fn run_fixture(context: &NativeContext, fixture: &Fixture) -> (&'static str, Vec<u8>) {
    let owned = owned_literal_inputs(fixture, 0).unwrap();
    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::Remainder.as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: ptr::null(),
            attributes_bytes: 0,
        })
        .unwrap();
    let result = case.run(&RunDescriptor::forward()).unwrap();
    let (dtype, tensor) = export(&result, 0).expect("the result is defined");

    (dtype, tensor.bytes().to_vec())
}
