//! Checked broadcast geometry and live matrix coordinates.

use super::masks::MaskRows;
use super::{Attention, MaskKind};
use crate::operation::{InferredOutputs, TensorSpec, shape::attention_shape_buffer};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BOOL_DTYPE, ErrorKind, F32_DTYPE, TensorError};

pub(super) fn header(
    attributes: Attention,
    inputs: &[TensorSpec<&Layout>],
) -> Result<(), TensorError> {
    if inputs.len() != 3 + usize::from(attributes.mask != MaskKind::None) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "attention operand arity does not match its mask",
        ));
    }

    if inputs[..3]
        .iter()
        .any(|input| input.dtype != F32_DTYPE.identity())
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "attention requires F32 query, key and value",
        ));
    }

    if inputs.iter().any(|input| input.device != CPU_DEVICE) {
        return Err(TensorError::new(
            ErrorKind::Device,
            "attention requires CPU operands",
        ));
    }

    if inputs[..3].iter().any(|input| input.rank() < 2) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "attention query, key and value require rank at least two",
        ));
    }

    if let Some(mask) = inputs.get(3)
        && mask.dtype != F32_DTYPE.identity()
        && mask.dtype != BOOL_DTYPE.identity()
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "attention mask must be Boolean or F32",
        ));
    }

    Ok(())
}

pub(super) fn infer(
    attributes: Attention,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    header(attributes, inputs)?;
    let (query, key, value) = (inputs[0].shape(), inputs[1].shape(), inputs[2].shape());

    if inputs[2].layout.numel() == 0 || query[query.len() - 2] == 0 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "captured attention nonempty branch requires retracing through the public method at an empty boundary",
        ));
    }

    let output = attention_shape_buffer(
        (query, key, value),
        inputs.get(3).map(TensorSpec::shape),
        attributes.options.grouped(),
    )?;

    let mut statistics = output.clone();
    *statistics
        .as_mut_slice()
        .last_mut()
        .expect("attention output has matrix axes") = 2;

    Ok(InferredOutputs::two(
        TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(output.as_slice(), 4)?,
            CPU_DEVICE,
        ),
        TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(statistics.as_slice(), 4)?,
            CPU_DEVICE,
        ),
    ))
}

#[derive(Clone, Copy)]
pub(super) struct Geometry<'a> {
    pub prefix: &'a [usize],
    pub batches: usize,
    pub queries: usize,
    pub keys: usize,
    pub depth: usize,
    pub values: usize,
}

impl<'a> Geometry<'a> {
    pub(super) fn bound(output: &'a Layout, key: &Layout, query: &Layout) -> Self {
        let shape = output.shape();
        let prefix = &shape[..shape.len() - 2];
        Self {
            prefix,
            batches: if prefix.contains(&0) {
                0
            } else {
                prefix.iter().product()
            },
            queries: shape[shape.len() - 2],
            keys: key.shape()[key.rank() - 2],
            depth: query.shape()[query.rank() - 1],
            values: shape[shape.len() - 1],
        }
    }
}

/// Immutable live matrix, including offset and signed/repeated strides.
#[derive(Clone, Copy)]
pub(super) struct Matrix {
    pub pointer: *const u8,
    pub base: usize,
    pub row: isize,
    pub column: isize,
}
// SAFETY: immutable initialized input storage outlives the joined numeric call.
unsafe impl Send for Matrix {}
// SAFETY: every matrix access is a read of a validated logical element.
unsafe impl Sync for Matrix {}

impl Matrix {
    #[inline]
    pub(super) fn get(self, row: usize, column: usize) -> f32 {
        let offset = self
            .base
            .wrapping_add_signed(self.row.wrapping_mul(row as isize))
            .wrapping_add_signed(self.column.wrapping_mul(column as isize));
        // SAFETY: callers use logical coordinates in this realized F32 matrix.
        unsafe { self.pointer.add(offset).cast::<f32>().read_unaligned() }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Source<'a> {
    pub pointer: *const u8,
    pub layout: &'a Layout,
}
// SAFETY: the source's retained immutable lease survives every joined reader.
unsafe impl Send for Source<'_> {}
// SAFETY: the layout and initialized source values are immutable during the call.
unsafe impl Sync for Source<'_> {}

impl Source<'_> {
    pub(super) fn matrix(self, prefix: &[usize], batch: usize) -> Matrix {
        let rank = self.layout.rank();
        Matrix {
            pointer: self.pointer,
            base: prefix_offset(self.layout, prefix, batch),
            row: self.layout.byte_strides()[rank - 2],
            column: self.layout.byte_strides()[rank - 1],
        }
    }
}

/// The byte offset of the matrix that batch matrix `batch` of the output reads. On each
/// axis the operand has the output's extent, one matrix for all of it, or (the heads of
/// grouped-query attention) fewer matrices that each serve a run of consecutive output
/// coordinates.
pub(super) fn prefix_offset(layout: &Layout, output_prefix: &[usize], mut batch: usize) -> usize {
    let source_rank = layout.rank().saturating_sub(2);
    let leading = output_prefix.len() - source_rank;
    let mut offset = layout.byte_offset();

    for axis in (0..output_prefix.len()).rev() {
        let coordinate = batch % output_prefix[axis];
        batch /= output_prefix[axis];
        if axis >= leading && layout.shape()[axis - leading] != 1 {
            let held = coordinate * layout.shape()[axis - leading] / output_prefix[axis];
            offset = offset.wrapping_add_signed(
                layout.byte_strides()[axis - leading].wrapping_mul(held as isize),
            );
        }
    }

    offset
}

#[derive(Clone, Copy)]
pub(super) struct Mask<'a> {
    pub source: Source<'a>,
    pub kind: MaskKind,
}

impl Mask<'_> {
    /// One batch matrix of the mask: rows by query and elements by key, with a zero stride
    /// along an axis the mask broadcasts.
    pub(super) fn rows(self, prefix: &[usize], batch: usize) -> MaskRows {
        let layout = self.source.layout;
        let rank = layout.rank();
        let stride = |axis: usize| {
            if rank >= axis && layout.shape()[rank - axis] != 1 {
                layout.byte_strides()[rank - axis]
            } else {
                0
            }
        };

        MaskRows {
            matrix: Matrix {
                pointer: self.source.pointer,
                base: prefix_offset(layout, prefix, batch),
                row: stride(2),
                column: stride(1),
            },
            kind: self.kind,
        }
    }

    pub(super) fn row(self, prefix: &[usize], (batch, query): (usize, usize)) -> (usize, isize) {
        let layout = self.source.layout;
        let rank = layout.rank();
        let mut base = prefix_offset(layout, prefix, batch);

        if rank >= 2 && layout.shape()[rank - 2] != 1 {
            base = base
                .wrapping_add_signed(layout.byte_strides()[rank - 2].wrapping_mul(query as isize));
        }

        (
            base,
            if rank > 0 && layout.shape()[rank - 1] != 1 {
                layout.byte_strides()[rank - 1]
            } else {
                0
            },
        )
    }

    #[inline]
    pub(super) fn additive(self, (base, stride): (usize, isize), key: usize) -> f32 {
        let offset = base.wrapping_add_signed(stride.wrapping_mul(key as isize));

        // SAFETY: mask broadcasting was checked and these are logical mask coordinates.
        unsafe {
            match self.kind {
                MaskKind::Bool => {
                    if self.source.pointer.add(offset).read() != 0 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                }
                MaskKind::Float => self
                    .source
                    .pointer
                    .add(offset)
                    .cast::<f32>()
                    .read_unaligned(),
                MaskKind::None => unreachable!(),
            }
        }
    }
}

/// Kernel selection keeps shape metadata inline at ordinary ranks.
pub(super) fn matches(
    attributes: Attention,
    signature: crate::kernel::KernelSignature<'_>,
) -> bool {
    let inputs = signature.inputs;
    let outputs = signature.outputs;

    if header(attributes, inputs).is_err() || outputs.len() != 2 {
        return false;
    }

    let (query, key, value) = (inputs[0].shape(), inputs[1].shape(), inputs[2].shape());
    if inputs[2].layout.numel() == 0 || query[query.len() - 2] == 0 {
        return false;
    }

    let Ok(output_shape) = attention_shape_buffer(
        (query, key, value),
        inputs.get(3).map(TensorSpec::shape),
        attributes.options.grouped(),
    ) else {
        return false;
    };

    let rank = output_shape.as_slice().len();
    if outputs.iter().any(|output| {
        output.rank() != rank
            || output.dtype != F32_DTYPE.identity()
            || output.device != CPU_DEVICE
            || !output.layout.is_contiguous()
            || output.layout.byte_offset() != 0
            || output.layout.element_stride() != 4
    }) {
        return false;
    }

    outputs[0].shape() == output_shape.as_slice()
        && outputs[1].shape()[..rank - 1] == output_shape.as_slice()[..rank - 1]
        && outputs[1].shape()[rank - 1] == 2
}
