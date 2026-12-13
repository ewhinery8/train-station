//! Checked convolution geometry; dimensions are normalized to NCHW internally.

use super::{ConvOptions, ConvPadding};
use crate::TensorError;
use crate::tensor::Layout;

pub(super) const INVALID_GEOMETRY: &str =
    "invalid convolution channels, kernel, stride, padding or shape";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Geometry {
    pub input: [usize; 4],
    pub weight: [usize; 4],
    pub output: [usize; 4],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 2],
    pub groups: usize,
    pub rank: usize,
}

impl Geometry {
    pub fn new<const D: usize>(
        input: &[usize],
        weight: &[usize],
        options: ConvOptions<D>,
    ) -> Result<Self, TensorError> {
        if !matches!(D, 1 | 2)
            || ![D + 1, D + 2].contains(&input.len())
            || weight.len() != D + 2
            || options.groups == 0
            || options.stride.contains(&0)
            || options.dilation.contains(&0)
        {
            return Err(TensorError::shape(INVALID_GEOMETRY));
        }

        let batched = input.len() == D + 2;
        let mut result = Self {
            input: [
                if batched { input[0] } else { 1 },
                input[usize::from(batched)],
                1,
                1,
            ],
            weight: [weight[0], weight[1], 1, 1],
            output: [if batched { input[0] } else { 1 }, weight[0], 1, 1],
            stride: [1; 2],
            dilation: [1; 2],
            padding: [0; 2],
            groups: options.groups,
            rank: input.len(),
        };

        if weight[0] == 0
            || !weight[0].is_multiple_of(options.groups)
            || weight[1].checked_mul(options.groups) != Some(result.input[1])
        {
            return Err(TensorError::shape(INVALID_GEOMETRY));
        }

        for axis in 0..D {
            let index = axis + 2 + (2 - D);
            let size = input[input.len() - D + axis];
            let kernel = weight[axis + 2];
            if (size == 0 && result.input[0] != 0 && result.input[1] != 0) || kernel == 0 {
                return Err(TensorError::shape(INVALID_GEOMETRY));
            }
            let effective = (kernel - 1)
                .checked_mul(options.dilation[axis])
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| TensorError::shape(INVALID_GEOMETRY))?;

            let (left, right) = match options.padding {
                ConvPadding::Zeros(pad) => (pad[axis], pad[axis]),
                ConvPadding::Valid => (0, 0),
                ConvPadding::Same => {
                    if options.stride[axis] != 1 {
                        return Err(TensorError::shape(INVALID_GEOMETRY));
                    }
                    ((effective - 1) / 2, effective / 2)
                }
            };

            let padded = size
                .checked_add(left)
                .and_then(|value| value.checked_add(right))
                .ok_or_else(|| TensorError::shape(INVALID_GEOMETRY))?;
            if padded < effective {
                return Err(TensorError::shape(INVALID_GEOMETRY));
            }

            result.input[index] = size;
            result.weight[index] = kernel;
            result.output[index] = (padded - effective) / options.stride[axis] + 1;
            result.stride[index - 2] = options.stride[axis];
            result.dilation[index - 2] = options.dilation[axis];
            result.padding[index - 2] = left;
        }

        if result.input[1] == 0 {
            result.output[1] = 0;
        }

        // Prove every normalized product and coordinate used by the packers fits.
        for shape in [result.input, result.weight, result.output] {
            Layout::from_shape(&shape, 4)?;
        }

        Ok(result)
    }

    #[inline]
    pub fn logical<const D: usize>(&self, which: usize) -> ([usize; 4], usize) {
        let source = match which {
            0 => self.output,
            1 => self.input,
            _ => self.weight,
        };
        let rank = if which == 2 { D + 2 } else { self.rank };
        let mut shape = [0; 4];
        let leading = rank - D;

        if leading == 2 {
            shape[0] = source[0];
        }
        shape[leading - 1] = source[1];
        shape[leading..rank].copy_from_slice(&source[4 - D..]);
        (shape, rank)
    }

    pub fn layout<const D: usize>(
        &self,
        which: usize,
        bytes: usize,
    ) -> Result<Layout, TensorError> {
        let (shape, rank) = self.logical::<D>(which);
        Layout::from_shape(&shape[..rank], bytes)
    }
}
