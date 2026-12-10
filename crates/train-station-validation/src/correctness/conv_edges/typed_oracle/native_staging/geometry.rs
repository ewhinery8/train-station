//! Fixed-rank normalized geometry for the source-bound 1D/2D polynomials.

use crate::correctness::SeedCase;

pub(super) struct Geometry {
    pub input: [usize; 4],
    pub weight: [usize; 4],
    pub output: [usize; 4],
    pub stride: [usize; 2],
    pub pad: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Geometry {
    pub fn new(case: &SeedCase) -> Option<Self> {
        let tensors = case.fixture.tensors();
        let dimensions = if case.family == "conv1d" { 1 } else { 2 };

        let mut input = tensors[0].shape().to_vec();
        if input.len() == dimensions + 1 {
            input.insert(0, 1);
        }

        let mut weight = tensors[1].shape().to_vec();
        let words = crate::contract::ConvWords::decode(&case.attributes).ok()?.0;
        let mut stride = [words[0] as usize, words[1] as usize];
        let mut pad = [words[2] as usize, words[3] as usize];
        let mut dilation = [words[4] as usize, words[5] as usize];

        if dimensions == 1 {
            input.insert(2, 1);
            weight.insert(2, 1);
            stride = [1, stride[0]];
            pad = [0, pad[0]];
            dilation = [1, dilation[0]];
        }

        let input: [usize; 4] = input.try_into().ok()?;
        let weight: [usize; 4] = weight.try_into().ok()?;
        let mut output = [input[0], weight[0], 0, 0];

        for axis in 0..2 {
            if words[7] == 2 {
                pad[axis] = 0;
            }

            if words[7] == 1 {
                pad[axis] = (weight[axis + 2] - 1) * dilation[axis] / 2;
                output[axis + 2] = input[axis + 2];
            } else {
                output[axis + 2] =
                    (input[axis + 2] + 2 * pad[axis] - (weight[axis + 2] - 1) * dilation[axis] - 1)
                        / stride[axis]
                        + 1;
            }
        }

        let groups = words[6] as usize;
        (input[1] == weight[1] * groups && weight[0].is_multiple_of(groups)).then_some(Self {
            input,
            weight,
            output,
            stride,
            pad,
            dilation,
            groups,
        })
    }

    pub fn coordinate(&self, position: [usize; 2], tap: [usize; 2]) -> Option<[usize; 2]> {
        let mut result = [0; 2];

        for axis in 0..2 {
            let index = position[axis] * self.stride[axis] + tap[axis] * self.dilation[axis];
            result[axis] = index.checked_sub(self.pad[axis])?;
            if result[axis] >= self.input[axis + 2] {
                return None;
            }
        }

        Some(result)
    }
}

pub(super) fn index(
    [batch, channel, row, column]: [usize; 4],
    [_, channels, height, width]: [usize; 4],
) -> usize {
    ((batch * channels + channel) * height + row) * width + column
}
