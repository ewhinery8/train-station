//! Plan-lifetime signed/broadcast traversal facts.
use crate::operation::TensorSpec;
use crate::tensor::Layout;
/// Coalesced logical iteration. Strides are bytes, with broadcasts already mapped.
#[derive(Clone, Debug)]
pub(crate) struct Walk {
    pub(crate) shape: Box<[usize]>,
    pub(crate) strides: Box<[Box<[isize]>]>,
    pub(crate) offsets: Box<[usize]>,
    pub(crate) numel: usize,
}

impl Walk {
    pub(crate) fn new(inputs: &[TensorSpec], output: &TensorSpec) -> Self {
        let layouts: Vec<_> = inputs.iter().map(|input| &input.layout).collect();
        Self::from_layouts(&layouts, &output.layout)
    }

    pub(crate) fn from_layouts(inputs: &[&Layout], output: &Layout) -> Self {
        let mut shape = output.shape().to_vec();
        let mut strides: Vec<Vec<isize>> = inputs
            .iter()
            .map(|input| {
                let mut mapped = vec![0; shape.len()];
                crate::ops::shared::cpu::fill_input_strides(input, &shape, &mut mapped);
                mapped
            })
            .collect();

        strides.push(output.byte_strides().to_vec());

        let mut axis = shape.len();
        while axis > 1 {
            axis -= 1;
            let inner = shape[axis];
            let outer = shape[axis - 1];

            if outer == 1
                || (inner == 1 && strides.last().expect("output map")[axis - 1] == 4)
                || strides
                    .iter()
                    .all(|map| map[axis - 1] == map[axis].wrapping_mul(inner as isize))
            {
                shape[axis - 1] *= inner;
                shape.remove(axis);

                for map in &mut strides {
                    if inner != 1 {
                        map[axis - 1] = map[axis];
                    }
                    map.remove(axis);
                }
            }
        }

        Self {
            shape: shape.into_boxed_slice(),
            strides: strides.into_iter().map(Vec::into_boxed_slice).collect(),
            offsets: inputs
                .iter()
                .map(|input| input.byte_offset())
                .chain([output.byte_offset()])
                .collect(),
            numel: output.numel(),
        }
    }
}
