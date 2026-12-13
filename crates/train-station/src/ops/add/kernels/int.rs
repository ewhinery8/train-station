//! Integer `add`: modular at the result width, identical in debug and release. Two Bool
//! operands give Bool: the logical or, so `true + true` is `true`.

use crate::ops::add::ADD;
use crate::ops::shared::int::engine::{IntBody, IntElement, IntOp, OutputKind};
use crate::ops::shared::int::ops::integer_kernels;

/// `left add right` modulo 2^bits, never through a float.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::add) struct AddIntBody {
    bool_input: bool,
}

impl IntBody for AddIntBody {
    const OP: IntOp = IntOp::Add;
    const OUTPUT: OutputKind = OutputKind::Input;
    type Output<T: IntElement> = T;

    #[inline(always)]
    fn for_input(bool_input: bool) -> Self {
        Self { bool_input }
    }

    #[inline(always)]
    fn apply<T: IntElement>(self, left: T, right: T) -> T {
        // A Bool byte is 0 or 1 and its sum saturates at 1: the logical or. The flag is the
        // same for every element of a call, and only the `u8` instantiation (the Bool lane) can
        // carry it, so every other width compiles to the plain wrapping add.
        if size_of::<T>() == 1 && !T::SIGNED && self.bool_input {
            left | right
        } else {
            left.wrapping_add(right)
        }
    }
}

integer_kernels!(
    AddIntBody,
    ADD,
    "add",
    AddIntCpuPortableKernel,
    AddIntCpuAvx2Kernel
);
