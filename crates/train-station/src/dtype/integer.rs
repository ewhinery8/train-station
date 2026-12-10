//! Built-in fixed-width integer dtypes.

use std::mem::size_of;

use crate::dtype::{Dtype, DtypeCaps, Element, builtin_dtype};

macro_rules! integer_dtype {
    ($static_name:ident, $native:ty, $name:literal, $doc:literal) => {
        #[doc = $doc]
        pub static $static_name: Dtype = {
            const ZERO: [u8; size_of::<$native>()] = (0 as $native).to_ne_bytes();
            // SAFETY: the name literal is nonempty and the zero encoding is exactly the
            // primitive's width.
            unsafe { builtin_dtype::<$native>($name, DtypeCaps::INTEGER, &ZERO) }
        };

        // SAFETY: the primitive matches its descriptor's width, alignment,
        // packed stride and typed zero; every bit pattern is a valid value.
        unsafe impl Element for $native {
            #[inline]
            fn descriptor() -> &'static Dtype {
                &$static_name
            }
        }
    };
}

integer_dtype!(
    I8_DTYPE,
    i8,
    "i8",
    "Built-in 8-bit two's-complement dtype. Native host element is [`i8`]."
);
integer_dtype!(
    U8_DTYPE,
    u8,
    "u8",
    "Built-in 8-bit unsigned dtype. Native host element is [`u8`]."
);
integer_dtype!(
    I16_DTYPE,
    i16,
    "i16",
    "Built-in 16-bit two's-complement dtype. Native host element is [`i16`]."
);
integer_dtype!(
    U16_DTYPE,
    u16,
    "u16",
    "Built-in 16-bit unsigned dtype. Native host element is [`u16`]."
);
integer_dtype!(
    I32_DTYPE,
    i32,
    "i32",
    "Built-in 32-bit two's-complement dtype. Native host element is [`i32`]."
);
integer_dtype!(
    U32_DTYPE,
    u32,
    "u32",
    "Built-in 32-bit unsigned dtype. Native host element is [`u32`]."
);
integer_dtype!(
    I64_DTYPE,
    i64,
    "i64",
    "Built-in 64-bit two's-complement dtype. Native host element is [`i64`].\n\nIndex storage for arg reductions and the element of integer tensors."
);
integer_dtype!(
    U64_DTYPE,
    u64,
    "u64",
    "Built-in 64-bit unsigned dtype. Native host element is [`u64`]."
);
integer_dtype!(
    I128_DTYPE,
    i128,
    "i128",
    "Built-in 128-bit two's-complement dtype, 16-byte aligned. Native host element is [`i128`]."
);
integer_dtype!(
    U128_DTYPE,
    u128,
    "u128",
    "Built-in 128-bit unsigned dtype, 16-byte aligned. Native host element is [`u128`]."
);
