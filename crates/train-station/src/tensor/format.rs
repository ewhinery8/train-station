//! Bounded observation of already-published host values.

use std::fmt;

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::runtime::MemoryDomain;
use crate::tensor::Tensor;

impl fmt::Debug for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Tensor {{ shape: {:?}, dtype: {}, device: {:?}, tracks_grad: {}, is_leaf: {}, values: {:?} }}",
            self.shape(),
            self.dtype().name().escape_debug(),
            self.device().identity(),
            self.tracks_grad(),
            self.is_leaf(),
            Values(self),
        )
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} (shape: {:?}, dtype: {}, device: {:?}, tracks_grad: {}, is_leaf: {})",
            Values(self),
            self.shape(),
            self.dtype().name().escape_debug(),
            self.device().identity(),
            self.tracks_grad(),
            self.is_leaf(),
        )
    }
}

struct Values<'a>(&'a Tensor);

impl fmt::Debug for Values<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tensor = self.0;
        if tensor.device().memory_domain() != MemoryDomain::Host {
            return formatter.write_str("<device values>");
        }
        if !tensor.value().is_ready() {
            return formatter.write_str("pending");
        }

        // Only built-in Element descriptors and formatters are called here.
        // The owner-local value cannot change between the readiness check and
        // native observation, so no realization or provider callback occurs.
        macro_rules! native {
            ($($element:ty => $render:expr),+ $(,)?) => {
                $(if tensor.dtype() == <$element>::descriptor() {
                    return format_native::<$element, _>(tensor, formatter, $render);
                })+
            };
        }
        native!(
            Bool => Bool::to_bool,
            F16 => F16::to_f32,
            Bf16 => Bf16::to_f32,
            f32 => std::convert::identity,
            f64 => std::convert::identity,
            i8 => std::convert::identity,
            i16 => std::convert::identity,
            i32 => std::convert::identity,
            i64 => std::convert::identity,
            i128 => std::convert::identity,
            u8 => std::convert::identity,
            u16 => std::convert::identity,
            u32 => std::convert::identity,
            u64 => std::convert::identity,
            u128 => std::convert::identity,
            C64 => std::convert::identity,
            C128 => std::convert::identity,
        );
        formatter.write_str("<unavailable encoding>")
    }
}

fn format_native<T: Element, R: fmt::Debug>(
    tensor: &Tensor,
    formatter: &mut fmt::Formatter<'_>,
    render: impl Fn(T) -> R,
) -> fmt::Result {
    let Ok(mut elements) = tensor.logical_elements::<T>() else {
        return formatter.write_str("<unavailable encoding>");
    };

    let length = tensor.numel();
    if tensor.rank() == 0
        && let Some(value) = elements.next()
    {
        return write!(formatter, "{:?}", render(value));
    }

    formatter.write_str("[")?;
    let shown = if length > 12 { 6 } else { length };
    let mut next_index = 0;

    for position in 0..shown {
        if position != 0 {
            formatter.write_str(", ")?;
        }

        let index = if length > 12 && position >= 3 {
            if position == 3 {
                formatter.write_str("..., ")?;
            }
            length - 6 + position
        } else {
            position
        };

        if let Some(value) = elements.nth(index - next_index) {
            write!(formatter, "{:?}", render(value))?;
        }
        next_index = index + 1;
    }

    formatter.write_str("]")
}
