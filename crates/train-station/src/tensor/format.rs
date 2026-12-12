//! `Display` and `Debug` for tensors: values nested by shape, then compact metadata.

use std::fmt;

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::runtime::{CPU_DEVICE, DeviceLabel, MemoryDomain};
use crate::tensor::Tensor;

/// Tensors with more elements than this are summarized (PyTorch's print threshold).
const SUMMARY_THRESHOLD: usize = 1000;

/// Leading and trailing entries shown per axis in a summarized tensor.
const EDGE_ITEMS: usize = 3;

/// Prints `tensor(<values>, dtype=<dtype>)` on one line, like PyTorch's `repr`.
///
/// - Values are nested by shape: `[[1.0, 2.0], [3.0, 4.0]]`; a rank-0 tensor prints its
///   value alone. Floats use Rust's shortest round-trip form (`0.1`, `1.0`, `1e-8`), with
///   F16 and BF16 rounded at their own precision. A precision such as `{:.3}` fixes the float
///   digits instead. Complex values print as `1.0-2.0j`.
/// - A tensor with more than 1000 elements shows the first and last three entries of each
///   longer axis around `...`.
/// - `shape=` follows when the values do not show the shape (an empty tensor of rank two or
///   more), `device=` when the device is not the built-in CPU, and `requires_grad=true` when
///   the tensor [tracks gradients](Self::tracks_grad).
///
/// A deferred host result is realized first, as observing it with [`Self::to_vec`] would be:
/// the deferral contract computes a result no later than its first observation, and printing
/// observes it. A realization failure prints `<error: kind>` and stays recorded, so the next
/// observation returns it. Printing never copies device data (`<device values: copy to the
/// CPU to print>`) and never reenters a realization in progress (`<not evaluated: call
/// eval()>`).
///
/// ```
/// # use train_station::{Tensor, TensorError};
/// let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])?.reshape(&[2, 2])?;
/// assert_eq!(a.to_string(), "tensor([[1.0, 2.0], [3.0, 4.0]], dtype=f32)");
/// assert_eq!(a.add(&a)?.to_string(), "tensor([[2.0, 4.0], [6.0, 8.0]], dtype=f32)");
/// # Ok::<(), TensorError>(())
/// ```
impl fmt::Display for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("tensor(")?;
        write_values(self, formatter)?;

        if self.numel() == 0 && self.rank() > 1 {
            write!(formatter, ", shape={:?}", self.shape())?;
        }
        write!(formatter, ", dtype={}", self.dtype().name())?;

        let device = self.device().identity();
        if device != CPU_DEVICE {
            write!(
                formatter,
                ", device={}",
                DeviceLabel::new(device, &[CPU_DEVICE])
            )?;
        }
        if self.tracks_grad() {
            formatter.write_str(", requires_grad=true")?;
        }

        formatter.write_str(")")
    }
}

/// Prints the [`Display`](fmt::Display) values followed by every metadata field:
/// `tensor([1.0, 2.0], shape=[2], dtype=f32, device=cpu, requires_grad=false, is_leaf=true)`.
impl fmt::Debug for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("tensor(")?;
        write_values(self, formatter)?;

        let device = self.device().identity();
        write!(
            formatter,
            ", shape={:?}, dtype={}, device={}, requires_grad={}, is_leaf={})",
            self.shape(),
            self.dtype().name(),
            DeviceLabel::new(device, &[CPU_DEVICE]),
            self.tracks_grad(),
            self.is_leaf(),
        )
    }
}

fn write_values(tensor: &Tensor, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    if tensor.device().memory_domain() != MemoryDomain::Host {
        return formatter.write_str("<device values: copy to the CPU to print>");
    }
    if tensor.value().is_realizing() {
        return formatter.write_str("<not evaluated: call eval()>");
    }

    macro_rules! native {
        ($($element:ty),+ $(,)?) => {
            $(if tensor.dtype() == <$element>::descriptor() {
                return write_native::<$element>(tensor, formatter);
            })+
        };
    }
    native!(
        Bool, F16, Bf16, f32, f64, i8, i16, i32, i64, i128, u8, u16, u32, u64, u128, C64, C128,
    );

    formatter.write_str("<unavailable encoding>")
}

fn write_native<T: PrintElement>(
    tensor: &Tensor,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let elements = match tensor.logical_elements::<T>() {
        Ok(elements) => elements,
        Err(error) => return write!(formatter, "<error: {}>", error.kind()),
    };

    let mut printer = Printer {
        formatter,
        elements,
        next_index: 0,
        shape: tensor.shape(),
        is_summarized: tensor.numel() > SUMMARY_THRESHOLD,
    };
    printer.write_axis(0, 0)
}

/// Writes values in row-major order, reading only the elements it shows.
struct Printer<'a, 'f, I> {
    formatter: &'a mut fmt::Formatter<'f>,
    elements: I,
    next_index: usize,
    shape: &'a [usize],
    is_summarized: bool,
}

impl<T: PrintElement, I: Iterator<Item = T>> Printer<'_, '_, I> {
    /// Writes the sub-tensor at `axis` whose first element has row-major index `first`.
    fn write_axis(&mut self, axis: usize, first: usize) -> fmt::Result {
        if axis == self.shape.len() {
            // Indices only increase, so each read skips forward from the previous one.
            let Some(value) = self.elements.nth(first - self.next_index) else {
                return self.formatter.write_str("?");
            };
            self.next_index = first + 1;
            return value.print(self.formatter);
        }

        let extent = self.shape[axis];
        let stride: usize = self.shape[axis + 1..].iter().product();
        let is_elided = self.is_summarized && extent > 2 * EDGE_ITEMS;
        // Entries `head..tail` are elided; without elision both bounds are the extent.
        let (head, tail) = if is_elided {
            (EDGE_ITEMS, extent - EDGE_ITEMS)
        } else {
            (extent, extent)
        };

        self.formatter.write_str("[")?;
        for position in (0..head).chain(tail..extent) {
            if position != 0 {
                self.formatter.write_str(", ")?;
            }
            if is_elided && position == tail {
                self.formatter.write_str("..., ")?;
            }
            self.write_axis(axis + 1, first + position * stride)?;
        }
        self.formatter.write_str("]")
    }
}

/// A built-in element type with a printed form.
trait PrintElement: Element {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result;
}

macro_rules! print_integer {
    ($($element:ty),+ $(,)?) => {
        $(impl PrintElement for $element {
            fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{self}")
            }
        })+
    };
}
print_integer!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);

impl PrintElement for Bool {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.to_bool())
    }
}

impl PrintElement for f32 {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_float(self, formatter)
    }
}

impl PrintElement for f64 {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_float(self, formatter)
    }
}

impl PrintElement for F16 {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_half(
            self.to_f32(),
            |candidate| F16::from_f32(candidate).to_bits() == self.to_bits(),
            formatter,
        )
    }
}

impl PrintElement for Bf16 {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_half(
            self.to_f32(),
            |candidate| Bf16::from_f32(candidate).to_bits() == self.to_bits(),
            formatter,
        )
    }
}

impl PrintElement for C64 {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_complex(self.re, self.im, formatter)
    }
}

impl PrintElement for C128 {
    fn print(self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_complex(self.re, self.im, formatter)
    }
}

/// Shortest round-trip form (`{:?}`), or fixed digits when the formatter has a precision.
fn print_float<F: fmt::Debug + fmt::Display>(
    value: F,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match formatter.precision() {
        Some(precision) => write!(formatter, "{value:.precision$}"),
        None => write!(formatter, "{value:?}"),
    }
}

/// Prints a 16-bit float with the fewest significant digits that convert back to the same
/// bits; its F32 widening would print digits the format cannot hold (F16 `0.1` widens to
/// `0.099975586`).
fn print_half(
    widened: f32,
    round_trips: impl Fn(f32) -> bool,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    if formatter.precision().is_some() || !widened.is_finite() {
        return print_float(widened, formatter);
    }

    // Nine significant digits identify any F32, so the search ends by then.
    for digits in 0..9 {
        let text = format!("{widened:.digits$e}");
        if let Ok(shortest) = text.parse::<f32>()
            && round_trips(shortest)
        {
            return write!(formatter, "{shortest:?}");
        }
    }

    write!(formatter, "{widened:?}")
}

/// Prints `re+imj` (`re-imj` for a negative imaginary part).
fn print_complex<F: fmt::Debug + fmt::Display + Copy + Into<f64>>(
    real: F,
    imaginary: F,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    print_float(real, formatter)?;
    if !imaginary.into().is_sign_negative() {
        formatter.write_str("+")?;
    }
    print_float(imaginary, formatter)?;
    formatter.write_str("j")
}
