//! Integer elementwise engine: element and body traits and the loop nest that walks one
//! broadcasting binary call over any layout.
//!
//! A body is written once over the element type. [`super::dispatch`] instantiates it per
//! element width and per lane; nothing here names an instruction set. The walk collapses the
//! call's axes, then runs each row by the steps of its three operands: both inputs packed, one
//! input repeated, or a strided gather. A unary body reads its one input through both
//! operand channels. A body that can reject a pair (a zero divisor, `MIN / -1`)
//! runs its rows in chunks through [`super::checked`], which records the lowest failing
//! position. Only true division and float-promoting unary bodies convert integer operands through
//! F32, as their contracts require.

use super::checked::checked_row;
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, FirstFailure, Segments};
use crate::ops::shared::small::Small;
use crate::ops::shared::span::{Dim, collapse, drop_singular};

mod element;

pub(crate) use element::IntElement;

/// The operation a body implements, for the per-width lane table.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum IntOp {
    Add,
    Sub,
    Mul,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Div,
    Promote,
    DivTrunc,
    DivFloor,
    Rem,
    FloorRem,
    ShiftLeft,
    ShiftRight,
    And,
    Or,
    Xor,
    Not,
    Abs,
    Relu,
    Neg,
    Sign,
    Square,
    Clamp,
    Maximum,
    Minimum,
    Pow,
}

/// The dtype a body writes, given its input lane.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum OutputKind {
    /// The input dtype exactly: a Bool stays a Bool.
    Input,
    /// A Bool byte (a comparison).
    Bool,
    /// An `f32` (true division, or a floating-point unary function of an integer).
    F32,
}

/// Per-call integer arguments for a body that carries them (`clamp`'s bounds), exact in 128 bits
/// so every integer width of the engine holds them without a float round trip.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct IntArgs {
    pub low: i128,
    pub high: i128,
}

impl IntArgs {
    /// No arguments: the full range, which no body reads.
    pub(crate) const NONE: Self = Self {
        low: i128::MIN,
        high: i128::MAX,
    };
}

/// A binary body over integer elements; a unary body ignores its second operand.
pub(crate) trait IntBody: Copy + Default + Send + Sync + 'static {
    const OP: IntOp;
    /// The dtype the body writes.
    const OUTPUT: OutputKind;
    /// The output element for operands of type `T`.
    type Output<T: IntElement>: Copy;
    /// Whether the body reads one input (through both operand channels).
    const UNARY: bool = false;
    /// Whether the body can reject a pair, and then runs through [`checked_row`].
    const FALLIBLE: bool = false;
    /// The error text of a rejected pair; the index follows.
    const REJECTION: &'static str = "";
    /// The body for an input that is a Bool (its byte is 0 or 1) or not.
    #[inline(always)]
    fn for_input(_bool_input: bool) -> Self {
        Self::default()
    }

    /// The body for one call: its input kind and the per-call arguments. Most bodies take none.
    #[inline(always)]
    fn for_call(bool_input: bool, _args: IntArgs) -> Self {
        Self::for_input(bool_input)
    }

    fn apply<T: IntElement>(self, left: T, right: T) -> Self::Output<T>;

    /// Runs a packed unary prefix; the ordinary body handles the unprocessed suffix.
    ///
    /// # Safety
    /// `input` covers `length` initialized elements and `output` that many exclusive,
    /// nonoverlapping output slots. Implementations initialize every returned prefix slot
    /// and return a count no greater than `length`; the default consumes nothing.
    #[inline(always)]
    unsafe fn packed_prefix<T: IntElement>(
        self,
        _pointers: (*const T, *mut Self::Output<T>),
        _length: usize,
    ) -> usize {
        0
    }

    /// The output for a pair and whether the pair is rejected. A rejected pair's output is
    /// unspecified but computing it neither traps nor panics. A total body rejects nothing.
    #[inline(always)]
    fn apply_checked<T: IntElement>(self, left: T, right: T) -> (Self::Output<T>, bool) {
        (self.apply(left, right), false)
    }
}

/// The collapsed geometry of one call: the axes of the broadcast shape after dropping unit
/// axes and merging the ones all three operands step through together.
pub(crate) struct Plan {
    shape: Small<usize, INLINE_RANK>,
    strides: [Small<isize, INLINE_RANK>; 3],
    bases: [isize; 3],
}

impl Plan {
    /// The geometry of `left op right -> out`, `out` the packed broadcast shape.
    pub(crate) fn new(left: &Layout, right: &Layout, out: &Layout) -> Self {
        let rank = out.rank();
        let mut left_strides = Small::<isize, INLINE_RANK>::filled(rank, 0);
        let mut right_strides = Small::<isize, INLINE_RANK>::filled(rank, 0);

        fill_input_strides(left, out.shape(), left_strides.as_mut_slice());
        fill_input_strides(right, out.shape(), right_strides.as_mut_slice());
        let mut dims = Small::<Dim, INLINE_RANK>::filled(rank, Dim::EMPTY);
        for (axis, dim) in dims.as_mut_slice().iter_mut().enumerate() {
            dim.size = out.shape()[axis];
            dim.stride = [
                left_strides.as_slice()[axis],
                right_strides.as_slice()[axis],
                out.byte_strides()[axis],
            ];
        }

        let kept = drop_singular(dims.as_mut_slice(), rank);
        let kept = collapse(dims.as_mut_slice(), kept, 3);

        let mut plan = Self {
            shape: Small::filled(kept, 0),
            strides: [
                Small::filled(kept, 0),
                Small::filled(kept, 0),
                Small::filled(kept, 0),
            ],
            bases: [
                left.byte_offset() as isize,
                right.byte_offset() as isize,
                out.byte_offset() as isize,
            ],
        };

        for (axis, dim) in dims.as_slice()[..kept].iter().enumerate() {
            plan.shape.as_mut_slice()[axis] = dim.size;
            for operand in 0..3 {
                plan.strides[operand].as_mut_slice()[axis] = dim.stride[operand];
            }
        }

        plan
    }

    /// Whether every row steps its output by `output_width` bytes and each input by
    /// `width` bytes or not at all: the shapes the vector lane serves.
    pub(crate) fn vector_rows(&self, width: isize, output_width: isize) -> bool {
        let Some(&output) = self.strides[2].as_slice().last() else {
            return true;
        };
        output == output_width
            && [0, 1].iter().all(|&operand| {
                let step = self.strides[operand].as_slice()[self.rows() - 1];
                step == 0 || step == width
            })
    }

    #[inline(always)]
    fn rows(&self) -> usize {
        self.shape.as_slice().len()
    }
}

/// Base pointers of one call. Workers join before the leases drop and write disjoint output
/// ranges.
#[derive(Clone, Copy)]
pub(crate) struct Pointers {
    pub inputs: [*const u8; 2],
    pub output: *mut u8,
}

// SAFETY: the owner joins every worker before the leases drop; ranks write disjoint ranges.
unsafe impl Send for Pointers {}
// SAFETY: workers only read the inputs and write disjoint output ranges.
unsafe impl Sync for Pointers {}

/// One call as the workers see it.
#[derive(Clone, Copy)]
pub(crate) struct Job<'a> {
    pub plan: &'a Plan,
    pub pointers: Pointers,
    /// The lowest rejected position any rank found; a total body never writes it.
    pub failure: &'a FirstFailure,
}

/// One row: `len` elements from the three base addresses, stepping `steps` bytes per element.
#[derive(Clone, Copy)]
pub(in crate::ops::shared) struct Row {
    pub(in crate::ops::shared) left: *const u8,
    pub(in crate::ops::shared) right: *const u8,
    pub(in crate::ops::shared) output: *mut u8,
    pub(in crate::ops::shared) steps: [isize; 3],
    pub(in crate::ops::shared) len: usize,
}

impl Row {
    #[inline(always)]
    fn at(pointers: Pointers, placement: ([isize; 3], [isize; 3]), len: usize) -> Self {
        let (offsets, steps) = placement;
        Self {
            left: pointers.inputs[0].wrapping_offset(offsets[0]),
            right: pointers.inputs[1].wrapping_offset(offsets[1]),
            output: pointers.output.wrapping_offset(offsets[2]),
            steps,
            len,
        }
    }
}

/// Runs elements `start..end` (flat positions of the broadcast shape) of `job`.
///
/// A body that rejects a pair stops at the first rejected position of this range, or earlier
/// when another rank already recorded a lower one, and records it in `job.failure`.
///
/// # Safety
/// `job` addresses initialized inputs of `T` as its plan strides them and an exclusive packed
/// output of `B::Output<T>`, and `end` is at most the call's element count. Callers that
/// enable a target feature inline this body into a function that carries it.
#[inline(always)]
pub(crate) unsafe fn run_range<T: IntElement, B: IntBody>(
    body: B,
    job: &Job<'_>,
    range: (usize, usize),
) {
    let (start, end) = range;
    let plan = job.plan;

    if plan.rows() <= 1 {
        // One row (or one element): no unravel, the start is a plain multiple of the step.
        let step = |operand: usize| {
            plan.strides[operand]
                .as_slice()
                .first()
                .copied()
                .unwrap_or(0)
        };

        let steps = [step(0), step(1), step(2)];
        let offsets = [0, 1, 2].map(|operand| {
            plan.bases[operand].wrapping_add((start as isize).wrapping_mul(steps[operand]))
        });

        // SAFETY: forwarded from the caller; the single row spans `start..end`.
        unsafe {
            run_row::<T, B>(
                body,
                Row::at(job.pointers, (offsets, steps), end - start),
                (start, job.failure),
            )
        };
        return;
    }

    let mut walk = Segments::at(
        Channels {
            shape: plan.shape.as_slice(),
            strides: [
                plan.strides[0].as_slice(),
                plan.strides[1].as_slice(),
                plan.strides[2].as_slice(),
            ],
            bases: plan.bases,
        },
        start,
    );

    let steps = walk.steps();
    let mut at = start;
    while at < end {
        let segment = walk.next(end - at);
        let row = Row::at(job.pointers, (segment.offsets, steps), segment.len);

        // SAFETY: forwarded from the caller; a segment lies inside one row of the shape.
        unsafe { run_row::<T, B>(body, row, (at, job.failure)) };
        at += segment.len;

        if B::FALLIBLE && job.failure.stops(at - 1) {
            return;
        }
    }
}

/// # Safety
/// As [`run_range`] for the row, which starts at flat position `place.0`.
#[inline(always)]
unsafe fn run_row<T: IntElement, B: IntBody>(body: B, row: Row, place: (usize, &FirstFailure)) {
    let width = size_of::<T>() as isize;
    let output_width = size_of::<B::Output<T>>() as isize;

    if B::FALLIBLE {
        // SAFETY: forwarded from the caller.
        unsafe { checked_row::<T, B>(body, row, place) };
        return;
    }

    // SAFETY: each case reads and writes only the elements the steps address.
    unsafe {
        if row.steps[2] == output_width {
            match (row.steps[0], row.steps[1]) {
                (left_step, right_step) if left_step == width && right_step == width => {
                    packed::<T, B>(body, row);
                    return;
                }
                (0, right_step) if right_step == width => {
                    repeat_left::<T, B>(body, row);
                    return;
                }
                (left_step, 0) if left_step == width => {
                    repeat_right::<T, B>(body, row);
                    return;
                }
                _ => {}
            }
        }
        strided::<T, B>(body, row);
    }
}

/// # Safety
/// Both inputs hold `len` elements and the output `len` slots, not overlapping the output.
#[inline(always)]
unsafe fn packed<T: IntElement, B: IntBody>(body: B, row: Row) {
    let (left, right) = (row.left.cast::<T>(), row.right.cast::<T>());
    let output = row.output.cast::<B::Output<T>>();

    // SAFETY: this packed row covers every input element and exclusive output slot.
    let prefix = unsafe { body.packed_prefix::<T>((left, output), row.len) };
    for index in prefix..row.len {
        // SAFETY: `index < len` inside the three spans.
        unsafe {
            output.add(index).write_unaligned(body.apply(
                left.add(index).read_unaligned(),
                right.add(index).read_unaligned(),
            ));
        }
    }
}

/// # Safety
/// The right input holds `len` elements and the output `len` slots, not overlapping.
#[inline(always)]
unsafe fn repeat_left<T: IntElement, B: IntBody>(body: B, row: Row) {
    // SAFETY: the left input holds at least one element.
    let held = unsafe { row.left.cast::<T>().read_unaligned() };
    let right = row.right.cast::<T>();
    let output = row.output.cast::<B::Output<T>>();
    for index in 0..row.len {
        // SAFETY: `index < len` inside both spans.
        unsafe {
            output
                .add(index)
                .write_unaligned(body.apply(held, right.add(index).read_unaligned()));
        }
    }
}

/// # Safety
/// The left input holds `len` elements and the output `len` slots, not overlapping.
#[inline(always)]
unsafe fn repeat_right<T: IntElement, B: IntBody>(body: B, row: Row) {
    // SAFETY: the right input holds at least one element.
    let held = unsafe { row.right.cast::<T>().read_unaligned() };
    let left = row.left.cast::<T>();
    let output = row.output.cast::<B::Output<T>>();
    for index in 0..row.len {
        // SAFETY: `index < len` inside both spans.
        unsafe {
            output
                .add(index)
                .write_unaligned(body.apply(left.add(index).read_unaligned(), held));
        }
    }
}

/// # Safety
/// Each step addresses initialized input elements and exclusive output slots for `len`
/// elements.
#[inline(always)]
unsafe fn strided<T: IntElement, B: IntBody>(body: B, row: Row) {
    let Row {
        mut left,
        mut right,
        mut output,
        steps,
        len,
    } = row;

    for _ in 0..len {
        // SAFETY: this element's three addresses lie inside the call's spans.
        unsafe {
            output.cast::<B::Output<T>>().write_unaligned(body.apply(
                left.cast::<T>().read_unaligned(),
                right.cast::<T>().read_unaligned(),
            ));
        }

        left = left.wrapping_offset(steps[0]);
        right = right.wrapping_offset(steps[1]);
        output = output.wrapping_offset(steps[2]);
    }
}
