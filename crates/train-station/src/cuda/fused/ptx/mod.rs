//! Pure-Rust PTX text for fused F32 Add/Mul chains. Emitting needs no CUDA driver or toolkit,
//! so a build script can call [`emit`] (with the `cuda` feature enabled).
//!
//! Describe a chain with [`FusedNode`]s, validate it and its launch geometry with
//! [`FusedSpec::try_new`], then call [`emit`].
//!
//! A module holds one entry per requested vector width (1, 2, 4 or 8). A thread handles that
//! many consecutive elements: it loads each operand once, runs the whole chain in registers and
//! stores once. Every node is one rounded `add.rn.f32` or `mul.rn.f32`, with no fused
//! multiply-add, flush-to-zero or approximate arithmetic, so results are bit-identical to the
//! ordinary F32 Add and Mul. After each node a NaN result follows the same rule as the CPU
//! operations: the first NaN operand wins with its quiet bit set, and a NaN produced from
//! non-NaN operands is `0xffc00000`.
//!
//! The element count is a launch argument ([`Count::Runtime`]) or an immediate
//! ([`Count::Exact`]). Indexing is 64-bit and no element past the count is read or written. A
//! width-2 entry needs 8-byte aligned operands and widths 4 and 8 need 16-byte alignment, with
//! at least `width` elements; otherwise the caller must launch the scalar entry.
use crate::{ErrorKind, TensorError};

mod emission;

/// Most chained nodes one kernel runs.
pub const MAX_NODES: usize = 8;
/// Most distinct external operands one kernel reads.
pub const MAX_INPUTS: usize = 4;
/// Vector widths an entry may be emitted for, in slot order.
pub const WIDTHS: [u32; 4] = [1, 2, 4, 8];
/// Largest block size a module may be emitted for (the hardware limit).
pub const MAX_BLOCK: u32 = 1024;
/// PTX ISA version `(major, minor)` the emitted text declares.
pub const PTX_ISA: (u32, u32) = (8, 0);
/// The target architecture every emitted module declares. The driver JIT-compiles the PTX
/// forward to the installed device.
pub const PTX_TARGET: &str = "sm_75";

/// The operations a fused chain can contain. Each matches the CPU operation bit for bit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FusedOp {
    /// Strict rounded F32 addition.
    Add,
    /// Strict rounded F32 multiplication.
    Mul,
}

/// Where a node reads one of its operands.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Operand {
    /// External operand number `n`.
    Input(u8),
    /// The result of the previous node.
    Previous,
}

/// One chained operation; operand order is the logical (left, right) order, which decides
/// which NaN operand wins.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FusedNode {
    /// Operation applied to the two operands.
    pub op: FusedOp,
    /// Left operand; its NaN takes precedence over a right-operand NaN.
    pub left: Operand,
    /// Right operand.
    pub right: Operand,
}

/// How the element count reaches the kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Count {
    /// A launch argument; one module serves every size.
    Runtime,
    /// An immediate of at least one element.
    Exact(u64),
}

/// A validated kernel family: the chain, block size, vector widths and count mode that
/// [`emit`] turns into a PTX module.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct FusedSpec {
    nodes: Box<[FusedNode]>,
    inputs: u8,
    block: u32,
    widths: u8,
    count: Count,
}

fn invalid(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Catalog, message)
}

/// Index of `width` in [`WIDTHS`], or `None` if it is not one of them.
#[inline]
pub const fn width_slot(width: u32) -> Option<usize> {
    match width {
        1 => Some(0),
        2 => Some(1),
        4 => Some(2),
        8 => Some(3),
        _ => None,
    }
}

/// Name of the kernel entry for the width in slot `slot` of [`WIDTHS`].
///
/// # Panics
/// Panics if `slot` is 4 or more.
#[inline]
pub const fn entry_name(slot: usize) -> &'static str {
    ["fused_v1", "fused_v2", "fused_v4", "fused_v8"][slot]
}

/// Selects the configured entry only when a full thread and every stream's accesses fit.
#[cfg(any(
    all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ),
    test
))]
#[inline]
pub(crate) fn binding_width(width: u32, elements: u64, pointers: &[u64]) -> u32 {
    let alignment = (emission::access_lanes(width) * size_of::<f32>()) as u64;

    if width > 1
        && elements >= u64::from(width)
        && pointers
            .iter()
            .all(|pointer| pointer.is_multiple_of(alignment))
    {
        width
    } else {
        1
    }
}

impl FusedSpec {
    /// Validates a chain and its launch geometry `(block, widths)`.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`] unless the chain is a linear run of one to [`MAX_NODES`] nodes
    /// (node 0 reads two externals, every later node the previous result and one external),
    /// reads at most [`MAX_INPUTS`] contiguously numbered externals that are all used, the
    /// block is a multiple of 32 up to [`MAX_BLOCK`], widths are distinct members of
    /// [`WIDTHS`] including the scalar width 1, and an exact count is nonzero.
    pub fn try_new(
        nodes: &[FusedNode],
        (block, widths): (u32, &[u32]),
        count: Count,
    ) -> Result<Self, TensorError> {
        if nodes.is_empty() || nodes.len() > MAX_NODES {
            return Err(invalid("a fused chain has one to eight nodes"));
        }

        let mut used = [false; MAX_INPUTS];
        for (index, node) in nodes.iter().enumerate() {
            let operands = [node.left, node.right];
            let previous = operands
                .iter()
                .filter(|operand| **operand == Operand::Previous)
                .count();

            if previous != usize::from(index != 0) {
                return Err(invalid("a fused chain is linear"));
            }

            for operand in operands {
                if let Operand::Input(input) = operand {
                    *used
                        .get_mut(usize::from(input))
                        .ok_or_else(|| invalid("a fused chain reads at most four operands"))? =
                        true;
                }
            }
        }

        let inputs = used.iter().filter(|used| **used).count();
        if used[..inputs].iter().any(|used| !used) {
            return Err(invalid("fused operands are numbered contiguously and used"));
        }

        if block == 0 || !block.is_multiple_of(32) || block > MAX_BLOCK {
            return Err(invalid("a fused block is a multiple of 32 up to 1024"));
        }

        let mut mask = 0u8;
        for &width in widths {
            let slot = width_slot(width).ok_or_else(|| invalid("unsupported fused width"))?;
            if mask & (1 << slot) != 0 {
                return Err(invalid("duplicate fused width"));
            }
            mask |= 1 << slot;
        }

        if mask & 1 == 0 {
            return Err(invalid("a fused module always carries the scalar entry"));
        }
        if count == Count::Exact(0) {
            return Err(invalid("an exact fused count is nonzero"));
        }

        Ok(Self {
            nodes: nodes.into(),
            inputs: inputs as u8,
            block,
            widths: mask,
            count,
        })
    }

    /// The chain of operations the family computes, in execution order.
    #[inline]
    pub fn nodes(&self) -> &[FusedNode] {
        &self.nodes
    }

    /// Distinct external operands, the leading launch arguments.
    #[inline]
    pub const fn inputs(&self) -> usize {
        self.inputs as usize
    }

    /// Threads per block the family is emitted for.
    #[inline]
    pub const fn block(&self) -> u32 {
        self.block
    }

    /// How the element count reaches the kernel.
    #[inline]
    pub const fn count(&self) -> Count {
        self.count
    }

    /// Whether the module carries the entry for `width`.
    #[inline]
    pub const fn has_width(&self, width: u32) -> bool {
        match width_slot(width) {
            Some(slot) => self.widths & (1 << slot) != 0,
            None => false,
        }
    }
}

/// The PTX module text for `spec`: a header and one entry per requested width.
///
/// # Examples
///
/// ```
/// use train_station::cuda::fused_ptx::{Count, FusedNode, FusedOp, FusedSpec, Operand, emit};
///
/// // (input0 + input1) * input2
/// let chain = [
///     FusedNode { op: FusedOp::Add, left: Operand::Input(0), right: Operand::Input(1) },
///     FusedNode { op: FusedOp::Mul, left: Operand::Previous, right: Operand::Input(2) },
/// ];
/// let spec = FusedSpec::try_new(&chain, (256, &[1, 4]), Count::Runtime)?;
/// let ptx = emit(&spec);
/// assert!(ptx.contains("fused_v4"));
/// # Ok::<(), train_station::TensorError>(())
/// ```
pub fn emit(spec: &FusedSpec) -> String {
    let mut text = format!(
        ".version {}.{}\n.target {PTX_TARGET}\n.address_size 64\n\n",
        PTX_ISA.0, PTX_ISA.1
    );

    for width in WIDTHS {
        if spec.has_width(width) {
            text.push_str(&emission::entry(spec, width));
            text.push('\n');
        }
    }

    text
}

#[cfg(test)]
mod tests;
