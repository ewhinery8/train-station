//! Optional typed block execution registered with a native kernel.
use std::{fmt, mem::MaybeUninit};

use crate::kernel::{KernelConfiguration, KernelSignature};

/// First failing logical element within a block, with the ordinary operation's text.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TileFailure {
    /// Lowest failing logical index within this block.
    pub index: usize,
    /// Ordinary operation's failure label, before the index suffix.
    pub label: &'static str,
}

impl fmt::Display for TileFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at index {}", self.label, self.index)
    }
}

impl std::error::Error for TileFailure {}

/// Borrowed initialized F32 input blocks and an exclusive, disjoint output block.
#[derive(Debug)]
pub struct TileCall<'a> {
    pub(crate) inputs: &'a [&'a [f32]],
    pub(crate) output: &'a mut [MaybeUninit<f32>],
    pub(crate) configuration: KernelConfiguration,
}

impl<'a> TileCall<'a> {
    /// Initialized input blocks, each with the output block's length.
    #[inline]
    pub const fn inputs(&self) -> &[&[f32]] {
        self.inputs
    }

    /// Exclusive output block whose elements the implementation must initialize.
    #[inline]
    pub const fn output(&mut self) -> &mut [MaybeUninit<f32>] {
        self.output
    }

    /// Complete schedule bound for this block execution.
    #[inline]
    pub const fn configuration(&self) -> KernelConfiguration {
        self.configuration
    }

    /// Consumes the call into its borrowed blocks and bound schedule.
    #[inline]
    pub const fn into_parts(
        self,
    ) -> (
        &'a [&'a [f32]],
        &'a mut [MaybeUninit<f32>],
        KernelConfiguration,
    ) {
        (self.inputs, self.output, self.configuration)
    }
}

/// Optional block implementation of the complete registered operation.
///
/// Supplying this through unsafe [`Kernel`](crate::kernel::Kernel) registration promises:
///
/// - Elements are pure and independent, with the same IEEE roundings as the ordinary
///   operation.
/// - A failing block reports the lowest failing index. Representable content errors
///   have kind [`ErrorKind::Execution`](crate::ErrorKind::Execution) and text
///   `label at index N`; other error policies must decline.
/// - A successful call initializes the entire output through its `MaybeUninit` slice.
/// - The body never inspects global shapes, effects, uninitialized bytes or other
///   blocks. All inputs have the output's length.
///
/// `supports` must admit only host-native packed F32 with aligned offsets and equal
/// shapes, and decline other storage domains, callbacks and effects. F32 is the only
/// dtype with block execution; other dtypes use the ordinary kernel body.
pub struct TileImplementation<A> {
    /// Admits only metadata signatures implementing this block body's full semantics.
    pub supports: fn(&A, KernelSignature<'_>) -> bool,
    /// Initializes the output block or reports its first content failure.
    pub run: fn(&A, TileCall<'_>) -> Result<(), TileFailure>,
    /// Optional exact pair of this same typed kernel; checked once at planning.
    pub pair: Option<TilePairImplementation<A>>,
}

/// Exact composition of the same kernel applied twice, with two independent attribute
/// snapshots. `supports` admits only content-total pairs; `run` initializes the whole
/// output.
pub struct TilePairImplementation<A> {
    /// Admits attribute pairs for which both operations are content-total.
    pub supports: fn(&A, &A) -> bool,
    /// Applies both snapshots in order and initializes the entire output block.
    pub run: fn(&A, &A, TileCall<'_>),
}

impl<A> Copy for TilePairImplementation<A> {}
impl<A> Clone for TilePairImplementation<A> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> fmt::Debug for TilePairImplementation<A> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TilePairImplementation")
            .finish_non_exhaustive()
    }
}

impl<A> Copy for TileImplementation<A> {}
impl<A> Clone for TileImplementation<A> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> fmt::Debug for TileImplementation<A> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TileImplementation")
            .finish_non_exhaustive()
    }
}
