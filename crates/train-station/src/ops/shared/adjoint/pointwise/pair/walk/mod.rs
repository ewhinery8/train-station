//! Packed and strided walks for a fused pair. The vector loop stays inside the
//! `target_feature` function so the partials inline there.

#![allow(clippy::too_many_arguments)]

use std::marker::PhantomData;

use crate::dtype::{Element, Half};
use crate::error::TensorError;
use crate::kernel::{KernelConfiguration, partition_contiguous};
use crate::layout::Layout;
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{F32x1, F64x1, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, F64x2, F64x4, F64x8};
use crate::ops::shared::simd::Isa;
use crate::runtime::TeamGrant;

use super::FusedPair;

mod stride;

pub(super) struct Ports<'a> {
    pub seed: *const u8,
    pub left: *const u8,
    pub right: *const u8,
    pub out_left: *mut u8,
    pub out_right: *mut u8,
    pub seed_layout: &'a Layout,
    pub left_layout: &'a Layout,
    pub right_layout: &'a Layout,
    pub out_layout: &'a Layout,
    pub isa: Option<Isa>,
    pub packed: bool,
    pub panic_after_admit: bool,
}

// SAFETY: inputs are immutable until the join. Packed ranks write disjoint output
// ranges. The strided walk runs on rank 0 only.
unsafe impl Send for Ports<'_> {}
// SAFETY: same sharing rules as `Send`.
unsafe impl Sync for Ports<'_> {}

pub(super) trait Engine {
    type Elem: Element;

    fn run<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
        body: B,
        grant: &TeamGrant<'_>,
        configuration: KernelConfiguration,
        ports: &Ports<'_>,
    ) -> Result<(), TensorError>;
}

pub(super) enum F32Engine {}

impl Engine for F32Engine {
    type Elem = f32;

    fn run<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
        body: B,
        grant: &TeamGrant<'_>,
        configuration: KernelConfiguration,
        ports: &Ports<'_>,
    ) -> Result<(), TensorError> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        return run_engine::<B, F32x1, F32x4, F32x8, F32x16, LEFT, RIGHT>(
            body,
            grant,
            configuration,
            ports,
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        run_engine::<B, F32x1, F32x1, F32x1, F32x1, LEFT, RIGHT>(body, grant, configuration, ports)
    }
}

pub(super) enum F64Engine {}

impl Engine for F64Engine {
    type Elem = f64;

    fn run<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
        body: B,
        grant: &TeamGrant<'_>,
        configuration: KernelConfiguration,
        ports: &Ports<'_>,
    ) -> Result<(), TensorError> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        return run_engine::<B, F64x1, F64x2, F64x4, F64x8, LEFT, RIGHT>(
            body,
            grant,
            configuration,
            ports,
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        run_engine::<B, F64x1, F64x1, F64x1, F64x1, LEFT, RIGHT>(body, grant, configuration, ports)
    }
}

#[allow(dead_code)]
pub(super) struct HalfEngine<H> {
    _dtype: PhantomData<H>,
}

impl<H: Half + Element> Engine for HalfEngine<H> {
    type Elem = H;

    fn run<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
        body: B,
        grant: &TeamGrant<'_>,
        configuration: KernelConfiguration,
        ports: &Ports<'_>,
    ) -> Result<(), TensorError> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        return run_engine::<
            B,
            HalfReg<H, F32x1>,
            HalfReg<H, F32x4>,
            HalfReg<H, F32x8>,
            HalfReg<H, F32x16>,
            LEFT,
            RIGHT,
        >(body, grant, configuration, ports);
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        run_engine::<
            B,
            HalfReg<H, F32x1>,
            HalfReg<H, F32x1>,
            HalfReg<H, F32x1>,
            HalfReg<H, F32x1>,
            LEFT,
            RIGHT,
        >(body, grant, configuration, ports)
    }
}

fn run_engine<B, S, E4, E8, E16, const LEFT: bool, const RIGHT: bool>(
    body: B,
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    ports: &Ports<'_>,
) -> Result<(), TensorError>
where
    B: FusedPair,
    S: SlotReg,
    E4: SlotReg<Elem = S::Elem>,
    E8: SlotReg<Elem = S::Elem>,
    E16: SlotReg<Elem = S::Elem>,
{
    let workers = configuration.workers().max(1) as usize;

    if !ports.packed {
        return grant.run(move |rank| {
            note(ports, rank);
            if rank == 0 {
                stride::write_strided::<B, S, LEFT, RIGHT>(body, ports);
            }
        });
    }

    let numel = ports.out_layout.numel();
    grant.run(move |rank| {
        note(ports, rank);
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(numel, rank, workers);

        if start >= end {
            return;
        }

        let seed = element_ptr::<S::Elem>(ports.seed, ports.seed_layout);
        let left = element_ptr::<S::Elem>(ports.left, ports.left_layout);
        let right = element_ptr::<S::Elem>(ports.right, ports.right_layout);
        let out_left = element_ptr::<S::Elem>(ports.out_left, ports.out_layout).cast_mut();
        let out_right = element_ptr::<S::Elem>(ports.out_right, ports.out_layout).cast_mut();

        // SAFETY: launch_engine retains realized inputs and fresh outputs through the join.
        // Packed partitions are disjoint; preferred_isa admits the host ISA, including FMA.
        unsafe {
            choose::<B, S, E4, E8, E16, LEFT, RIGHT>(
                body, ports.isa, seed, left, right, out_left, out_right, start, end,
            );
        }
    })
}

fn note(ports: &Ports<'_>, rank: usize) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    if ports.panic_after_admit && rank == 0 {
        panic!("adjoint worker");
    }
}

#[inline]
fn element_ptr<T>(base: *const u8, layout: &Layout) -> *const T {
    base.wrapping_add(layout.byte_offset()).cast()
}

/// # Safety
/// Inputs cover initialized elements in start..end; requested outputs exclusively cover that
/// range and do not alias inputs or each other. Leases outlive the call; isa is host-supported.
/// S is scalar; E4/E8/E16 require only SSE2/AVX2+FMA/AVX-512F respectively; start <= end.
unsafe fn choose<B, S, E4, E8, E16, const LEFT: bool, const RIGHT: bool>(
    body: B,
    isa: Option<Isa>,
    seed: *const S::Elem,
    left: *const S::Elem,
    right: *const S::Elem,
    out_left: *mut S::Elem,
    out_right: *mut S::Elem,
    start: usize,
    end: usize,
) where
    B: FusedPair,
    S: SlotReg,
    E4: SlotReg<Elem = S::Elem>,
    E8: SlotReg<Elem = S::Elem>,
    E16: SlotReg<Elem = S::Elem>,
{
    let _registers = (PhantomData::<E4>, PhantomData::<E8>, PhantomData::<E16>);

    match isa {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the caller proved SSE2 support and the packed range contract.
        Some(Isa::Sse) => unsafe {
            featured_sse::<B, E4, LEFT, RIGHT>(
                body, seed, left, right, out_left, out_right, start, end,
            );
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the caller proved AVX2 plus FMA support and the packed range contract.
        Some(Isa::Avx2) => unsafe {
            featured_avx2::<B, E8, LEFT, RIGHT>(
                body, seed, left, right, out_left, out_right, start, end,
            );
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the caller proved AVX-512F support and the packed range contract.
        Some(Isa::Avx512) => unsafe {
            featured_avx512::<B, E16, LEFT, RIGHT>(
                body, seed, left, right, out_left, out_right, start, end,
            );
        },
        // SAFETY: S is the engine's scalar register; the caller proved the packed range.
        _ => unsafe {
            walk::<B, S, LEFT, RIGHT>(body, seed, left, right, out_left, out_right, start, end);
        },
    }
}

/// # Safety
/// Host supports SSE2; pointers and range satisfy [`walk`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn featured_sse<B, R, const LEFT: bool, const RIGHT: bool>(
    body: B,
    seed: *const R::Elem,
    left: *const R::Elem,
    right: *const R::Elem,
    out_left: *mut R::Elem,
    out_right: *mut R::Elem,
    start: usize,
    end: usize,
) where
    B: FusedPair,
    R: SlotReg,
{
    // SAFETY: caller proves the range; this function enables the register's SSE2 instructions.
    unsafe { walk::<B, R, LEFT, RIGHT>(body, seed, left, right, out_left, out_right, start, end) }
}

/// # Safety
/// Host supports AVX2 and FMA; pointers and range satisfy [`walk`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn featured_avx2<B, R, const LEFT: bool, const RIGHT: bool>(
    body: B,
    seed: *const R::Elem,
    left: *const R::Elem,
    right: *const R::Elem,
    out_left: *mut R::Elem,
    out_right: *mut R::Elem,
    start: usize,
    end: usize,
) where
    B: FusedPair,
    R: SlotReg,
{
    // SAFETY: caller proves the range; this function enables the register's AVX2/FMA instructions.
    unsafe { walk::<B, R, LEFT, RIGHT>(body, seed, left, right, out_left, out_right, start, end) }
}

/// AVX-512 pair walk. Execution is hardware-deferred until an AVX-512 host is
/// admitted; scalar, SSE, and AVX2 cover this machine.
///
/// # Safety
/// Host supports AVX-512F; pointers and range satisfy [`walk`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn featured_avx512<B, R, const LEFT: bool, const RIGHT: bool>(
    body: B,
    seed: *const R::Elem,
    left: *const R::Elem,
    right: *const R::Elem,
    out_left: *mut R::Elem,
    out_right: *mut R::Elem,
    start: usize,
    end: usize,
) where
    B: FusedPair,
    R: SlotReg,
{
    // SAFETY: caller proves the range; this function enables the register's AVX-512F instructions.
    unsafe { walk::<B, R, LEFT, RIGHT>(body, seed, left, right, out_left, out_right, start, end) }
}

/// # Safety
/// Inputs cover initialized elements in start..end; requested outputs exclusively cover that
/// range without aliasing inputs or each other. The host supports R's instructions.
/// start <= end; R::WIDTH is nonzero and R::Scalar has width one.
#[inline(always)]
unsafe fn walk<B, R, const LEFT: bool, const RIGHT: bool>(
    body: B,
    seed: *const R::Elem,
    left: *const R::Elem,
    right: *const R::Elem,
    out_left: *mut R::Elem,
    out_right: *mut R::Elem,
    start: usize,
    end: usize,
) where
    B: FusedPair,
    R: SlotReg,
{
    let mut index = start;
    let wide_end = start + (end - start) / R::WIDTH * R::WIDTH;

    while index < wide_end {
        // SAFETY: the complete register fits below wide_end, within this exclusive partition.
        unsafe {
            store_at::<B, R, LEFT, RIGHT>(body, seed, left, right, out_left, out_right, index)
        }
        index += R::WIDTH;
    }

    while index < end {
        // SAFETY: the scalar tail accesses one remaining element, never a partial register.
        unsafe {
            store_at::<B, R::Scalar, LEFT, RIGHT>(
                body, seed, left, right, out_left, out_right, index,
            )
        }
        index += 1;
    }
}

/// # Safety
/// Inputs cover R::WIDTH initialized elements at index; requested outputs exclusively cover
/// those slots without aliasing inputs or each other. The host supports R's instructions.
#[inline(always)]
unsafe fn store_at<B, R, const LEFT: bool, const RIGHT: bool>(
    body: B,
    seed: *const R::Elem,
    left: *const R::Elem,
    right: *const R::Elem,
    out_left: *mut R::Elem,
    out_right: *mut R::Elem,
    index: usize,
) where
    B: FusedPair,
    R: SlotReg,
{
    // SAFETY: the caller provides three readable registers at index and the required ISA.
    let grads = unsafe {
        R::apply::<B, LEFT, RIGHT>(
            body,
            R::load(seed.add(index)),
            R::load(left.add(index)),
            R::load(right.add(index)),
        )
    };

    if LEFT {
        // SAFETY: LEFT guarantees a live exclusive output register at index.
        unsafe { R::store(grads.0, out_left.add(index)) }
    }

    if RIGHT {
        // SAFETY: RIGHT guarantees a live exclusive output register at index.
        unsafe { R::store(grads.1, out_right.add(index)) }
    }
}

trait SlotReg: Copy {
    type Elem: Element;
    type Scalar: SlotReg<Elem = Self::Elem>;
    const WIDTH: usize;

    /// # Safety
    /// `pointer` addresses `WIDTH` initialized elements; host supports this register's ISA.
    unsafe fn load(pointer: *const Self::Elem) -> Self;

    /// # Safety
    /// `pointer` addresses `WIDTH` exclusive element slots; host supports this register's ISA.
    unsafe fn store(self, pointer: *mut Self::Elem);

    #[inline(always)]
    fn apply<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
        body: B,
        seed: Self,
        left: Self,
        right: Self,
    ) -> (Self, Self) {
        let _ = (body, seed, left, right, LEFT, RIGHT);
        unreachable!("register selects its own pair formula")
    }
}

macro_rules! float_reg {
    ($ty:ty, $scalar:ty, $pair:ident) => {
        impl SlotReg for $ty {
            type Elem = <Self as LaneOps>::Elem;
            type Scalar = $scalar;
            const WIDTH: usize = <Self as LaneOps>::WIDTH;

            #[inline(always)]
            unsafe fn load(pointer: *const Self::Elem) -> Self {
                // SAFETY: SlotReg's readable WIDTH elements satisfy LaneOps::load.
                unsafe { <Self as LaneOps>::load(pointer) }
            }

            #[inline(always)]
            unsafe fn store(self, pointer: *mut Self::Elem) {
                // SAFETY: SlotReg's exclusive WIDTH slots satisfy LaneOps::store.
                unsafe { <Self as LaneOps>::store(self, pointer) }
            }

            #[inline(always)]
            fn apply<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
                body: B,
                seed: Self,
                left: Self,
                right: Self,
            ) -> (Self, Self) {
                body.$pair::<Self, LEFT, RIGHT>(seed, left, right)
            }
        }
    };
}

float_reg!(F32x1, F32x1, pair_f32);
float_reg!(F64x1, F64x1, pair_f64);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
float_reg!(F32x4, F32x1, pair_f32);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
float_reg!(F32x8, F32x1, pair_f32);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
float_reg!(F32x16, F32x1, pair_f32);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
float_reg!(F64x2, F64x1, pair_f64);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
float_reg!(F64x4, F64x1, pair_f64);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
float_reg!(F64x8, F64x1, pair_f64);

#[derive(Clone, Copy)]
struct HalfReg<H, L>(L, PhantomData<H>);

impl<H: Half, L: Lanes> SlotReg for HalfReg<H, L> {
    type Elem = H;
    type Scalar = HalfReg<H, F32x1>;
    const WIDTH: usize = L::WIDTH;

    #[inline(always)]
    unsafe fn load(pointer: *const H) -> Self {
        let mut values = [0.0f32; 16];

        for (index, lane) in values.iter_mut().enumerate().take(L::WIDTH) {
            // SAFETY: index is below WIDTH, within the caller's initialized half span.
            *lane = unsafe { pointer.add(index).read_unaligned() }.widen();
        }

        // SAFETY: supported lane widths are at most 16; values is fully initialized.
        Self(unsafe { L::load(values.as_ptr()) }, PhantomData)
    }

    #[inline(always)]
    unsafe fn store(self, pointer: *mut H) {
        let mut values = [0.0f32; 16];
        // SAFETY: supported lane widths are at most 16, within this exclusive local array.
        unsafe { self.0.store(values.as_mut_ptr()) }

        for (index, lane) in values.iter().enumerate().take(L::WIDTH) {
            // SAFETY: index is below WIDTH, within the caller's exclusive half output span.
            unsafe { pointer.add(index).write_unaligned(H::narrow(*lane)) }
        }
    }

    #[inline(always)]
    fn apply<B: FusedPair, const LEFT: bool, const RIGHT: bool>(
        body: B,
        seed: Self,
        left: Self,
        right: Self,
    ) -> (Self, Self) {
        let (first, second) = body.pair_half::<H, L, LEFT, RIGHT>(seed.0, left.0, right.0);
        (Self(first, PhantomData), Self(second, PhantomData))
    }
}
