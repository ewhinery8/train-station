//! Registered block adapters reuse the native unary tile bodies and ISA drivers.
//!
//! Attribute unary kernels (`clamp`, `leaky_relu`, `gelu`) publish a tile through
//! `unary_attr_fused_kernels`. The snapshot selects the same F32 body the
//! whole-operation kernel runs. F64 kernels stay untiled: this interpreter stores F32.
use super::bodies::{BinaryBody, UnaryBody};
use super::drivers::{packed_binary_tile, packed_unary_tile};
use super::lanes::F32x1;
use super::simd::Isa;
use crate::kernel::{IsaLane, KernelSignature, TileCall, TileFailure};

pub(crate) fn supports(signature: KernelSignature<'_>, arity: usize) -> bool {
    signature.inputs.len() == arity
        && signature.outputs.len() == 1
        && signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .all(|spec| {
                spec.dtype == crate::dtype::F32_DTYPE.identity()
                    && spec.device == crate::runtime::CPU_DEVICE
                    && spec.layout.is_contiguous()
                    && spec.layout.element_stride() == 4
                    && spec.layout.byte_offset().is_multiple_of(4)
                    && spec.layout.shape() == signature.outputs[0].layout.shape()
            })
}

fn isa(lane: IsaLane) -> Option<Isa> {
    match lane {
        IsaLane::Sse => Some(Isa::Sse),
        IsaLane::Avx2 => Some(Isa::Avx2),
        IsaLane::Avx512 => Some(Isa::Avx512),
        IsaLane::Scalar => None,
    }
}

pub(crate) fn unary<B: UnaryBody>(body: B, call: TileCall<'_>) -> Result<(), TileFailure> {
    let (inputs, output, configuration) = call.into_parts();
    // SAFETY: registration predicate and interpreter prove packed equal-length
    // initialized F32 inputs, disjoint output and CPU/OS-gated configuration.
    unsafe {
        match isa(configuration.isa()) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(isa) => super::drivers::x86::run_packed_unary::<B, f32>(
                body,
                isa,
                super::drivers::run::mask_tail(Some(isa), configuration.tail()),
                inputs[0].as_ptr(),
                output.as_mut_ptr().cast::<f32>(),
                0,
                output.len(),
            ),
            _ => packed_unary_tile::<B, F32x1>(
                body,
                inputs[0].as_ptr(),
                output.as_mut_ptr().cast::<f32>(),
                0,
                output.len(),
                false,
            ),
        }
    };

    Ok(())
}

pub(crate) fn binary<B: BinaryBody>(body: B, call: TileCall<'_>) -> Result<(), TileFailure> {
    let (inputs, output, configuration) = call.into_parts();
    // SAFETY: same validated packed, initialized, disjoint and ISA-gated spans.
    unsafe {
        match isa(configuration.isa()) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(isa) => super::drivers::x86::run_packed_binary::<B, f32>(
                body,
                isa,
                super::drivers::run::mask_tail(Some(isa), configuration.tail()),
                inputs[0].as_ptr(),
                inputs[1].as_ptr(),
                output.as_mut_ptr().cast::<f32>(),
                0,
                output.len(),
            ),
            _ => packed_binary_tile::<B, F32x1>(
                body,
                inputs[0].as_ptr(),
                inputs[1].as_ptr(),
                output.as_mut_ptr().cast::<f32>(),
                0,
                output.len(),
                false,
            ),
        }
    };

    Ok(())
}

pub(crate) fn unary_pair<B1: UnaryBody, B2: UnaryBody>(first: B1, second: B2, call: TileCall<'_>) {
    let (inputs, output, configuration) = call.into_parts();
    // SAFETY: metadata-bound exact pair, initialized equal-length packed input,
    // exclusive output, <=1024 elements, and CPU/OS-gated native ISA.
    unsafe {
        match configuration.isa() {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Sse => pair_sse(
                (first, second),
                (inputs[0].as_ptr(), output.as_mut_ptr().cast::<f32>()),
                output.len(),
            ),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Avx2 => pair_avx2(
                (first, second),
                (inputs[0].as_ptr(), output.as_mut_ptr().cast::<f32>()),
                output.len(),
            ),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Avx512 => pair_avx512(
                (first, second),
                (inputs[0].as_ptr(), output.as_mut_ptr().cast::<f32>()),
                output.len(),
            ),
            _ => super::drivers::fuse_unary_tile::<B1, B2, F32x1>(
                first,
                second,
                inputs[0].as_ptr(),
                output.as_mut_ptr().cast::<f32>(),
                output.len(),
            ),
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! pair_driver {
    ($name:ident, $features:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `input` addresses `length` initialized f32 values and `output` addresses `length`
        /// exclusive f32 slots, disjoint from the input; `length` is at most one tile.
        #[target_feature(enable = $features)]
        unsafe fn $name<B1: UnaryBody, B2: UnaryBody>(
            (first, second): (B1, B2),
            (input, output): (*const f32, *mut f32),
            length: usize,
        ) {
            // SAFETY: feature gate and bounded/disjoint initialized spans proved by caller.
            unsafe {
                super::drivers::fuse_unary_tile::<B1, B2, $lanes>(
                    first, second, input, output, length,
                )
            };
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pair_driver!(pair_sse, "sse2", super::lanes::F32x4);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pair_driver!(pair_avx2, "avx2,fma", super::lanes::F32x8);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pair_driver!(pair_avx512, "avx512f", super::lanes::F32x16);

/// Four content-total attribute unary kernels with a packed F32 fusion tile.
///
/// `$tile_run` applies one snapshot. `$tile_pair` applies two snapshots in order.
/// Both call `unary` / `unary_pair`, so the lane rounding matches the unfused
/// kernel. The pair predicate is unconditional because every snapshot of these
/// kernels is content-total. F64 bands keep `unary_attr_kernels_with`.
macro_rules! unary_attr_fused_kernels {
    (
        $attr:ty, $run:path, $supports:path, $tile_run:path, $tile_pair:path,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident
    ) => {
        #[doc = concat!("`", stringify!($scalar), "`: the portable scalar CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $scalar;
        #[doc = concat!("`", stringify!($sse), "`: the SSE CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $sse;
        #[doc = concat!("`", stringify!($avx2), "`: the AVX2 CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx2;
        #[doc = concat!("`", stringify!($avx512), "`: the AVX-512 CPU lane of the unary attribute kernel set with `", stringify!($attr), "` attributes.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx512;
        macro_rules! fused_attr_one {
            ($ty:ty, $isa:expr) => {
                // SAFETY: unary layout is gated in supports; the output lease is exclusive.
                unsafe impl $crate::kernel::Kernel for $ty {
                    type Attributes = $attr;
                    const TILE: Option<$crate::kernel::TileImplementation<$attr>> =
                        Some($crate::kernel::TileImplementation {
                            supports: |_, signature| {
                                $crate::ops::shared::fusion_tiles::supports(signature, 1)
                            },
                            run: $tile_run,
                            pair: Some($crate::kernel::TilePairImplementation {
                                supports: |_, _| true,
                                run: $tile_pair,
                            }),
                        });
                    fn supports(
                        &self,
                        _attributes: &$attr,
                        signature: $crate::kernel::KernelSignature<'_>,
                    ) -> bool {
                        let ok = $supports(signature);
                        match $isa {
                            Some(isa) => isa.host_available() && ok,
                            None => ok,
                        }
                    }

                    fn configurations(
                        &self,
                        _attributes: &$attr,
                        query: $crate::kernel::ConfigurationQuery<'_>,
                    ) -> $crate::kernel::ConfigurationSet {
                        let lane = $crate::ops::shared::drivers::run::isa_lane($isa);
                        $crate::ops::shared::cpu::unary_configs(query, lane)
                    }

                    fn run(
                        &self,
                        attributes: &$attr,
                        mut call: $crate::kernel::KernelCall<'_>,
                    ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError>
                    {
                        $run(attributes, $isa, &mut call)
                    }
                }
            };
        }
        fused_attr_one!($scalar, Option::<$crate::ops::shared::simd::Isa>::None);
        fused_attr_one!($sse, Some($crate::ops::shared::simd::Isa::Sse));
        fused_attr_one!($avx2, Some($crate::ops::shared::simd::Isa::Avx2));
        fused_attr_one!($avx512, Some($crate::ops::shared::simd::Isa::Avx512));
    };
}

pub(crate) use unary_attr_fused_kernels;
