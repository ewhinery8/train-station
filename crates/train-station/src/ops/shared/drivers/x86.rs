//! `#[target_feature]` instantiations of packed tile loops.

#![allow(clippy::too_many_arguments)]
use crate::ops::shared::bodies::{
    BinaryBody, BoolBinaryBody, BoolUnaryBody, ClassifyBody, CompareBody, UnaryBody,
};
use crate::ops::shared::drivers::boolean::{
    packed_bool_binary_tile, packed_bool_unary_tile, packed_compare_tile,
};
use crate::ops::shared::drivers::class::packed_classify_tile;
use crate::ops::shared::drivers::live::{LiveJob, drive_binary, drive_unary};
use crate::ops::shared::drivers::{packed_binary_tile, packed_unary_tile};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, U8x16, U8x32, U8x64};
use crate::ops::shared::simd::{Isa, binary_isa_tiers};
use crate::ops::shared::span::SpanClass;
/// One `#[target_feature]` packed binary tile function `$name` for `$feature`, over lane type `$lanes`; the `mask` arm takes a `mask_tail` flag, the `false` arm never masks the tail.
macro_rules! target_feature_binary_tile {
    ($name:ident, $feature:literal, $lanes:ty, false) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `left` and `right` address initialized elements and `out` addresses exclusive element
        /// slots for the indices `start..end`, a disjoint packed span.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: BinaryBody, E: LaneElement>(
            body: B,
            left: *const E,
            right: *const E,
            out: *mut E,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_binary_tile::<B, $lanes>(body, left, right, out, start, end, false) }
        }
    };
    ($name:ident, $feature:literal, $lanes:ty, mask) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `left` and `right` address initialized elements and `out` addresses exclusive element
        /// slots for the indices `start..end`, a disjoint packed span.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: BinaryBody, E: LaneElement>(
            body: B,
            mask_tail: bool,
            left: *const E,
            right: *const E,
            out: *mut E,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe {
                packed_binary_tile::<B, $lanes>(body, left, right, out, start, end, mask_tail)
            }
        }
    };
}

/// One `#[target_feature]` packed unary tile function `$name` for `$feature`, over lane type `$lanes`; the `mask` arm takes a `mask_tail` flag, the `false` arm never masks the tail.
macro_rules! target_feature_unary_tile {
    ($name:ident, $feature:literal, $lanes:ty, false) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `input` addresses initialized elements and `out` addresses exclusive element slots for
        /// the indices `start..end`, a disjoint packed span.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: UnaryBody, E: LaneElement>(
            body: B,
            input: *const E,
            out: *mut E,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_unary_tile::<B, $lanes>(body, input, out, start, end, false) }
        }
    };
    ($name:ident, $feature:literal, $lanes:ty, mask) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `input` addresses initialized elements and `out` addresses exclusive element slots for
        /// the indices `start..end`, a disjoint packed span.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: UnaryBody, E: LaneElement>(
            body: B,
            mask_tail: bool,
            input: *const E,
            out: *mut E,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_unary_tile::<B, $lanes>(body, input, out, start, end, mask_tail) }
        }
    };
}

/// One `#[target_feature]` packed classify tile function `$name` for `$feature`, over lane type `$lanes`: f32 in, one Bool byte out.
macro_rules! target_feature_classify_tile {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `input` addresses initialized f32 values and `out` addresses exclusive Bool bytes for
        /// the indices `start..end`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: ClassifyBody>(
            body: B,
            input: *const f32,
            out: *mut u8,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_classify_tile::<B, $lanes>(body, input, out, start, end) }
        }
    };
}

/// One `#[target_feature]` packed compare tile function `$name` for `$feature`, over lane type `$lanes`: two f32 operands in, one Bool byte out.
macro_rules! target_feature_compare_tile {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `left` and `right` address initialized f32 values and `out` addresses exclusive Bool
        /// bytes for the indices `start..end`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: CompareBody>(
            body: B,
            left: *const f32,
            right: *const f32,
            out: *mut u8,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_compare_tile::<B, $lanes>(body, left, right, out, start, end) }
        }
    };
}

/// One `#[target_feature]` packed Bool binary tile function `$name` for `$feature`, over lane type `$lanes`.
macro_rules! target_feature_bool_binary_tile {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `left` and `right` address initialized Bool bytes and `out` addresses exclusive Bool
        /// bytes for the indices `start..end`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: BoolBinaryBody>(
            body: B,
            left: *const u8,
            right: *const u8,
            out: *mut u8,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_bool_binary_tile::<B, $lanes>(body, left, right, out, start, end) }
        }
    };
}

/// One `#[target_feature]` packed Bool unary tile function `$name` for `$feature`, over lane type `$lanes`.
macro_rules! target_feature_bool_unary_tile {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `input` addresses initialized Bool bytes and `out` addresses exclusive Bool bytes for
        /// the indices `start..end`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: BoolUnaryBody>(
            body: B,
            input: *const u8,
            out: *mut u8,
            start: usize,
            end: usize,
        ) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { packed_bool_unary_tile::<B, $lanes>(body, input, out, start, end) }
        }
    };
}

target_feature_unary_tile!(unary_sse, "sse2", <E as LaneElement>::Sse, false);
target_feature_unary_tile!(unary_avx2, "avx2,fma", <E as LaneElement>::Avx2, mask);
target_feature_unary_tile!(unary_avx512, "avx512f", <E as LaneElement>::Avx512, mask);
target_feature_compare_tile!(compare_sse, "sse2", F32x4);
target_feature_compare_tile!(compare_avx2, "avx2,fma", F32x8);
target_feature_compare_tile!(compare_avx512, "avx512f", F32x16);
target_feature_classify_tile!(classify_sse, "sse2", F32x4);
target_feature_classify_tile!(classify_avx2, "avx2,fma", F32x8);
target_feature_classify_tile!(classify_avx512, "avx512f", F32x16);
target_feature_bool_binary_tile!(bool_binary_sse, "sse2", U8x16);
target_feature_bool_binary_tile!(bool_binary_avx2, "avx2,fma", U8x32);
target_feature_bool_binary_tile!(bool_binary_avx512, "avx512f", U8x64);
target_feature_bool_unary_tile!(bool_unary_sse, "sse2", U8x16);
target_feature_bool_unary_tile!(bool_unary_avx2, "avx2,fma", U8x32);
target_feature_bool_unary_tile!(bool_unary_avx512, "avx512f", U8x64);
/// # Safety
/// Host ISA; packed span.
pub(in crate::ops::shared) unsafe fn run_packed_unary<B: UnaryBody, E: LaneElement>(
    body: B,
    isa: Isa,
    mask_tail: bool,
    input: *const E,
    out: *mut E,
    start: usize,
    end: usize,
) {
    match isa {
        Isa::Sse => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { unary_sse::<B, E>(body, input, out, start, end) }
        }
        Isa::Avx2 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { unary_avx2::<B, E>(body, mask_tail, input, out, start, end) }
        }
        Isa::Avx512 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { unary_avx512::<B, E>(body, mask_tail, input, out, start, end) }
        }
    }
}

/// # Safety
/// Host ISA; packed span.
pub(in crate::ops::shared) unsafe fn run_classify<B: ClassifyBody>(
    body: B,
    isa: Isa,
    input: *const f32,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    match isa {
        Isa::Sse => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { classify_sse(body, input, out, start, end) }
        }
        Isa::Avx2 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { classify_avx2(body, input, out, start, end) }
        }
        Isa::Avx512 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { classify_avx512(body, input, out, start, end) }
        }
    }
}

/// # Safety
/// Host ISA; packed span.
pub(in crate::ops::shared) unsafe fn run_compare<B: CompareBody>(
    body: B,
    isa: Isa,
    left: *const f32,
    right: *const f32,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    match isa {
        Isa::Sse => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { compare_sse(body, left, right, out, start, end) }
        }
        Isa::Avx2 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { compare_avx2(body, left, right, out, start, end) }
        }
        Isa::Avx512 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { compare_avx512(body, left, right, out, start, end) }
        }
    }
}

/// # Safety
/// Host ISA; packed span.
pub(in crate::ops::shared) unsafe fn run_bool_binary<B: BoolBinaryBody>(
    body: B,
    isa: Isa,
    left: *const u8,
    right: *const u8,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    match isa {
        Isa::Sse => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { bool_binary_sse(body, left, right, out, start, end) }
        }
        Isa::Avx2 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { bool_binary_avx2(body, left, right, out, start, end) }
        }
        Isa::Avx512 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { bool_binary_avx512(body, left, right, out, start, end) }
        }
    }
}

/// # Safety
/// Host ISA; packed span.
pub(in crate::ops::shared) unsafe fn run_bool_unary<B: BoolUnaryBody>(
    body: B,
    isa: Isa,
    input: *const u8,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    match isa {
        Isa::Sse => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { bool_unary_sse(body, input, out, start, end) }
        }
        Isa::Avx2 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { bool_unary_avx2(body, input, out, start, end) }
        }
        Isa::Avx512 => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { bool_unary_avx512(body, input, out, start, end) }
        }
    }
}

/// One `#[target_feature]` live-span binary driver `$name` for `$feature`, over lane type `$lanes`.
macro_rules! target_feature_live_binary_driver {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `job` satisfies the live-job contract of `drive_binary` and `drive_unary`: its pointers
        /// are live for the logical outputs `[start, end)`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: BinaryBody, E: LaneElement>(body: B, job: LiveJob<'_>) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { drive_binary::<B, $lanes>(body, &job) }
        }
    };
}

/// One `#[target_feature]` live-span unary driver `$name` for `$feature`, over lane type `$lanes`.
macro_rules! target_feature_live_unary_driver {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `job` satisfies the live-job contract of `drive_binary` and `drive_unary`: its pointers
        /// are live for the logical outputs `[start, end)`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: UnaryBody, E: LaneElement>(body: B, job: LiveJob<'_>) {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { drive_unary::<B, $lanes>(body, &job) }
        }
    };
}

target_feature_live_unary_driver!(live_un_sse, "sse2", <E as LaneElement>::Sse);
target_feature_live_unary_driver!(live_un_avx2, "avx2,fma", <E as LaneElement>::Avx2);
target_feature_live_unary_driver!(live_un_avx512, "avx512f", <E as LaneElement>::Avx512);

/// Instantiate the declared binary tiers for packed and live drivers and their dispatch.
macro_rules! binary_driver_family {
    (() $(
        $isa:ident, $feature:literal, $_label:literal, $_registration:ident, $tail:tt =>
        ($packed:ident, $live:ident);
    )+) => {
        $(
            target_feature_binary_tile!($packed, $feature, <E as LaneElement>::$isa, $tail);
            target_feature_live_binary_driver!($live, $feature, <E as LaneElement>::$isa);
        )+

        /// # Safety
        /// Host ISA; packed span.
        pub(in crate::ops::shared) unsafe fn run_packed_binary<B: BinaryBody, E: LaneElement>(
            body: B,
            isa: Isa,
            mask_tail: bool,
            left: *const E,
            right: *const E,
            out: *mut E,
            start: usize,
            end: usize,
        ) {
            match isa {
                $(Isa::$isa => {
                    // SAFETY: the caller enabled this ISA and proved the packed span.
                    unsafe {
                        binary_driver_family!(
                            @packed $tail, $packed,
                            body, mask_tail, left, right, out, start, end
                        )
                    }
                })+
            }
        }

        /// # Safety
        /// Host ISA matches `isa`. `job` is a disjoint live span of that class.
        pub(in crate::ops::shared) unsafe fn run_live_binary<B: BinaryBody, E: LaneElement>(
            body: B,
            isa: Isa,
            class: SpanClass,
            job: LiveJob<'_>,
        ) {
            match (class, isa) {
                $(
                    (
                        SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner,
                        Isa::$isa,
                    ) => {
                        // SAFETY: the caller enabled this ISA and proved the live span.
                        unsafe { $live::<B, E>(body, job) }
                    }
                )+
                _ => {
                    // SAFETY: the caller proved the live span.
                    unsafe { drive_binary::<B, E::Scalar>(body, &job) }
                }
            }
        }
    };
    (@packed false, $name:ident, $body:ident, $mask:ident, $($argument:ident),+) => {
        $name($body, $($argument),+)
    };
    (@packed mask, $name:ident, $body:ident, $mask:ident, $($argument:ident),+) => {
        $name($body, $mask, $($argument),+)
    };
}

binary_isa_tiers!(binary_driver_family);

/// # Safety
/// Host ISA matches `isa`. `job` is a disjoint live unary span of that class.
pub(in crate::ops::shared) unsafe fn run_live_unary<B: UnaryBody, E: LaneElement>(
    body: B,
    isa: Isa,
    class: SpanClass,
    job: LiveJob<'_>,
) {
    match (class, isa) {
        (
            SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner,
            Isa::Sse,
        ) => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { live_un_sse::<B, E>(body, job) }
        }
        (
            SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner,
            Isa::Avx2,
        ) => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { live_un_avx2::<B, E>(body, job) }
        }
        (
            SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner,
            Isa::Avx512,
        ) => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { live_un_avx512::<B, E>(body, job) }
        }
        _ => {
            // SAFETY: the caller enabled this ISA and proved the packed or live span.
            unsafe { drive_unary::<B, E::Scalar>(body, &job) }
        }
    }
}
