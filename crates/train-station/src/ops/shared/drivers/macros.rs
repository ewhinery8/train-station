//! Elementwise ISA kernel registration macros.

/// Four ZST kernels + install. `$kind` selects the element types, the lane driver and the
/// priority slot, and is one of: `binary`, `unary`, `compare`, `bool_binary`, `bool_unary` or
/// `classify` (F32 registers; the Bool kinds work on Bool bytes); `binary_f64`,
/// `binary_f64_packed_nan`, `unary_f64` or `compare_f64` (F64 registers); `binary_half`,
/// `binary_half_packed_nan`, `binary_half_quotient`, `unary_half` or `compare_half` (each serves
/// F32, F16 and Bf16 operands). The optional trailing literal is the kernel version (default
/// `"1.0.0"`). The generated install function is named `install_kernels`; the
/// macro fixes that name and callers refer to it.
macro_rules! elementwise_kernels {
    (@dtypes binary) => { " for F32 tensors" };
    (@dtypes unary) => { " for F32 tensors" };
    (@dtypes compare) => { " for F32 tensors" };
    (@dtypes binary_f64) => { " for F64 tensors" };
    (@dtypes binary_f64_packed_nan) => { " for F64 tensors" };
    (@dtypes unary_f64) => { " for F64 tensors" };
    (@dtypes compare_f64) => { " for F64 tensors" };
    (@dtypes binary_half) => { " for F32, F16 and BF16 tensors" };
    (@dtypes binary_half_packed_nan) => { " for F32, F16 and BF16 tensors" };
    (@dtypes binary_half_quotient) => { " for F32, F16 and BF16 tensors" };
    (@dtypes unary_half) => { " for F32, F16 and BF16 tensors" };
    (@dtypes compare_half) => { " for F32, F16 and BF16 tensors" };
    (@dtypes $kind:ident) => { "" };
    (
        $kind:ident, $body:expr, $op:expr, $prefix:expr,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident
    ) => {
        $crate::elementwise_kernels!(
            $kind, $body, $op, $prefix, $scalar, $sse, $avx2, $avx512, "1.0.0"
        );
    };
    (
        $kind:ident, $body:expr, $op:expr, $prefix:expr,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident, $version:literal
    ) => {
        #[doc = concat!("Elementwise CPU kernel", $crate::elementwise_kernels!(@dtypes $kind), " on the portable scalar lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $scalar;
        #[doc = concat!("Elementwise CPU kernel", $crate::elementwise_kernels!(@dtypes $kind), " on the SSE2 lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $sse;
        #[doc = concat!("Elementwise CPU kernel", $crate::elementwise_kernels!(@dtypes $kind), " on the AVX2 lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx2;
        #[doc = concat!("Elementwise CPU kernel", $crate::elementwise_kernels!(@dtypes $kind), " on the AVX-512 lane.")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx512;
        macro_rules! elementwise_isa_kernel {
                    ($ty:ty, $isa:expr) => {
                        // SAFETY: layout gated in supports; exclusive outputs.
                        unsafe impl $crate::kernel::Kernel for $ty {
                            type Attributes = ();
                            const TILE: Option<$crate::kernel::TileImplementation<()>> = $crate::elementwise_kernels!(@tile $kind, $body);
                            fn supports(
                                &self,
                                _attributes: &(),
                                signature: $crate::kernel::KernelSignature<'_>,
                            ) -> bool {
                                let ok = $crate::elementwise_kernels!(@supports $kind, signature, $isa);
                                match $isa {
                                    Some(isa) => isa.host_available() && ok,
                                    None => ok,
                                }
                            }

                            fn configurations(
                                &self,
                                _attributes: &(),
                                query: $crate::kernel::ConfigurationQuery<'_>,
                            ) -> $crate::kernel::ConfigurationSet {
                                let lane = $crate::ops::shared::drivers::run::isa_lane($isa);
                                $crate::elementwise_kernels!(@configs $kind, query, lane)
                            }

                            fn run(
                                &self,
                                _attributes: &(),
                                mut call: $crate::kernel::KernelCall<'_>,
                            ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                                $crate::elementwise_kernels!(@run $kind, $body, $isa, call)
                            }
                        }
                    };
                }
        elementwise_isa_kernel!($scalar, Option::<$crate::ops::shared::simd::Isa>::None);
        elementwise_isa_kernel!($sse, Some($crate::ops::shared::simd::Isa::Sse));
        elementwise_isa_kernel!($avx2, Some($crate::ops::shared::simd::Isa::Avx2));
        elementwise_isa_kernel!($avx512, Some($crate::ops::shared::simd::Isa::Avx512));
        pub(in crate::ops) fn install_kernels(
            builder: &mut $crate::runtime::RuntimeBuilder,
        ) -> Result<(), $crate::error::TensorError> {
            $crate::ops::shared::drivers::run::register_elementwise(
                builder,
                $op,
                $crate::ops::shared::drivers::run::ElementwiseNames {
                    scalar: concat!($prefix, "_cpu_scalar"),
                    sse: concat!($prefix, "_cpu_sse"),
                    avx2: concat!($prefix, "_cpu_avx2"),
                    avx512: concat!($prefix, "_cpu_avx512"),
                    version: $version,
                    slot: $crate::elementwise_kernels!(@slot $kind),
                },
                ($scalar, $sse, $avx2, $avx512),
            )
        }
    };
    (@tile unary, $body:expr) => { Some($crate::kernel::TileImplementation {
        supports: |_, signature| $crate::ops::shared::fusion_tiles::supports(signature, 1),
        run: |_, call| $crate::ops::shared::fusion_tiles::unary($body, call),
        pair: Some($crate::kernel::TilePairImplementation {
            supports: |_, _| true,
            run: |_, _, call| $crate::ops::shared::fusion_tiles::unary_pair($body, $body, call),
        }),
    }) };
    (@tile unary_half, $body:expr) => { $crate::elementwise_kernels!(@tile unary, $body) };
    (@tile binary, $body:expr) => { Some($crate::kernel::TileImplementation {
        supports: |_, signature| $crate::ops::shared::fusion_tiles::supports(signature, 2),
        run: |_, call| $crate::ops::shared::fusion_tiles::binary($body, call),
        pair: None,
    }) };
    (@tile binary_half, $body:expr) => { $crate::elementwise_kernels!(@tile binary, $body) };
    (@tile binary_half_packed_nan, $body:expr) => { $crate::elementwise_kernels!(@tile binary, $body) };
    (@tile binary_half_quotient, $body:expr) => { $crate::elementwise_kernels!(@tile binary, $body) };
    (@tile $other:ident, $body:expr) => { None };
    (@supports binary_half, $sig:expr, $isa:expr) => {{
        $crate::ops::shared::predicate::supports_binary::<f32>($sig)
        || $crate::ops::shared::predicate::supports_binary::<$crate::dtype::F16>($sig)
        || $crate::ops::shared::predicate::supports_binary::<$crate::dtype::Bf16>($sig)
    }};
    (@supports binary_half_packed_nan, $sig:expr, $isa:expr) => {
        $crate::elementwise_kernels!(@supports binary_half, $sig, $isa)
    };
    (@supports binary_half_quotient, $sig:expr, $isa:expr) => {
        $crate::elementwise_kernels!(@supports binary_half, $sig, $isa)
    };
    (@configs binary_half_quotient, $q:expr, $lane:expr) => {
        $crate::elementwise_kernels!(@configs binary_half, $q, $lane)
    };
    (@run binary_half_quotient, $body:expr, $isa:expr, $call:ident) => {{
        // A half quotient truncates differently for a single-element divisor (ATen's scalar
        // path); the class comes from the divisor layout of this call.
        let identity = $call.inputs()[0].spec().dtype;
        let single = $crate::ops::shared::drivers::run::right_is_single_element(&$call);
        if identity == $crate::dtype::F16_DTYPE.identity() {
            if single {
                $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::F16>($crate::ops::shared::bodies::SingleElementRight($body), $isa, &mut $call)
            } else {
                $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::F16>($body, $isa, &mut $call)
            }
        } else if identity == $crate::dtype::BF16_DTYPE.identity() {
            if single {
                $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::Bf16>($crate::ops::shared::bodies::SingleElementRight($body), $isa, &mut $call)
            } else {
                $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::Bf16>($body, $isa, &mut $call)
            }
        } else {
            $crate::ops::shared::drivers::run::run_binary_body($body, $isa, &mut $call)
        }
    }};
    (@configs binary_half, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::elementwise_configs($q, $lane)
    };
    (@configs binary_half_packed_nan, $q:expr, $lane:expr) => {
        $crate::elementwise_kernels!(@configs binary_half, $q, $lane)
    };
    (@run binary_half, $body:expr, $isa:expr, $call:ident) => {{
        let identity = $call.inputs()[0].spec().dtype;
        if identity == $crate::dtype::F16_DTYPE.identity() {
            $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::F16>($body, $isa, &mut $call)
        } else if identity == $crate::dtype::BF16_DTYPE.identity() {
            $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::Bf16>($body, $isa, &mut $call)
        } else {
            $crate::ops::shared::drivers::run::run_binary_body($body, $isa, &mut $call)
        }
    }};
    (@run binary_half_packed_nan, $body:expr, $isa:expr, $call:ident) => {{
        let identity = $call.inputs()[0].spec().dtype;
        if identity == $crate::dtype::F16_DTYPE.identity() {
            $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::F16>($body, $isa, &mut $call)
        } else if identity == $crate::dtype::BF16_DTYPE.identity() {
            $crate::ops::shared::drivers::run::run_binary_body_of::<_, $crate::dtype::Bf16>($body, $isa, &mut $call)
        } else {
            // F32 packed groups share one finite-path branch per eight vectors.
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if $crate::ops::shared::packed_nan::run::<_, f32>($body, $isa, &mut $call)? {
                return Ok($crate::kernel::KernelOutcome::Ready);
            }
            $crate::ops::shared::drivers::run::run_binary_body($body, $isa, &mut $call)
        }
    }};
    (@supports unary_half, $sig:expr, $isa:expr) => {{
        $crate::ops::shared::predicate::supports_unary::<f32>($sig)
        || $crate::ops::shared::predicate::supports_unary::<$crate::dtype::F16>($sig)
        || $crate::ops::shared::predicate::supports_unary::<$crate::dtype::Bf16>($sig)
    }};
    (@configs unary_half, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::unary_configs($q, $lane)
    };
    (@run unary_half, $body:expr, $isa:expr, $call:ident) => {{
        let identity = $call.inputs()[0].spec().dtype;
        if identity == $crate::dtype::F16_DTYPE.identity() {
            $crate::ops::shared::drivers::run::run_unary_body_of::<_, $crate::dtype::F16>($body, $isa, &mut $call)
        } else if identity == $crate::dtype::BF16_DTYPE.identity() {
            $crate::ops::shared::drivers::run::run_unary_body_of::<_, $crate::dtype::Bf16>($body, $isa, &mut $call)
        } else {
            $crate::ops::shared::drivers::run::run_unary_body($body, $isa, &mut $call)
        }
    }};
    (@slot binary_f64) => {
        $crate::ops::shared::drivers::run::PrioritySlot::F64
    };
    (@slot binary_f64_packed_nan) => {
        $crate::ops::shared::drivers::run::PrioritySlot::F64
    };
    (@slot unary_f64) => {
        $crate::ops::shared::drivers::run::PrioritySlot::F64
    };
    (@slot compare_f64) => {
        $crate::ops::shared::drivers::run::PrioritySlot::F64
    };
    (@slot $other:ident) => {
        $crate::ops::shared::drivers::run::PrioritySlot::F32
    };
    (@supports binary, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_binary_f32($sig)
    }};
    (@supports unary, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_unary_f32($sig)
    }};
    (@supports binary_f64, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_binary::<f64>($sig)
    }};
    (@supports binary_f64_packed_nan, $sig:expr, $isa:expr) => {
        $crate::elementwise_kernels!(@supports binary_f64, $sig, $isa)
    };
    (@supports unary_f64, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_unary::<f64>($sig)
    }};
    (@supports compare, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_compare($sig)
    }};
    (@supports compare_f64, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_compare_of::<f64>($sig)
    }};
    (@supports compare_half, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_compare($sig)
        || $crate::ops::shared::predicate::supports_compare_of::<$crate::dtype::F16>($sig)
        || $crate::ops::shared::predicate::supports_compare_of::<$crate::dtype::Bf16>($sig)
    }};
    (@supports bool_binary, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_logical_binary($sig)
    }};
    (@supports bool_unary, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_logical_not($sig)
    }};
    (@supports classify, $sig:expr, $isa:expr) => {{
        let _isa = $isa;
        $crate::ops::shared::predicate::supports_classify($sig)
    }};
    (@configs binary, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::elementwise_configs($q, $lane)
    };
    (@configs unary, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::unary_configs($q, $lane)
    };
    (@configs binary_f64, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::elementwise_configs($q, $lane)
    };
    (@configs binary_f64_packed_nan, $q:expr, $lane:expr) => {
        $crate::elementwise_kernels!(@configs binary_f64, $q, $lane)
    };
    (@configs unary_f64, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::unary_configs($q, $lane)
    };
    (@configs compare, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::direct_serial(
            $q,
            $crate::ops::shared::cpu::declared_isa(
                $crate::ops::shared::cpu::compare_packed($q),
                $lane,
            ),
        )
    };
    (@configs compare_f64, $q:expr, $lane:expr) => {
        $crate::elementwise_kernels!(@configs compare, $q, $lane)
    };
    (@configs compare_half, $q:expr, $lane:expr) => {
        $crate::elementwise_kernels!(@configs compare, $q, $lane)
    };
    (@configs bool_binary, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::direct_serial(
            $q,
            $crate::ops::shared::cpu::declared_isa(
                $crate::ops::shared::cpu::elementwise_packed($q),
                $lane,
            ),
        )
    };
    (@configs classify, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::classify_configs($q, $lane)
    };
    (@configs bool_unary, $q:expr, $lane:expr) => {
        $crate::ops::shared::cpu::direct_serial(
            $q,
            $crate::ops::shared::cpu::declared_isa(
                $crate::ops::shared::cpu::unary_is_packed($q),
                $lane,
            ),
        )
    };
    (@run binary, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::run::run_binary_body($body, $isa, &mut $call)
    };
    (@run unary, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::run::run_unary_body($body, $isa, &mut $call)
    };
    (@run binary_f64, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::run::run_binary_body_of::<_, f64>($body, $isa, &mut $call)
    };
    (@run binary_f64_packed_nan, $body:expr, $isa:expr, $call:ident) => {{
        // F64 packed groups share one finite-path branch per eight vectors.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if $crate::ops::shared::packed_nan::run::<_, f64>($body, $isa, &mut $call)? {
            return Ok($crate::kernel::KernelOutcome::Ready);
        }
        $crate::ops::shared::drivers::run::run_binary_body_of::<_, f64>($body, $isa, &mut $call)
    }};
    (@run unary_f64, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::run::run_unary_body_of::<_, f64>($body, $isa, &mut $call)
    };
    (@run compare, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::boolean::run_compare_body($body, $isa, &mut $call)
    };
    (@run compare_f64, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::compare_f64::run_compare_body_f64($body, $isa, &mut $call)
    };
    (@run compare_half, $body:expr, $isa:expr, $call:ident) => {{
        let identity = $call.inputs()[0].spec().dtype;
        if identity == $crate::dtype::F16_DTYPE.identity() {
            $crate::ops::shared::drivers::compare_half::run_compare_body_half::<_, $crate::dtype::F16>($body, $isa, &mut $call)
        } else if identity == $crate::dtype::BF16_DTYPE.identity() {
            $crate::ops::shared::drivers::compare_half::run_compare_body_half::<_, $crate::dtype::Bf16>($body, $isa, &mut $call)
        } else {
            $crate::ops::shared::drivers::boolean::run_compare_body($body, $isa, &mut $call)
        }
    }};
    (@run bool_binary, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::boolean::run_bool_binary_body($body, $isa, &mut $call)
    };
    (@run bool_unary, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::boolean::run_bool_unary_body($body, $isa, &mut $call)
    };
    (@run classify, $body:expr, $isa:expr, $call:ident) => {
        $crate::ops::shared::drivers::class::run_classify_body($body, $isa, &mut $call)
    };
}

pub(crate) use elementwise_kernels;
