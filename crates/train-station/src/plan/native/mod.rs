//! Optional native x86-64 emitter for the strict F32 chain `(x + y) * z`, registered through
//! the typed [`Generator`] contract.
//!
//! The default runtime never emits. A caller opts in by installing a [`NativeAddMulProvider`]; at
//! [`Runtime::compile`](crate::Runtime::compile) time the generator writes a small machine-code
//! function into a private anonymous mapping, changes that mapping from read/write to read/execute
//! (never both at once), and wraps it in a [`NativeEntry`](crate::plan::NativeEntry) that owns the
//! mapping. Applying a compiled definition only guards and calls that code.
//!
//! Scope and numerics. One packed kernel runs the whole chain per element: one IEEE add
//! rounding, then one multiply rounding, never a fused multiply-add and never reassociated.
//! The operands are loaded in logical (left, right) order into the first and second source of
//! each `addps`/`mulps` family instruction. The hardware then yields exactly the canonical NaN
//! rule of the interpreted operations: with a NaN input the first NaN source, quieted, with
//! its sign and payload; otherwise the default NaN `0xffc00000`. The intermediate sum is
//! therefore canonical before the multiply, as the strict interpreter requires. Tails use
//! masked (AVX2) or scalar (SSE2) lanes; no element past the end is read or written.
//!
//! Layouts. Operands that have the output shape and are contiguous (an element offset is
//! allowed) are read in place. Any other layout of that shape (transposed, strided, negative
//! strides, expanded with zero strides) is gathered one stack tile at a time through its own
//! signed byte strides, then computed by the same emitted loop. An input whose shape differs
//! from the declared runtime labels misses the shape guard and runs the whole definition.
//! Worker classes above one are declined (the interpreted team tiles serve them), as the
//! build-time provider does. Both providers recognize the region by the identity
//! of the same published definition, built with the same builder calls, so they cannot drift.
//!
//! Target scope. Linux x86-64 LP64 with the default target ABI and the System V calling convention
//! is the only emitting target. GNU x32 is excluded: the emitted address and count arithmetic
//! requires 64-bit pointers and `usize`. On other targets the generator declines before mapping or
//! emission, and the complete fallback runs. Instruction-cache synchronization is not needed on
//! x86: the code is written before its first execution and the permission change is a serializing
//! system call. Emission is a bounded, constant-size step (under one page of code) on the compiling
//! thread; its bytes are charged against
//! [`CompileLimits::bytes`](crate::plan::CompileLimits::bytes) as whole mapped pages.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
mod asm;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
mod gather;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
mod x86;

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::operation::Numerics;
use crate::ops::{Add, Mul};
use crate::plan::{
    CompileOptions, Dimension, Executable, Fusion, Generation, GenerationRequest, Generator,
    GeneratorIdentity, GeneratorSpec, Slot,
};
use crate::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use crate::{F32_DTYPE, Runtime, RuntimeBuilder, TensorError};

/// Axes an operand may have: the bound of a compiled shape program, which sizes the stack
/// coordinate arrays of the gather.
pub(super) const MAX_AXES: usize = 8;

/// Tried before the build-time provider (priority 200) and the example generator.
const PRIORITY: i32 = 300;

/// Emitter, target, calling convention, instruction tiers, numerics and resource assumptions.
/// Part of every compile identity, so a change to the emitted code changes the identity and
/// the tuning key.
const GENERATOR_VERSION: &str =
    "1.0.0+emitter.1.x86_64.sysv64.tiers.avx2-sse2.strict.map.one-page.rx";

/// Instruction tier of an emitted function.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NativeTier {
    /// Eight lanes, two vectors per iteration, masked tail. Never uses FMA.
    Avx2,
    /// Four lanes, two vectors per iteration, scalar tail.
    Sse2,
}

impl NativeTier {
    #[inline]
    pub(super) const fn ordinal(self) -> usize {
        match self {
            Self::Avx2 => 0,
            Self::Sse2 => 1,
        }
    }
}

/// Counts what the native generator built and what actually ran. Optional: a provider
/// without a probe pays no shared-line write per call.
#[derive(Debug, Default)]
pub struct NativeProbe {
    pub(super) generated: AtomicUsize,
    pub(super) mapped: AtomicUsize,
    pub(super) released: AtomicUsize,
    pub(super) runs: [AtomicUsize; 2],
    pub(super) address: AtomicUsize,
    pub(super) images: [OnceLock<Box<[u8]>>; 2],
    pub(super) refusal: OnceLock<Box<str>>,
    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_abi = ""
    ))]
    pub(super) hold: NativeHold,
}

/// Test-only pause between binding and the emitted call, to interleave eviction.
#[cfg(all(
    test,
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
#[derive(Debug, Default)]
pub(super) struct NativeHold {
    pub(super) armed: std::sync::atomic::AtomicBool,
    pub(super) entered: std::sync::atomic::AtomicBool,
    pub(super) release: std::sync::atomic::AtomicBool,
}

impl NativeProbe {
    #[must_use]
    /// Creates shared, initially empty native-generation diagnostics.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Generator requests seen (construction cost, never paid when applying).
    #[inline]
    pub fn generated(&self) -> usize {
        self.generated.load(Ordering::Relaxed)
    }

    /// Executable mappings created.
    #[inline]
    pub fn mapped(&self) -> usize {
        self.mapped.load(Ordering::Relaxed)
    }

    /// Executable mappings whose OS release succeeded.
    #[inline]
    pub fn released(&self) -> usize {
        self.released.load(Ordering::Relaxed)
    }

    /// Mappings not confirmed released, including abandoned failed releases.
    #[inline]
    pub fn live(&self) -> usize {
        self.mapped().saturating_sub(self.released())
    }

    /// Calls into emitted code, in total.
    #[inline]
    pub fn runs(&self) -> usize {
        self.runs
            .iter()
            .map(|runs| runs.load(Ordering::Relaxed))
            .sum()
    }

    /// Calls into the emitted code of one tier.
    #[inline]
    pub fn tier_runs(&self, tier: NativeTier) -> usize {
        self.runs[tier.ordinal()].load(Ordering::Relaxed)
    }

    /// Base address of the most recently created code mapping (0 before the first).
    #[inline]
    pub fn last_address(&self) -> usize {
        self.address.load(Ordering::Relaxed)
    }

    /// The first emission, mapping or protection failure, including its native OS code
    /// and extent when applicable. The compile report retains only a decline reason or
    /// error kind. `None` before such a failure, including ordinary eligibility declines;
    /// later failures and successful builds leave the first cause unchanged.
    #[inline]
    pub fn refusal(&self) -> Option<&str> {
        self.refusal.get().map(AsRef::as_ref)
    }

    /// The machine code image first emitted for `tier`, for inspection with a disassembler.
    pub fn code(&self, tier: NativeTier) -> Option<&[u8]> {
        self.images[tier.ordinal()].get().map(AsRef::as_ref)
    }
}

/// Opt-in provider that emits native code for `(x + y) * z` over F32 operands of one rank
/// with runtime extents on every axis.
///
/// Install it with [`Runtime::builder`], derive the definition with [`Self::definition`] and
/// compile with [`Self::compile`]. A runtime without this provider, a target that cannot emit
/// and any definition other than the published one run the ordinary definition.
#[derive(Clone, Debug)]
pub struct NativeAddMulProvider {
    rank: usize,
    probe: Option<Arc<NativeProbe>>,
}

impl NativeAddMulProvider {
    /// A provider for operands of `rank` axes.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) for rank 0, which has no axis to
    /// specialize.
    pub fn try_new(rank: usize) -> Result<Self, TensorError> {
        if rank == 0 || rank > MAX_AXES {
            return Err(TensorError::catalog(
                "the native add-mul provider serves one to eight axes",
            ));
        }

        Ok(Self { rank, probe: None })
    }

    /// Counts generator requests, mappings and runs in `probe`.
    #[must_use]
    pub fn with_probe(mut self, probe: Arc<NativeProbe>) -> Self {
        self.probe = Some(probe);
        self
    }

    #[inline]
    /// Operand rank accepted by the provider's published definition.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// The published definition: three F32 CPU inputs sharing one runtime label per axis,
    /// `(input0 + input1) * input2`. The build-time provider derives the same
    /// definition for rank two, so both recognize the same identity.
    ///
    /// # Errors
    /// Definition-building failures (for example a rank above the supported maximum).
    pub fn definition(&self, runtime: &Runtime) -> Result<Fusion, TensorError> {
        let dimensions: Vec<Dimension> = (0..self.rank)
            .map(|axis| Dimension::Runtime(axis as u32))
            .collect();

        let mut builder = Fusion::builder(runtime);
        let inputs = (0..3)
            .map(|_| builder.input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions))
            .collect::<Result<Vec<Slot>, _>>()?;

        let sum = builder.operation(Add, &inputs[..2])?[0];
        let product = builder.operation(Mul, &[sum, inputs[2]])?[0];
        builder.finish(&[product])
    }

    /// Derives the definition and compiles it with the default options (a guarded shape
    /// variant with the default minimum size).
    ///
    /// # Errors
    /// The errors of [`Self::definition`] and [`Runtime::compile`].
    pub fn compile(&self, runtime: &Runtime) -> Result<Arc<Executable>, TensorError> {
        runtime.compile(&self.definition(runtime)?, CompileOptions::new())
    }
}

impl Provider for NativeAddMulProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_generator(
            GeneratorSpec {
                identity: GeneratorIdentity {
                    name: "native_add_mul",
                    version: GENERATOR_VERSION,
                },
                provider: ProviderIdentity::of::<Self>("1.0.0"),
                priority: PRIORITY,
            },
            NativeGenerator {
                provider: self.clone(),
                key: OnceLock::new(),
            },
        )
    }
}

/// The generator behind [`NativeAddMulProvider`].
#[derive(Debug)]
struct NativeGenerator {
    provider: NativeAddMulProvider,
    /// Identity of the published definition for this generator's catalog, derived once.
    key: OnceLock<Box<[u8]>>,
}

impl NativeGenerator {
    /// Whether the region is exactly the published definition (not a lookalike).
    fn recognizes(&self, request: &GenerationRequest<'_>) -> Result<bool, TensorError> {
        let Some(declared) = request.region().identity() else {
            return Ok(false);
        };

        if let Some(key) = self.key.get() {
            return Ok(declared.key().as_bytes() == key.as_ref());
        }

        let published = self.provider.definition(request.runtime)?;
        let Some(identity) = published.identity() else {
            return Ok(false);
        };
        let key = self.key.get_or_init(|| identity.key().as_bytes().into());

        Ok(declared.key().as_bytes() == key.as_ref())
    }
}

impl Generator for NativeGenerator {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        if let Some(probe) = &self.provider.probe {
            probe.generated.fetch_add(1, Ordering::Relaxed);
        }

        if request.workers() > 1 {
            return Ok(Generation::Declined(
                "team classes use the interpreted team tiles",
            ));
        }

        if request.region().numerics() != Numerics::STRICT {
            return Ok(Generation::Declined("numerics are not strict"));
        }

        if !self.recognizes(request)? {
            return Ok(Generation::Declined("not the native add-mul definition"));
        }

        emitter::generate(request, self.provider.probe.as_ref())
    }
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
use x86 as emitter;

#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
)))]
use unsupported as emitter;

/// Targets that cannot emit decline before any effect; the complete fallback runs.
#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
)))]
mod unsupported {
    use super::{Arc, Generation, GenerationRequest, NativeProbe, TensorError};

    pub(super) fn generate(
        _request: &GenerationRequest<'_>,
        _probe: Option<&Arc<NativeProbe>>,
    ) -> Result<Generation, TensorError> {
        Ok(Generation::Declined(
            "native emission requires Linux x86-64 LP64 System V ABI",
        ))
    }
}

#[cfg(test)]
mod tests;

impl fmt::Display for NativeTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Avx2 => "avx2",
            Self::Sse2 => "sse2",
        })
    }
}
