//! Build-time PTX artifacts for fused chains.
//!
//! An [`Artifact`] holds the PTX of one fused chain, produced ahead of time in pure Rust. A
//! build script calls [`Artifact::build`] (no driver or toolkit needed) and writes
//! [`Artifact::manifest`] and [`Artifact::ptx_bytes`]; the deployment reads them back with
//! [`Artifact::parse`] and installs the result with
//! [`CudaFusedProvider::with_artifact`](crate::cuda::CudaFusedProvider::with_artifact). Nothing
//! is emitted at install time. The driver still JIT-compiles the PTX when it loads, and NVRTC is
//! still needed for the built-in kernels.
//!
//! An artifact covers one strict F32 chain in one count mode, with one PTX module per distinct
//! block of the schedules [`FusedOptions`] offers. A runtime-count artifact serves every size;
//! an exact-count artifact serves only its own element count. [`Artifact::check`] reports
//! whether an artifact serves a request.
//!
//! The manifest carries a non-cryptographic FNV-1a 128-bit checksum. It detects truncation and
//! accidental edits and does not authenticate the producer. [`Artifact::parse`] also compares
//! every module byte for byte with what the current emitter produces for the declared chain, so
//! an edited module is refused before it reaches the driver. Machine code (cubin) is not
//! carried.
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::ptx::{self, Count, FusedNode, FusedSpec};
use crate::cuda::fused::schedule;
use crate::{ErrorKind, TensorError};

mod text;

/// Version of the PTX generator: emitter, PTX ISA, numerics and entry set. Every artifact
/// manifest records it, and an artifact built by another version is not served.
pub const GENERATOR_VERSION: &str = "1.0.0+ptx8.0.sm75.rn-exact.nan-ordered.v1248.strict.chain8";
/// The numerics every generated kernel implements (the strict F32 rounding rule).
pub(crate) const NUMERICS: &str = "strict";
/// The only element type the emitter serves.
pub(crate) const DTYPE: &str = "f32";

/// Why an [`Artifact`] does not serve a request, as reported by [`Artifact::check`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Mismatch {
    /// Built by another generator version.
    Generator,
    /// Built for another PTX ISA or `.target`.
    Target,
    /// Does not carry the strict numerics.
    Numerics,
    /// Is not F32.
    Dtype,
    /// Carries another chain (operations, order or operand wiring).
    Chain,
    /// Has another count mode, or another exact element count.
    Count,
    /// Lacks a block or width set that the request's schedules need.
    Modules,
}

impl Mismatch {
    /// A fixed description of the mismatch; it is also the `Display` text.
    #[inline]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Generator => "the artifact was produced by another generator version",
            Self::Target => "the artifact targets another PTX ISA or architecture",
            Self::Numerics => "the artifact does not carry the strict numerics",
            Self::Dtype => "the artifact is not F32",
            Self::Chain => "the artifact carries another operation chain",
            Self::Count => "the artifact has another count mode or extent",
            Self::Modules => "the artifact lacks a block or width set the schedules need",
        }
    }
}

impl std::fmt::Display for Mismatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.reason())
    }
}

impl std::error::Error for Mismatch {}

/// One PTX module of an artifact: a block and the vector widths it carries.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ArtifactModule {
    block: u32,
    widths: Box<[u32]>,
    ptx: String,
}

impl ArtifactModule {
    /// Threads per block the module is emitted for.
    #[inline]
    pub const fn block(&self) -> u32 {
        self.block
    }

    /// Vector widths with an entry, ascending; the scalar width is always present.
    #[inline]
    pub fn widths(&self) -> &[u32] {
        &self.widths
    }

    /// The module's PTX text.
    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }
}

/// The manifest and PTX of one fused chain, produced by [`Artifact::build`] or read back by
/// [`Artifact::parse`].
///
/// Both constructors guarantee that every module is exactly what the emitter produces for the
/// chain.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Artifact {
    generator: String,
    target: String,
    isa: (u32, u32),
    numerics: String,
    dtype: String,
    nodes: Box<[FusedNode]>,
    count: Count,
    modules: Box<[ArtifactModule]>,
}

impl Artifact {
    /// Emits the PTX for the chain `nodes` in the given count mode. There is one module per
    /// distinct block of the schedules `options` offers (only the default schedule's block when
    /// candidates are off), which are the modules the runtime path would load.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`] if `options` has a block or width outside the allowed set, or
    /// [`FusedSpec::try_new`] rejects the chain or count.
    pub fn build(
        nodes: &[FusedNode],
        options: FusedOptions,
        count: Count,
    ) -> Result<Self, TensorError> {
        if !options.valid() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "fused block is 128/256/512/1024 and width 1/2/4/8",
            ));
        }

        let geometries = schedule::schedules((options.block, options.width), options.candidates);
        let modules = schedule::modules(&geometries)
            .into_iter()
            .map(|(block, widths)| {
                let spec = FusedSpec::try_new(nodes, (block, &widths), count)?;
                Ok(ArtifactModule {
                    block,
                    widths: widths.into_boxed_slice(),
                    ptx: ptx::emit(&spec),
                })
            })
            .collect::<Result<Box<[_]>, TensorError>>()?;

        Ok(Self {
            generator: GENERATOR_VERSION.to_owned(),
            target: ptx::PTX_TARGET.to_owned(),
            isa: ptx::PTX_ISA,
            numerics: NUMERICS.to_owned(),
            dtype: DTYPE.to_owned(),
            nodes: nodes.into(),
            count,
            modules,
        })
    }

    /// The generator version that produced the artifact.
    #[inline]
    pub fn generator(&self) -> &str {
        &self.generator
    }

    /// The PTX `.target` of every module.
    #[inline]
    pub fn target(&self) -> &str {
        &self.target
    }

    /// The PTX ISA version of every module.
    #[inline]
    pub const fn isa(&self) -> (u32, u32) {
        self.isa
    }

    /// The chain of operations the artifact computes, in execution order.
    #[inline]
    pub fn nodes(&self) -> &[FusedNode] {
        &self.nodes
    }

    /// How the element count reaches the kernels.
    #[inline]
    pub const fn count(&self) -> Count {
        self.count
    }

    /// The modules, one per distinct block the artifact carries.
    #[inline]
    pub fn modules(&self) -> &[ArtifactModule] {
        &self.modules
    }

    /// Checks whether the artifact serves a request for the chain `nodes` in `count` mode whose
    /// schedules are the `(block, width)` pairs in `geometries`.
    ///
    /// # Errors
    /// The first [`Mismatch`], checked in the order generator, target, numerics, dtype, chain,
    /// count, modules.
    pub fn check(
        &self,
        (nodes, count): (&[FusedNode], Count),
        geometries: &[(u32, u32)],
    ) -> Result<(), Mismatch> {
        if self.generator != GENERATOR_VERSION {
            return Err(Mismatch::Generator);
        }
        if self.target != ptx::PTX_TARGET || self.isa != ptx::PTX_ISA {
            return Err(Mismatch::Target);
        }
        if self.numerics != NUMERICS {
            return Err(Mismatch::Numerics);
        }
        if self.dtype != DTYPE {
            return Err(Mismatch::Dtype);
        }
        if *self.nodes != *nodes {
            return Err(Mismatch::Chain);
        }
        if self.count != count {
            return Err(Mismatch::Count);
        }

        let carried = schedule::modules(geometries)
            .iter()
            .all(|(block, widths)| self.ptx_for(*block, widths).is_some());
        if carried {
            Ok(())
        } else {
            Err(Mismatch::Modules)
        }
    }

    /// The module text for exactly `block` and `widths`, if the artifact carries it.
    pub(crate) fn ptx_for(&self, block: u32, widths: &[u32]) -> Option<&str> {
        self.modules
            .iter()
            .find(|module| module.block == block && *module.widths == *widths)
            .map(ArtifactModule::ptx)
    }
}

#[cfg(test)]
pub(crate) mod tests;
