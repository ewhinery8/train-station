//! The build-produced PTX artifact route: the same chain, geometry and emitter as runtime
//! emission, produced ahead of time in pure Rust (a build script may call [`Artifact::build`]
//! with the core crate's `cuda` feature, without a driver or toolkit) and carried to the deployment as a
//! manifest and a PTX file.
//!
//! An artifact is one strict F32 chain in one count mode with one PTX module per distinct
//! block of the schedules [`FusedOptions`] publishes: the bytes of each module are exactly
//! what [`ptx::emit`] returns for the same [`FusedSpec`]. The runtime side
//! (`CudaFusedProvider::with_artifact`) checks the manifest against the request and hands
//! the stored text to the driver; nothing is emitted or compiled at that point.
//!
//! Integrity is a non-cryptographic FNV-1a 128-bit checksum of the manifest body and the
//! PTX bytes. It detects truncation and accidental or careless edits; it is not a signature
//! and does not authenticate the producer. Safe import instead verifies every module's full
//! text against the current emitter for the declared ABI, schedule and strict F32 numerics.
//! This pure-Rust verification emits one module at a time at import, even when runtime
//! emission by the provider is disabled; loading and application do not repeat it.
//! Only a shape-variant (runtime count) artifact can serve every size; an exact-count
//! artifact serves only its own extent.
//! Machine code (cubin) is not part of the route: it needs `ptxas`, and the driver's PTX
//! JIT at load already targets the installed device.
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::ptx::{self, Count, FusedNode, FusedSpec};
use crate::cuda::fused::schedule;
use crate::{ErrorKind, TensorError};

mod text;

/// Emitter, PTX ISA, numerics and entry family. Part of every compile identity and of every
/// artifact manifest: an artifact from another emitter generation never matches.
pub const GENERATOR_VERSION: &str = "1.0.0+ptx8.0.sm75.rn-exact.nan-ordered.v1248.strict.chain8";
/// The numerics every generated kernel implements (core's strict F32 rounding rule).
pub(crate) const NUMERICS: &str = "strict";
/// The only element type the emitter serves.
pub(crate) const DTYPE: &str = "f32";

/// Why an artifact does not serve a request. Every variant is a fixed, specific reason.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Mismatch {
    /// Another emitter generation produced it.
    Generator,
    /// Another PTX ISA or `.target`.
    Target,
    /// Not the strict numerics.
    Numerics,
    /// Not F32.
    Dtype,
    /// Another operation chain (operations, order or operand wiring).
    Chain,
    /// Another count mode, or another exact extent.
    Count,
    /// A block or width set the request's schedules need is not in the artifact.
    Modules,
}

impl Mismatch {
    /// The decline reason core records.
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
    /// Threads per block the module's tail elision and `.maxntid` are fixed for.
    #[inline]
    pub const fn block(&self) -> u32 {
        self.block
    }

    /// Vector widths with an entry, ascending; the scalar width is always present.
    #[inline]
    pub fn widths(&self) -> &[u32] {
        &self.widths
    }

    /// The module text, byte for byte what the emitter returns for its spec.
    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }
}

/// The manifest and PTX of one chain, produced by [`Self::build`] or read back by
/// [`Self::parse`].
/// Both constructors establish that every module is the approved deterministic emission;
/// only bodies matching that emission can be installed through this safe artifact API.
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
    /// Emits every module the runtime path would load for `nodes` under `options` in the
    /// given count mode: one per distinct block of the schedules `options` publishes
    /// (the default only when candidates are off).
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`] for options outside the named block/width set or a chain or
    /// count [`FusedSpec::try_new`] rejects.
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

    /// The emitter generation that produced the artifact.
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

    /// Whether the artifact serves a request for `nodes` in `count` mode whose schedules
    /// are `geometries`, with the specific reason when it does not.
    ///
    /// # Errors
    /// The first [`Mismatch`], checked in the order generator, target, numerics, dtype,
    /// chain, count, modules.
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
