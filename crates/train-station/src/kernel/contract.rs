//! The kernel authoring contract: the `Kernel` trait, its signature, domain, and outcome.

use crate::error::TensorError;
use crate::kernel::{ConfigurationQuery, ConfigurationSet, KernelCall, TileImplementation};
use crate::layout::Layout;
use crate::operation::{Numerics, TensorSpec};
#[cfg(doc)]
use crate::runtime::TeamGrant;

/// Ordinary fallback priority. Higher values win at lookup.
pub const DEFAULT_KERNEL_PRIORITY: i32 = 0;

/// Input domain a kernel serves, used to keep calls on real floating inputs from walking
/// kernels that can never admit them.
///
/// The domain is a candidate-list hint, not an eligibility rule: [`Kernel::supports`] still
/// decides every call, and a kernel's domain never widens what it supports.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub enum KernelDomain {
    /// Offered to every call (default).
    #[default]
    Any,
    /// Admits only integer-class inputs. Selection skips it when the first input is `F32` or
    /// `F64`, so those calls pay for no integer candidate.
    Integral,
    /// Admits only complex inputs. Real floating calls skip this candidate band.
    Complex,
}

/// Completed work or owned asynchronous last-access retirement.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum KernelOutcome {
    /// Every input access and output write has completed synchronously.
    Ready,
    /// Owned pending work that retires every access before output publication.
    Submitted(crate::runtime::Submission),
}

impl KernelOutcome {
    /// Completes every outstanding access before the caller publishes outputs.
    ///
    /// # Errors
    ///
    /// Returns the failure of the submitted work, if any. [`Self::Ready`] never fails.
    pub fn wait(self) -> Result<(), TensorError> {
        match self {
            Self::Ready => Ok(()),
            Self::Submitted(submission) => submission.wait(),
        }
    }
}

/// Complete metadata signature offered to kernel selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelSignature<'a> {
    /// Input dtype, device and layout metadata in operation order.
    pub inputs: &'a [TensorSpec<&'a Layout>],
    /// Inferred output dtype, device and layout metadata in operation order.
    pub outputs: &'a [TensorSpec<&'a Layout>],
    /// Numerical permissions captured for this invocation.
    pub numerics: Numerics,
}

/// Typed implementation for a supported operation/dtype/device/layout domain.
///
/// # Where [`Self::run`] executes
///
/// Kernel selection, configuration binding, path recording, and Ready
/// publication stay on the Runtime owner. Only audited numeric work moves.
///
/// - **Multi-worker schedule:** [`Self::run`] runs on the owner with a live
///   [`KernelCall::grant`]. Partition numeric work with
///   [`KernelCall::run_ranked`]. Rank callbacks may use the bound input/output
///   pointers and immutable schedule facts; they must not touch owner-local
///   `Rc`, `Cell`, `Runtime`, `Tensor`, or grant Cells.
/// - **One-worker occupied (restricted/Required pin):** dispatch transfers a
///   [`ScopedNumeric`](crate::runtime::ScopedNumeric) job; [`Self::run`] executes on that
///   worker. [`KernelCall::grant`] is `None` because [`TeamGrant`] is not
///   transferable. [`KernelCall::configuration`], client, and executor remain
///   set. Write outputs here; do not capture owner handles into the job.
/// - **One-worker unrestricted:** [`Self::run`] stays on the owner with a
///   serial grant attached. Inline numeric loops are correct.
///
/// # Safety
///
/// Implementors promise:
///
/// - `supports` admits only calls whose attributes, full input/output signature,
///   and captured [`KernelSignature::numerics`] this kernel implements.
///   Unsupported calls must not reach raw loops. [`Self::REQUIRED_NUMERICS`]
///   must not exceed a strict policy; Force selection refuses a specialist
///   whose required permissions the frozen [`Numerics`] does not contain.
/// - Fresh output writes are exclusive; declared aliases are read-only. The
///   kernel never writes inputs or storage outside fresh [`KernelCall`] outputs.
/// - On `Ok(`[KernelOutcome::Ready]`)`, every output logical element is a valid
///   initialized encoding of the declared dtype. Empty layouts write nothing
///   and do not inspect nonexistent content elements (no unconditional prescan).
/// - The kernel never reads uninitialized output bytes. Input reads touch only
///   initialized scalar bytes reached by the layout; holes and padding are not
///   implicitly initialized by allocation capacity or layout bounds.
/// - Bounds, alias, effect, and content-failure promises declared on the
///   operation and honored by this implementation hold for the call. A content
///   failure writes only unpublished output and returns
///   [`ErrorKind::Execution`](crate::ErrorKind::Execution), or
///   [`ErrorKind::Index`](crate::ErrorKind::Index) when a tensor-valued index is out of range.
/// - Addresses are opaque on foreign devices; host loads require host memory.
///   A Submitted outcome transfers last-access retirement to the crate, which attaches
///   the low-level input/output owners before observing completion. Provider
///   scratch, code outside the catalog, and context owners belong in its resources.
/// - Input/output bindings are scoped borrows, including private frame regions.
///   Ready kernels never retain their addresses; all CPU readers/writers join
///   before returning or unwinding. Capacity does not initialize vector padding.
///   Output readiness or cancellation does not end a remaining reader's borrow.
///   Partial launch failure must drain every started CPU job before unwinding.
/// - Policy is consumed from the captured [`KernelCall::numerics`]; do not
///   recheck it per element.
/// - If `run` unwinds or returns `Err`, it has not published partial outputs as
///   initialized. The caller marks outputs failed and releases unpublished storage.
///
/// Safe composition uses checked operations. Arbitrary purity, totality, and
/// alias assertions are this trusted extension boundary; catalog freeze does
/// not prove them. A kernel cannot upgrade [`FailureBehavior`](crate::operation::FailureBehavior).
pub unsafe trait Kernel: Send + Sync + 'static {
    /// Must match the registered operation's attribute type.
    type Attributes: Send + Sync + 'static;
    /// Restricts every input and output to [`CPU_DEVICE`](crate::runtime::CPU_DEVICE) before
    /// invoking eligibility callbacks. CPU kernels keep this default, including
    /// kernels installed by downstream providers.
    ///
    /// Device or transfer kernels set this to `false` and check their complete
    /// device/context signature in [`Self::supports`]. This opt-out never makes
    /// foreign addresses valid for host loads.
    const CPU_ONLY: bool = true;
    /// Permissions this implementation requires. Default is strict: eligible
    /// under any captured policy. Specialists that reassociate or contract
    /// override this; Force/Automatic refuse them when the frozen policy is
    /// stricter.
    const REQUIRED_NUMERICS: Numerics = Numerics::STRICT;
    /// Accepts pending device inputs through `KernelCall::dependencies`.
    /// Every dependency must succeed before any input access. Submitted results
    /// retain them, propagate failure, and drain every access on partial launch.
    /// Ready/Err/unwind must finish all started accesses before returning.
    const ACCEPTS_DEPENDENCIES: bool = false;
    /// Candidate-list partition. Selection offers the integral and complex bands only
    /// when the first input is not a real floating dtype; [`Self::supports`] must still
    /// reject every call this kernel does not implement.
    const DOMAIN: KernelDomain = KernelDomain::Any;
    /// Optional pure block body; absence preserves ordinary whole-operation execution.
    ///
    /// An override is this kernel's packed F32 fusion body. `supports` admits only
    /// that domain: contiguous equal shapes and aligned F32 on the CPU. Kernels
    /// whose formula depends on attributes read the snapshot in `run` and apply
    /// the same roundings as [`Self::run`]. A pair tile exists only for a
    /// content-total kernel: it applies the first snapshot, then the second,
    /// one rounding each, with no store between them. Half, F64, strided and
    /// other calls decline the tile and keep this kernel's ordinary body.
    const TILE: Option<TileImplementation<Self::Attributes>> = None;
    /// Whether this kernel implements the call described by `signature`.
    fn supports(&self, attributes: &Self::Attributes, signature: KernelSignature<'_>) -> bool;
    /// Bounded complete schedules. Empty means one opaque serial candidate.
    fn configurations(
        &self,
        attributes: &Self::Attributes,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let _ = (attributes, query);
        ConfigurationSet::EMPTY
    }

    /// Executes the call and reports how it completed.
    ///
    /// # Errors
    ///
    /// Any [`TensorError`]. A content failure uses
    /// [`ErrorKind::Execution`](crate::ErrorKind::Execution), or
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an out-of-range tensor-valued index.
    fn run(
        &self,
        attributes: &Self::Attributes,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError>;
}
