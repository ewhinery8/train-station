//! Completion and last-access ownership for asynchronous device work.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, OnceLock};

use crate::error::{ErrorKind, TensorError};
use crate::runtime::{DeviceInstance, Runtime};

mod pressure;
mod waiting;

/// Identifies a stream of one registered device.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct StreamId {
    device: DeviceInstance,
    index: u64,
}

impl StreamId {
    /// Stream `index` of `device`.
    #[inline]
    pub const fn new(device: DeviceInstance, index: u64) -> Self {
        Self { device, index }
    }

    /// The device the stream belongs to.
    #[inline]
    pub const fn device(self) -> DeviceInstance {
        self.device
    }

    /// Index of the stream within its device.
    #[inline]
    pub const fn index(self) -> u64 {
        self.index
    }
}

/// Identifies the event that marks the last access of a submission, on one stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct EventId {
    stream: StreamId,
    index: u64,
}

impl EventId {
    /// Event `index` on `stream`.
    #[inline]
    pub const fn new(stream: StreamId, index: u64) -> Self {
        Self { stream, index }
    }

    /// Stream the event was recorded on.
    #[inline]
    pub const fn stream(self) -> StreamId {
        self.stream
    }

    /// Index of the event within its stream.
    #[inline]
    pub const fn index(self) -> u64 {
        self.index
    }
}

/// A provider's completion primitive covering every access of a submission.
///
/// # Safety
///
/// - `wait` must never unwind. Whether it succeeds or fails, it establishes that no submitted
///   access can occur again; on device loss it must drain or revoke access.
/// - `is_complete` returning `true` establishes the same last-access fact.
/// - Calls may come from any thread.
/// - Output readiness alone is not sufficient.
pub unsafe trait Completion: Send + Sync + 'static {
    /// Blocks until every submitted access has ended.
    ///
    /// # Errors
    ///
    /// The device failure, or loss, that ended the work.
    fn wait(&self) -> Result<(), TensorError>;
    /// Whether every submitted access has ended; never blocks.
    fn is_complete(&self) -> bool;
}

/// Owners of everything a submission's accesses depend on: allocations, code, contexts,
/// frames and predecessors.
#[derive(Default)]
pub struct SubmissionResources(Vec<Box<dyn Any + Send + Sync>>);

impl SubmissionResources {
    /// Creates an empty resource list.
    #[inline]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Adds an owner to retain until the submission's last access; it must be the real owner,
    /// not a marker.
    pub fn retain(&mut self, resource: impl Any + Send + Sync) {
        self.0.push(Box::new(resource));
    }
}

/// Handle to in-flight device work and the resources it uses.
///
/// Handles are cheap to clone. The last handle to drop waits for completion before releasing
/// any resource.
#[derive(Clone)]
pub struct Submission {
    inner: Option<Arc<Flight>>,
}

struct Flight {
    event: EventId,
    completion: Box<dyn Completion>,
    verdict: OnceLock<Result<(), TensorError>>,
    poisoned: AtomicBool,
    resources: AtomicPtr<Box<dyn Any + Send + Sync>>,
    resource_length: usize,
    resource_capacity: usize,
}

impl Submission {
    #[inline]
    fn flight(&self) -> &Flight {
        self.inner.as_deref().expect("live submission")
    }

    /// Creates a submission from a provider's last-access event, its completion and the
    /// resources the work uses.
    ///
    /// # Safety
    ///
    /// - `resources` must cover every outstanding read and write, the code and the context,
    ///   without an ownership cycle. The one exception is still-live scoped bindings that a
    ///   kernel outcome hands to the core, which attaches their allocation owners before
    ///   waiting; every other use must already be owned here.
    /// - Success must initialize all declared logical outputs.
    /// - A partial launch failure must be reported by `completion.wait`, never returned before
    ///   retirement ownership exists.
    /// - `event` must identify this completion.
    pub unsafe fn new(
        event: EventId,
        completion: impl Completion,
        resources: SubmissionResources,
    ) -> Self {
        let mut resources = ManuallyDrop::new(resources.0);
        let resource_length = resources.len();
        let resource_capacity = resources.capacity();

        let pointer = if resource_capacity == 0 {
            ptr::null_mut()
        } else {
            resources.as_mut_ptr()
        };

        Self {
            inner: Some(Arc::new(Flight {
                event,
                completion: Box::new(completion),
                verdict: OnceLock::new(),
                poisoned: AtomicBool::new(false),
                resources: AtomicPtr::new(pointer),
                resource_length,
                resource_capacity,
            })),
        }
    }

    /// The event that marks the last access of this submission.
    #[inline]
    pub fn event(&self) -> EventId {
        self.flight().event
    }

    /// Waits for the last access to end.
    ///
    /// Every call returns the same outcome.
    ///
    /// # Errors
    ///
    /// The failure reported by the completion, or [`ErrorKind::Execution`] if the submission
    /// was observed reentrantly from within its own completion.
    pub fn wait(&self) -> Result<(), TensorError> {
        let flight = self.flight();
        let result = flight
            .verdict
            .get_or_init(|| waiting::complete(flight))
            .clone();
        flight.release_resources();

        if flight.poisoned.load(Ordering::Acquire) {
            Err(TensorError::new(
                ErrorKind::Execution,
                "reentrant submission observation",
            ))
        } else {
            result
        }
    }

    #[inline]
    pub(crate) fn waiting_here(&self) -> bool {
        waiting::contains(self.flight())
    }

    /// Invalidates publication without claiming that outstanding accesses ended.
    pub(crate) fn poison(&self) {
        self.flight().poisoned.store(true, Ordering::Release);
    }

    /// Whether the last access has ended; never blocks.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.flight().verdict.get().is_some() || self.flight().completion.is_complete()
    }

    /// Adds core-owned uses after a kernel returns its completion record.
    pub(crate) fn retaining(self, resources: SubmissionResources) -> Self {
        let event = self.event();

        // SAFETY: the nested submission preserves its event and all existing
        // uses; additional owners cannot shorten any lifetime or form a backlink.
        unsafe { Self::new(event, Prior(self), resources) }
    }
}

// Private completion forwarding keeps provider events separate from resource edges.
struct Prior(Submission);

// SAFETY: delegates both last-access facts to the retained submission.
unsafe impl Completion for Prior {
    fn wait(&self) -> Result<(), TensorError> {
        self.0.wait()
    }

    fn is_complete(&self) -> bool {
        self.0.is_complete()
    }
}

impl Flight {
    fn release_resources(&self) {
        let resources = self.resources.swap(ptr::null_mut(), Ordering::AcqRel);
        if !resources.is_null() {
            // SAFETY: terminal wait precedes this call. The atomic swap grants
            // exactly one caller ownership of the original Vec allocation; its
            // immutable length/capacity match the ManuallyDrop constructor facts.
            unsafe {
                drop(Vec::from_raw_parts(
                    resources,
                    self.resource_length,
                    self.resource_capacity,
                ));
            }
        }
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        let _ = self.verdict.get_or_init(|| waiting::complete(self));
        self.release_resources();
    }
}

impl fmt::Debug for Submission {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Submission")
            .field("event", &self.event())
            .finish_non_exhaustive()
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Submission>();
const _: () = assert_send_sync::<SubmissionResources>();
const _: () = assert_send_sync::<EventId>();
const _: () = assert_send_sync::<StreamId>();

// Only a pointer to the current stack frame lives in TLS. The temporary worklist
// owns queued flights on its heap and disappears before the outer drop returns.
type Pending = RefCell<Vec<Arc<Flight>>>;
thread_local! {
    static RETIREMENTS: Cell<*const Pending> = const { Cell::new(ptr::null()) };
}

struct DrainGuard<'a>(&'a Cell<*const Pending>);
impl Drop for DrainGuard<'_> {
    fn drop(&mut self) {
        self.0.set(ptr::null());
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        let Some(flight) = self.inner.take() else {
            return;
        };

        RETIREMENTS.with(|current| {
            if current.get().is_null() {
                drain(current, flight);
            } else {
                // SAFETY: this thread's root drain keeps the stack-owned RefCell
                // alive and unmoved, restores the pointer before destruction, and
                // releases every borrow before a completion/destructor callback.
                unsafe {
                    (&*current.get()).borrow_mut().push(flight);
                }
            }
        });
    }
}

#[inline(never)]
fn drain(current: &Cell<*const Pending>, first: Arc<Flight>) {
    let pending = RefCell::new(Vec::new());
    let _guard = DrainGuard(current);
    current.set(&pending);

    let mut next = Some(first);
    loop {
        let flight = next.take().or_else(|| pending.borrow_mut().pop());
        let Some(flight) = flight else {
            break;
        };

        // Flight waits before releasing resources. Reentrant submission drops,
        // including those inside frames/backings, append instead of recursing.
        drop(flight);
    }
}

/// One reserved owner-local device launch slot, including reentrant launches.
pub(crate) struct SubmissionPermit<'a> {
    runtime: &'a Runtime,
    reserved: bool,
}

impl SubmissionPermit<'_> {
    pub(crate) fn publish(mut self, submission: Submission) {
        let inner = &self.runtime.inner;
        inner
            .submission_launches
            .set(inner.submission_launches.get() - 1);
        self.reserved = false;
        inner.submissions.borrow_mut().push_back(submission);
    }
}

impl Drop for SubmissionPermit<'_> {
    fn drop(&mut self) {
        if self.reserved {
            let launches = &self.runtime.inner.submission_launches;
            launches.set(launches.get() - 1);
        }
    }
}

impl Runtime {
    /// Reserves before extension callbacks; queued plus active launches never
    /// exceed64. Callbacks and terminal drains run without owner-cell borrows.
    pub(crate) fn admit_submission(&self) -> Result<SubmissionPermit<'_>, TensorError> {
        loop {
            let next = {
                let mut queue = self.inner.submissions.borrow_mut();

                if queue.len() + self.inner.submission_launches.get() < 64 {
                    self.inner
                        .submission_launches
                        .set(self.inner.submission_launches.get() + 1);
                    return Ok(SubmissionPermit {
                        runtime: self,
                        reserved: true,
                    });
                }

                let next = queue.pop_front();
                if next.is_some() {
                    self.inner
                        .submission_launches
                        .set(self.inner.submission_launches.get() + 1);
                }

                next
            };

            let Some(next) = next else {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "reentrant device launch capacity exhausted",
                ));
            };

            // Retirement is not observation of unrelated work. Its own Value
            // and dependent completions preserve this job's terminal verdict.
            let draining = SubmissionPermit {
                runtime: self,
                reserved: true,
            };

            if next.waiting_here() {
                drop(draining);
                self.inner.submissions.borrow_mut().push_front(next);
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "device admission would wait on its current completion",
                ));
            }

            let _ = next.wait();
            drop(draining);
        }
    }
}

#[cfg(test)]
mod tests;
