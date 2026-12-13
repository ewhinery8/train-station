//! Context/module ownership and per-invocation last-access retirement.
use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::cuda::ffi::{self, check};
use crate::kernel::KernelOutcome;
use crate::runtime::{
    Completion, DeviceIdentity, EventId, MemoryDomain, StreamId, Submission, SubmissionResources,
};
use crate::{DeviceInstance, TensorError};

mod compiler;
mod current;
mod identity;

use current::Current;

/// Authored module entry point; each caller supplies its matching native ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum KernelEntry {
    Add,
    Matmul,
    Fill,
    AddVector,
    Mul,
    MulVector,
}

/// NVRTC symbol of each `KernelEntry`, indexed by its discriminant.
const KERNEL_NAMES: [&CStr; 6] = [
    c"add",
    c"matmul",
    c"fill",
    c"add_vector",
    c"mul",
    c"mul_vector",
];
const _: () = assert!(KernelEntry::MulVector as usize + 1 == KERNEL_NAMES.len());

#[derive(Debug)]
pub(crate) struct Context {
    pub(crate) identity: DeviceIdentity,
    pub(crate) label: String,
    pub(crate) ordinal: i32,
    raw: usize,
    module: usize,
    stream: usize,
    probe: Option<Arc<crate::cuda::CudaProbe>>,
    pub(crate) functions: [usize; KERNEL_NAMES.len()],
    /// Address-bound graph instances of generated kernels, owned by this context.
    pub(crate) graphs: crate::cuda::fused::GraphPool,
    pub(crate) release_diagnostics: crate::cuda::release::ReleaseDiagnostics,
    // One retained Arc per failed context, independent of diagnostic saturation.
    quarantined: AtomicBool,
    #[cfg(test)]
    pub(crate) free_calls: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) releases: std::sync::atomic::AtomicUsize,
}

impl Context {
    pub(crate) fn new(ordinal: i32, label: impl Into<String>) -> Result<Arc<Self>, TensorError> {
        Self::new_with_probe(ordinal, label, None)
    }

    pub(crate) fn new_with_probe(
        ordinal: i32,
        label: impl Into<String>,
        probe: Option<Arc<crate::cuda::CudaProbe>>,
    ) -> Result<Arc<Self>, TensorError> {
        let label = label.into();

        if ordinal < 0 || label.is_empty() {
            return Err(crate::cuda::error(
                "CUDA requires a nonnegative ordinal and nonempty context name",
            ));
        }

        let instance = identity::next_instance()?;
        ffi::load()?;

        // SAFETY: all output pointers name initialized native ABI slots; context
        // creation is immediately owned and restored before returning to caller.
        unsafe {
            check(ffi::cuInit(0), "initialize")?;

            let mut driver = 0;
            check(ffi::cuDriverGetVersion(&mut driver), "driver version")?;

            let (mut major, mut minor) = (0, 0);
            check(ffi::nvrtcVersion(&mut major, &mut minor), "NVRTC version")?;

            if driver < 13000 || major != 13 {
                return Err(crate::cuda::error(
                    "CUDA provider requires driver 13+ and NVRTC 13.x",
                ));
            }

            let mut device = 0;
            check(ffi::cuDeviceGet(&mut device, ordinal), "get device")?;

            let mut raw = std::ptr::null_mut();
            check(ffi::cuCtxCreate_v2(&mut raw, 0, device), "create context")?;

            let mut context = Self {
                identity: DeviceIdentity::new("cuda", "1.0.0", "cuda")
                    .with_memory_domain(MemoryDomain::Device)
                    .with_context_instance(instance),
                label,
                ordinal,
                raw: raw as usize,
                module: 0,
                stream: 0,
                probe,
                functions: [0; KERNEL_NAMES.len()],
                graphs: crate::cuda::fused::GraphPool::new(),
                release_diagnostics: crate::cuda::release::ReleaseDiagnostics::new(),
                quarantined: AtomicBool::new(false),
                #[cfg(test)]
                free_calls: std::sync::atomic::AtomicUsize::new(0),
                #[cfg(test)]
                releases: std::sync::atomic::AtomicUsize::new(0),
            };

            let mut popped = std::ptr::null_mut();
            if ffi::cuCtxPopCurrent_v2(&mut popped) != 0 {
                // As for Current::drop, a failed restore cannot safely return
                // with this provider's context left current on the caller.
                std::process::abort();
            }

            {
                let _current = context.enter()?;
                let image = compiler::compile()?;

                let mut module = std::ptr::null_mut();
                check(
                    ffi::cuModuleLoadData(&mut module, image.as_ptr().cast()),
                    "load PTX module",
                )?;
                context.module = module as usize;

                for (index, name) in KERNEL_NAMES.into_iter().enumerate() {
                    let mut function = std::ptr::null_mut();
                    check(
                        ffi::cuModuleGetFunction(&mut function, module, name.as_ptr()),
                        "resolve kernel",
                    )?;
                    context.functions[index] = function as usize;
                }

                let mut stream = std::ptr::null_mut();
                check(ffi::cuStreamCreate(&mut stream, 1), "create context stream")?;
                context.stream = stream as usize;
            }

            Ok(Arc::new(context))
        }
    }

    #[cfg(test)]
    pub(crate) const fn stream_handle(&self) -> ffi::Handle {
        self.stream as ffi::Handle
    }

    pub(crate) fn enter(&self) -> Result<Current, TensorError> {
        Current::enter(self.raw as ffi::Handle)
    }

    pub(crate) fn enter_release(&self) -> Result<Current, i32> {
        #[cfg(test)]
        {
            let status = RELEASE_CONTEXT_FAILURE.with(std::cell::Cell::take);
            if status != 0 {
                return Err(status);
            }
        }

        Current::try_enter(self.raw())
    }

    pub(crate) fn quarantine(self: &Arc<Self>, failure: crate::cuda::ReleaseFailure) {
        if !self.quarantined.swap(true, Ordering::Relaxed) {
            // One permanent context owner; never drop it or retry an ambiguous
            // free, even after the bounded diagnostic slots are exhausted.
            std::mem::forget(Arc::clone(self));
        }

        self.release_diagnostics.report(failure);
    }

    fn record_host_wait(&self) {
        if let Some(probe) = &self.probe {
            probe.record_host_wait();
        }
    }

    #[inline]
    pub(crate) const fn raw(&self) -> ffi::Handle {
        self.raw as ffi::Handle
    }

    pub(crate) fn launch(self: &Arc<Self>, device: DeviceInstance) -> Result<Flight, TensorError> {
        self.launch_with(device, None)
    }

    /// As [`Self::launch`], with CUDA event timing for evidence: the completion event keeps
    /// timing enabled and a start event is recorded now, so the elapsed device time of
    /// everything enqueued before the flight submits reaches `probe` when the flight is
    /// observed. Only generated launches ask for this, and only when the option is on.
    pub(crate) fn launch_timed(
        self: &Arc<Self>,
        device: DeviceInstance,
        probe: &Arc<crate::cuda::FusedProbe>,
    ) -> Result<Flight, TensorError> {
        self.launch_with(device, Some(probe))
    }

    fn launch_with(
        self: &Arc<Self>,
        device: DeviceInstance,
        timing: Option<&Arc<crate::cuda::FusedProbe>>,
    ) -> Result<Flight, TensorError> {
        let _current = self.enter()?;

        let mut flight = Flight {
            context: Arc::clone(self),
            device,
            event: 0,
            start: 0,
            timing: timing.cloned(),
            recorded: false,
            retired: AtomicBool::new(false),
            #[cfg(test)]
            windowed: AtomicBool::new(false),
            resources: SubmissionResources::new(),
            retiring: SubmissionResources::new(),
        };

        // SAFETY: context is current, output handles are immediately owned by flight.
        unsafe {
            let mut event = std::ptr::null_mut();
            // Blocking sync (1) always; timing data stays on (no DISABLE_TIMING, 2) only
            // for a timed flight.
            check(
                ffi::cuEventCreate(&mut event, if timing.is_some() { 1 } else { 3 }),
                "create blocking completion event",
            )?;
            flight.event = event as usize;

            if timing.is_some() {
                let mut start = std::ptr::null_mut();
                check(ffi::cuEventCreate(&mut start, 0), "create start event")?;
                flight.start = start as usize;
                check(
                    ffi::cuEventRecord(start, flight.stream()),
                    "record start event",
                )?;
            }
        }

        Ok(flight)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: all outstanding accesses retain this owner; final drop has no
        // concurrent module users. Native destruction releases its own context.
        unsafe {
            if let Ok(_current) = self.enter() {
                // Normally empty: every module destroys its instances before unloading.
                self.graphs.destroy_all();
                if self.stream != 0 {
                    let _ = ffi::cuStreamDestroy_v2(self.stream as ffi::Handle);
                }
                if self.module != 0 {
                    let _ = ffi::cuModuleUnload(self.module as ffi::Handle);
                }
            }

            let _ = ffi::cuCtxDestroy_v2(self.raw());
        }
    }
}

// Test-only action run on the owner thread at the start of a completion wait: the pending
// window in which a submission has launched but not retired.
#[cfg(test)]
thread_local! {
    pub(crate) static PENDING: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
    /// Test-only: the next wait on this thread reports a terminal failure after its event
    /// and stream joins, as a lost-device error would.
    pub(crate) static TERMINAL_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    pub(crate) static RELEASE_CONTEXT_FAILURE: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    pub(crate) static RELEASE_FREE_FAILURE: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    pub(crate) static RECORD_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

pub(crate) struct Flight {
    context: Arc<Context>,
    device: DeviceInstance,
    event: usize,
    /// Start event of a timed flight, else zero.
    start: usize,
    timing: Option<Arc<crate::cuda::FusedProbe>>,
    recorded: bool,
    retired: AtomicBool,
    /// Test-only: this flight's wait opens the [`PENDING`] window.
    #[cfg(test)]
    windowed: AtomicBool,
    /// Code and graph instances: they live as long as this completion.
    resources: SubmissionResources,
    /// Data leases: core releases them once its terminal wait establishes last access, even
    /// while a token or provider flight stays alive. Until `submit` hands them over, a failed
    /// launch drains the stream before they drop with this flight.
    retiring: SubmissionResources,
}

impl Flight {
    /// Reads the device time between the start and completion events into the probe. Both
    /// events are complete here (the wait just returned), the precondition of
    /// `cuEventElapsedTime`; a driver refusal is counted, never an error of the work.
    fn read_elapsed(&self) {
        let Some(probe) = &self.timing else { return };

        let mut milliseconds = 0f32;
        // SAFETY: the retained context is current in the caller; both events are live,
        // recorded on the context stream and complete.
        let status = unsafe {
            ffi::cuEventElapsedTime(
                &mut milliseconds,
                self.start as ffi::Handle,
                self.event as ffi::Handle,
            )
        };
        probe.record_elapsed(status == 0, f64::from(milliseconds) * 1e6);
    }

    /// Makes the wait on this flight run the [`PENDING`] action before it blocks.
    #[cfg(test)]
    pub(crate) fn open_window_on_wait(&self) {
        self.windowed.store(true, Ordering::SeqCst);
    }

    #[inline]
    pub(crate) fn stream(&self) -> ffi::Handle {
        self.context.stream as ffi::Handle
    }

    pub(crate) fn retain(&mut self, resource: impl std::any::Any + Send + Sync) {
        self.resources.retain(resource);
    }

    /// Retains a data lease that retires at the submission's terminal wait.
    pub(crate) fn retire(&mut self, lease: impl std::any::Any + Send + Sync) {
        self.retiring.retain(lease);
    }

    pub(crate) fn submit(mut self) -> Result<KernelOutcome, TensorError> {
        let _current = self.context.enter()?;

        #[cfg(test)]
        if RECORD_FAILURE.with(std::cell::Cell::take) {
            return Err(crate::cuda::error("injected event record failure"));
        }

        // SAFETY: event and stream share the retained context; this event follows
        // every invocation access. On record failure Drop drains the live stream.
        check(
            // SAFETY: the retained event and stream belong to the current context.
            unsafe { ffi::cuEventRecord(self.event as ffi::Handle, self.stream()) },
            "record last access",
        )?;
        self.recorded = true;

        let event = EventId::new(
            StreamId::new(self.device, self.context.stream as u64),
            self.event as u64,
        );
        let leases = std::mem::take(&mut self.retiring);

        // SAFETY: this completion owns the stream, module and context; the leases cover
        // every data access and core releases them only after its terminal wait, which
        // this completion's wait makes a last-access fact on success and error. Core adds
        // all scoped operand/output owners before observation. No retained cycle.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(event, self, leases)
        }))
    }

    pub(crate) fn kernel(
        &self,
        (entry, grid, block): (KernelEntry, [u32; 2], [u32; 2]),
        parameters: &mut [*mut c_void],
    ) -> Result<(), TensorError> {
        let function = self.context.functions[entry as usize];
        self.enqueue((function, grid, block), parameters)
    }

    /// Launches `function` of a module the caller keeps alive through this flight.
    pub(crate) fn enqueue(
        &self,
        (function, grid, block): (usize, [u32; 2], [u32; 2]),
        parameters: &mut [*mut c_void],
    ) -> Result<(), TensorError> {
        let _current = self.context.enter()?;
        check(
            // SAFETY: binding proves dimensions, parameter ABI and accessed spans;
            // launch copies parameter values, and flight owns all native code/stream.
            unsafe {
                ffi::cuLaunchKernel(
                    function as ffi::Handle,
                    grid[0],
                    grid[1],
                    1,
                    block[0],
                    block[1],
                    1,
                    0,
                    self.stream(),
                    parameters.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "launch kernel",
        )?;

        if let Some(probe) = &self.context.probe {
            probe.record_launch();
        }

        Ok(())
    }
}
// SAFETY: the recorded event encloses every stream access. Error paths drain the
// stream before returning. If the driver cannot establish retirement, fail-stop
// is required because core releases externally attached operands after return.
unsafe impl Completion for Flight {
    fn wait(&self) -> Result<(), TensorError> {
        #[cfg(test)]
        if let Some(window) = self
            .windowed
            .load(Ordering::SeqCst)
            .then(|| PENDING.with(|slot| slot.borrow_mut().take()))
            .flatten()
        {
            window();
        }

        let _current = match self.context.enter() {
            Ok(current) => current,
            Err(_) => std::process::abort(),
        };
        self.context.record_host_wait();

        // SAFETY: event remains alive and retains its context through this call.
        let result = check(
            unsafe { ffi::cuEventSynchronize(self.event as ffi::Handle) },
            "wait last access",
        );

        #[cfg(test)]
        let result = match result {
            Ok(()) if TERMINAL_FAILURE.with(std::cell::Cell::take) => {
                Err(crate::cuda::error("injected terminal failure"))
            }
            other => other,
        };

        if result.is_err() {
            self.context.record_host_wait();
            // SAFETY: terminal cleanup also joins any partially submitted stream.
            let status = unsafe { ffi::cuStreamSynchronize(self.stream()) };
            if status != 0 {
                std::process::abort();
            }
        }

        let first = !self.retired.swap(true, Ordering::AcqRel);
        if result.is_ok() && first {
            self.read_elapsed();
        }

        result
    }

    fn is_complete(&self) -> bool {
        let Ok(_current) = self.context.enter() else {
            return false;
        };
        // SAFETY: nonblocking query of a live, recorded last-access event.
        unsafe { ffi::cuEventQuery(self.event as ffi::Handle) == 0 }
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        if self.event == 0 {
            return;
        }

        let Ok(_current) = self.context.enter() else {
            std::process::abort();
        };

        // SAFETY: successful observation already proved last access. Otherwise
        // an event fences a recorded invocation, or a stream join drains a
        // partial launch whose event could not be recorded. Fields retain all
        // code/operand owners until after this destructor body returns.
        unsafe {
            if !self.retired.load(Ordering::Acquire) {
                self.context.record_host_wait();
                let status = if self.recorded {
                    ffi::cuEventSynchronize(self.event as ffi::Handle)
                } else {
                    ffi::cuStreamSynchronize(self.stream())
                };
                if status != 0 {
                    std::process::abort();
                }
            }

            let _ = ffi::cuEventDestroy_v2(self.event as ffi::Handle);
            if self.start != 0 {
                let _ = ffi::cuEventDestroy_v2(self.start as ffi::Handle);
            }
        }
    }
}

#[cfg(test)]
mod tests;
