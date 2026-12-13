//! Allocation pressure services terminal copies without replaying a launch.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::kernel::KernelOutcome;
use train_station::memory::{AllocationRequest, MemoryPolicy};
use train_station::runtime::{
    AllocationHandle, Completion, CpuExecutionOptions, CpuThreading, Device, EventId, StreamId,
    Submission, SubmissionResources,
};
use train_station::{BuiltinCpuProvider, DeviceInstance, ErrorKind, Runtime, Tensor, TensorError};

use super::support::{FOREIGN, Fake, State};

thread_local! {
    static CALLBACK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

#[derive(Debug, Default)]
struct Control {
    terminal: AtomicBool,
    failed: bool,
    polls: AtomicUsize,
    waits: AtomicUsize,
}

struct Finished {
    control: Arc<Control>,
    first: bool,
}

// SAFETY: the fake copy finishes synchronously before creating this event.
// Polling may conservatively report incomplete; neither callback accesses data.
unsafe impl Completion for Finished {
    fn wait(&self) -> Result<(), TensorError> {
        if !self.first {
            return Ok(());
        }

        self.control.waits.fetch_add(1, Ordering::SeqCst);
        let callback = CALLBACK.with(|slot| slot.borrow_mut().take());
        if let Some(callback) = callback {
            callback();
        }

        if self.control.failed {
            Err(TensorError::new(
                ErrorKind::Execution,
                "original pressure-copy failure",
            ))
        } else {
            Ok(())
        }
    }

    fn is_complete(&self) -> bool {
        if !self.first {
            return true;
        }

        self.control.polls.fetch_add(1, Ordering::SeqCst);
        self.control.terminal.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct Copies {
    backing: Fake,
    control: Arc<Control>,
}

// SAFETY: allocations and synchronous byte copies delegate to Fake; the returned
// event owns only control state, and core retains every allocation until wait.
unsafe impl Device for Copies {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.backing.allocate(request)
    }

    /// # Safety
    /// Forwards the caller's exclusive output and initialized input spans.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        // SAFETY: forwards the caller's checked spans and allocation lifetimes.
        unsafe { self.backing.copy(destination, source, bytes) }?.wait()?;
        let index = self.backing.0.launches.load(Ordering::SeqCst);
        // SAFETY: the delegated copy is terminal and initialized the output;
        // no data access remains, including on the synthetic failure path.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(destination.device(), 0), index as u64),
                Finished {
                    control: Arc::clone(&self.control),
                    first: index == 1,
                },
                SubmissionResources::new(),
            )
        }))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}

fn runtime(control: &Arc<Control>, budget: usize) -> (Runtime, DeviceInstance, Arc<State>) {
    let state = Arc::new(State::default());

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .memory_policy(MemoryPolicy::bounded(budget, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(
            FOREIGN,
            Copies {
                backing: Fake(Arc::clone(&state)),
                control: Arc::clone(control),
            },
        )
        .unwrap();

    (builder.build().unwrap(), device, state)
}

#[test]
fn terminal_copy_releases_pressure_before_queue_limit() {
    for failed in [false, true] {
        let control = Arc::new(Control {
            failed,
            ..Control::default()
        });

        // One 64-byte host input, pinned staging and device output fit exactly.
        let (runtime, device, state) = runtime(&control, 3 * 64);
        runtime.enter(|| {
            let source = Tensor::from_iter([3.0f32; 16], &[16]).unwrap();
            let first = source.to_device(&device).unwrap();
            drop(first);
            assert_eq!(runtime.memory_stats().backing_charge(), 3 * 64);
            assert_eq!(state.launches.load(Ordering::SeqCst), 1);
            assert_eq!(control.waits.load(Ordering::SeqCst), 0);

            control.terminal.store(true, Ordering::Release);
            let second = source.to_device(&device).unwrap();
            second.eval().unwrap();
            assert_eq!(control.polls.load(Ordering::SeqCst), 1);
            assert_eq!(control.waits.load(Ordering::SeqCst), 1);
            assert_eq!(state.launches.load(Ordering::SeqCst), 2);
            assert_eq!(state.freed.load(Ordering::SeqCst), 3);

            drop((source, second));
            assert_eq!(runtime.memory_stats().backing_charge(), 0);
        });
    }
}

#[test]
fn pending_copy_pressure_does_not_wait_or_launch_again() {
    struct ReleaseReader(Arc<State>);

    impl Drop for ReleaseReader {
        fn drop(&mut self) {
            self.0.release_reader.open();
        }
    }

    let state = Arc::new(State {
        async_first: true,
        ..State::default()
    });

    let (runtime, device) = super::runtime(&state);
    runtime.set_memory_policy(MemoryPolicy::bounded(3 * 64, 0).unwrap());
    let _release = ReleaseReader(Arc::clone(&state));

    runtime.enter(|| {
        let source = Tensor::from_iter([4.0f32; 16], &[16]).unwrap();
        drop(source.to_device(&device).unwrap());
        state.output_ready.wait();

        let charged = runtime.memory_stats();
        let error = source.to_device(&device).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Allocation);
        assert_eq!(runtime.memory_stats(), charged);
        assert!(!state.observation.is_open());
        assert_eq!(state.freed.load(Ordering::SeqCst), 0);
        assert_eq!(state.launches.load(Ordering::SeqCst), 1);

        state.release_reader.open();
        state.retired.wait();
        source.to_device(&device).unwrap().eval().unwrap();
        assert!(state.observation.is_open());
        assert_eq!(state.launches.load(Ordering::SeqCst), 2);
    });
}

#[test]
fn terminal_copy_pressure_preserves_the_original_failure() {
    let control = Arc::new(Control {
        failed: true,
        ..Control::default()
    });

    // Keep the failed output alive: only its staging can be reclaimed.
    let (runtime, device, state) = runtime(&control, 4 * 64);
    runtime.enter(|| {
        let source = Tensor::from_iter([5.0f32; 16], &[16]).unwrap();
        let first = source.to_device(&device).unwrap();
        let alias = first.reshape(&[1, 16]).unwrap();

        control.terminal.store(true, Ordering::Release);
        let second = source.to_device(&device).unwrap();
        assert_eq!(control.waits.load(Ordering::SeqCst), 1);
        second.eval().unwrap();

        for value in [&first, &alias, &first] {
            let error = value.eval().err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Execution);
            assert_eq!(error.message(), "original pressure-copy failure");
        }

        assert_eq!(control.waits.load(Ordering::SeqCst), 1);
        assert_eq!(state.launches.load(Ordering::SeqCst), 2);
    });
}

#[test]
fn terminal_copy_pressure_allows_reentrant_allocation() {
    let control = Arc::new(Control::default());
    let (runtime, device, state) = runtime(&control, 3 * 64);
    runtime.enter(|| {
        let source = Tensor::from_iter([6.0f32; 16], &[16]).unwrap();
        drop(source.to_device(&device).unwrap());
        let reentrant_source = source.clone();
        let callbacks = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&callbacks);

        CALLBACK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                // The detached first copy still owns staging and output here.
                let error = reentrant_source.to_device(&device).err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Allocation);
                observed.fetch_add(1, Ordering::SeqCst);
            }));
        });

        control.terminal.store(true, Ordering::Release);
        source.to_device(&device).unwrap().eval().unwrap();

        assert_eq!(callbacks.load(Ordering::SeqCst), 1);
        assert_eq!(control.waits.load(Ordering::SeqCst), 1);
        assert_eq!(state.launches.load(Ordering::SeqCst), 2);
        assert!(CALLBACK.with(|slot| slot.borrow().is_none()));
    });
}
