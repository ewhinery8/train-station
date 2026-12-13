//! Release failures skip the OS call, so only these injected extents may be retried.

use std::cell::{Cell, RefCell};
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::DeviceInstance;
use crate::memory::{
    AllocationRequest, MemoryPolicy, Pool,
    vm::release::{ReleaseFailure, release_extent},
    vm::{HostAllocator, HostAllocatorKind, Mapping, observe_release},
};
use crate::runtime::MemoryKind;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ReleaseEvent {
    base: *mut u8,
    bytes: usize,
    result: Result<(), ReleaseFailure>,
    physical_call: bool,
}

thread_local! {
    static INJECTION: Cell<Option<(usize, Result<(), i32>)>> = const { Cell::new(None) };
    static EVENTS: RefCell<Option<Vec<ReleaseEvent>>> = const { RefCell::new(None) };
}

pub(in super::super) fn injected_release(
    base: *mut u8,
    bytes: usize,
) -> Option<Result<(), ReleaseFailure>> {
    if FAIL_SECOND.with(Cell::get)
        && EVENTS.with(|events| events.borrow().as_ref().unwrap().len() == 1)
    {
        FAIL_SECOND.with(|fail| fail.set(false));
        INJECTION.with(|injection| injection.set(Some((base.addr(), Err(1234)))));
    }

    let (address, result) = INJECTION.with(Cell::get)?;
    if address != base.addr() {
        return None;
    }

    INJECTION.with(|injection| injection.set(None));
    let result =
        result.map_err(|code| ReleaseFailure::new(base, bytes, io::Error::from_raw_os_error(code)));
    record(ReleaseEvent {
        base,
        bytes,
        result,
        physical_call: false,
    });
    Some(result)
}

pub(in super::super) fn record_release(
    base: *mut u8,
    bytes: usize,
    result: Result<(), ReleaseFailure>,
) {
    record(ReleaseEvent {
        base,
        bytes,
        result,
        physical_call: true,
    });
}

fn record(event: ReleaseEvent) {
    EVENTS.with(|events| {
        if let Some(events) = &mut *events.borrow_mut() {
            events.push(event);
        }
    });
}

#[derive(Debug)]
struct Trace;

impl Trace {
    fn new() -> Self {
        EVENTS.with(|events| *events.borrow_mut() = Some(Vec::new()));
        Self
    }

    fn events(&self) -> Vec<ReleaseEvent> {
        EVENTS.with(|events| events.borrow().as_ref().unwrap().clone())
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        INJECTION.with(|injection| injection.set(None));
        FAIL_SECOND.with(|fail| fail.set(false));
        #[cfg(not(target_os = "windows"))]
        super::super::NULL_MAPPING.with(|null| null.set(false));
        EVENTS.with(|events| *events.borrow_mut() = None);
    }
}

fn retry_injected_failure(event: ReleaseEvent) {
    assert!(
        !event.physical_call,
        "only an unambiguous skipped call permits retry"
    );
    assert_eq!(
        event.result.unwrap_err(),
        ReleaseFailure::new(event.base, event.bytes, io::Error::from_raw_os_error(1234),)
    );

    // SAFETY: the fault seam did not call the OS. No owner can access this
    // original extent now; this is its first and only physical release.
    unsafe { release_extent(event.base, event.bytes) }.unwrap();
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
#[test]
fn native_probe_credits_only_confirmed_mapping_releases() {
    use crate::plan::{CompileLimits, CompileOptions, NativeAddMulProvider, NativeProbe};
    use crate::runtime::{CpuExecutionOptions, CpuThreading};
    use crate::{BuiltinCpuProvider, Runtime};

    let trace = Trace::new();
    let probe = NativeProbe::new();
    let provider = NativeAddMulProvider::try_new(2)
        .unwrap()
        .with_probe(Arc::clone(&probe));

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .plan_cache_limit(0, 0)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(provider.clone())
        .unwrap()
        .build()
        .unwrap();

    let definition = provider.definition(&runtime).unwrap();
    let options = CompileOptions::new().limits(CompileLimits {
        variants: 1,
        min_elements: 1,
        ..CompileLimits::DEFAULT
    });

    let first = runtime.compile(&definition, options.clone()).unwrap();
    assert_eq!(probe.mapped(), 1);
    let address = probe.last_address();

    INJECTION.with(|injection| injection.set(Some((address, Err(1234)))));

    let result = catch_unwind(AssertUnwindSafe(|| drop(first)));
    let events = trace.events();
    assert_eq!(events.len(), 1, "one release attempt, no destructor retry");
    let event = events[0];

    // Cleanup is safe only because the fault seam skipped the physical call.
    retry_injected_failure(event);

    assert!(result.is_ok(), "release failure must not unwind");
    assert_eq!(event.base.addr(), address);
    assert_eq!(probe.released(), 0, "failed unmap is not release credit");
    assert_eq!(probe.live(), 1, "unconfirmed release remains outstanding");

    let second = runtime.compile(&definition, options).unwrap();
    assert_eq!(probe.mapped(), 2);
    drop(second);
    drop(runtime);

    let events = trace.events();
    assert_eq!(
        events.len(),
        3,
        "injected failure, fixture cleanup, healthy drop"
    );
    assert!(events[2].physical_call && events[2].result.is_ok());
    assert_eq!(probe.released(), 1, "healthy mapping released exactly once");
    assert_eq!(
        probe.live(),
        1,
        "fixture cleanup cannot credit production release"
    );
}

#[test]
fn vm_release_failure_is_observable_without_losing_test_mapping() {
    let trace = Trace::new();
    let provider = HostAllocator::new(HostAllocatorKind::VirtualMemory { min_bytes: 1 }).unwrap();
    let mapping = Mapping::allocate(provider.page).unwrap();
    let pointer = mapping.aligned(1).as_ptr();
    // SAFETY: exclusive ownership of a live, nonempty mapping.
    unsafe { pointer.write(0x6d) };
    INJECTION.with(|injection| injection.set(Some((pointer.addr(), Err(1234)))));

    // A Block can expose an aligned interior payload while Mapping retains
    // the original OS base. Status matching must recognize that interior.
    assert!(!observe_release((pointer.wrapping_add(1), provider.page), || drop(mapping)).1);
    let events = trace.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].base, pointer);
    assert_eq!(events[0].bytes, provider.page);
    assert!(!events[0].physical_call);
    // SAFETY: the recorded failed attempt explicitly skipped the OS call.
    assert_eq!(unsafe { pointer.read() }, 0x6d);

    retry_injected_failure(events[0]);
    let events = trace.events();
    assert_eq!(events.len(), 2);
    assert!(events[1].physical_call);
    assert!(events[1].result.is_ok());
    assert_eq!(events[1].base, events[0].base);
    assert_eq!(events[1].bytes, events[0].bytes);
}

#[test]
fn vm_release_failure_observer_restores_nested_scope_during_unwind() {
    let trace = Trace::new();
    let provider = HostAllocator::new(HostAllocatorKind::VirtualMemory { min_bytes: 1 }).unwrap();
    let outer = Mapping::allocate(provider.page).unwrap();
    let inner = Mapping::allocate(provider.page).unwrap();
    let outer_pointer = outer.aligned(1).as_ptr();
    let inner_pointer = inner.aligned(1).as_ptr();
    INJECTION.with(|injection| injection.set(Some((inner_pointer.addr(), Err(1234)))));

    let (_, released) = observe_release((outer_pointer, provider.page), || {
        let result = catch_unwind(AssertUnwindSafe(|| {
            observe_release::<()>((inner_pointer, provider.page), || {
                drop(inner);
                panic!("unwind inside nested release observation");
            });
        }));
        assert!(result.is_err());
        INJECTION.with(|injection| injection.set(Some((outer_pointer.addr(), Err(1234)))));
        drop(outer);
    });
    assert!(!released);
    let events = trace.events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].base, inner_pointer);
    assert_eq!(events[1].base, outer_pointer);

    for event in events {
        retry_injected_failure(event);
    }
    assert_eq!(trace.events().len(), 4);
}

/// Three simultaneously live allocations return to slots in this order.
fn cached_pool() -> Arc<Pool> {
    let allocator = HostAllocator::new(HostAllocatorKind::VirtualMemory { min_bytes: 1 }).unwrap();
    let pool = Pool::from_allocator(
        MemoryPolicy::bounded(32 << 20, 32 << 20).unwrap(),
        allocator,
    );
    pool.freeze_retention();

    let request = AllocationRequest {
        kind: MemoryKind::Host,
        bytes: 2 << 20,
        alignment: 64,
        device: DeviceInstance::HOST_CPU,
    };
    let first = pool.checkout(&request).unwrap();
    let middle = pool.checkout(&request).unwrap();
    let last = pool.checkout(&request).unwrap();

    drop(first);
    drop(middle);
    drop(last);

    pool
}

// Inject by ordinal without exposing Block's private mapping field.
thread_local! {
    static FAIL_SECOND: Cell<bool> = const { Cell::new(false) };
}

#[test]
fn vm_release_failure_trim_drains_healthy_blocks_and_preserves_charge() {
    check_pool_release(false);
}

#[test]
fn vm_release_failure_last_owner_drains_healthy_blocks() {
    check_pool_release(true);
}

fn check_pool_release(last_owner: bool) {
    let trace = Trace::new();
    let pool = cached_pool();
    let installed = pool.memory_stats().installed_backing();
    assert_eq!(pool.memory_stats().cached_charge(), installed);
    FAIL_SECOND.with(|fail| fail.set(true));

    if last_owner {
        drop(pool);
    } else {
        let retired = pool.trim_ready();
        let events = trace.events();

        assert_eq!(events.len(), 3);
        assert_eq!(retired, installed - events[1].bytes);
        assert_eq!(pool.memory_stats().installed_backing(), events[1].bytes);
        assert_eq!(pool.memory_stats().backing_charge(), events[1].bytes);
        assert_eq!(pool.memory_stats().cached_charge(), 0);
        assert_eq!(pool.memory_stats().requested_live_bytes(), 0);
        assert_eq!(pool.trim_ready(), 0);

        drop(pool);
    }

    let events = trace.events();
    assert_eq!(events.len(), 3);
    assert!(events[0].physical_call && events[0].result.is_ok());
    assert!(!events[1].physical_call && events[1].result.is_err());
    assert!(events[2].physical_call && events[2].result.is_ok());
    assert_ne!(events[0].base, events[1].base);
    assert_ne!(events[1].base, events[2].base);

    retry_injected_failure(events[1]);
    let events = trace.events();
    assert_eq!(events.len(), 4);
    assert!(events[3].physical_call && events[3].result.is_ok());
}

#[test]
fn vm_release_failure_unwind_subprocess() {
    const CHILD: &str = "TRAIN_STATION_VM_RELEASE_UNWIND_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let trace = Trace::new();
        let pool = cached_pool();
        FAIL_SECOND.with(|fail| fail.set(true));

        let result = catch_unwind(AssertUnwindSafe(move || {
            let _pool = pool;
            panic!("unwind with cached mappings");
        }));
        assert!(result.is_err());

        let events = trace.events();
        assert_eq!(events.len(), 3);
        assert!(events[0].physical_call && events[0].result.is_ok());
        assert!(events[2].physical_call && events[2].result.is_ok());

        retry_injected_failure(events[1]);
        assert_eq!(trace.events().len(), 4);
        return;
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "memory::vm::tests::release_tests::vm_release_failure_unwind_subprocess",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    assert!(stderr.contains("OS code=1234"));
    assert!(stderr.contains("release unconfirmed, backing not reclaimed, no retry"));
}

#[cfg(not(target_os = "windows"))]
#[test]
fn vm_release_failure_successful_null_base_cleanup_is_checked() {
    let trace = Trace::new();
    let allocator = HostAllocator::new(HostAllocatorKind::VirtualMemory { min_bytes: 1 }).unwrap();

    for result in [Ok(()), Err(1234)] {
        let pool = Pool::from_allocator(
            MemoryPolicy::bounded(allocator.page * 2, allocator.page * 2).unwrap(),
            allocator,
        );

        let request = AllocationRequest {
            kind: MemoryKind::Host,
            bytes: allocator.page,
            alignment: 1,
            device: DeviceInstance::HOST_CPU,
        };

        INJECTION.with(|injection| injection.set(Some((0, result))));
        super::super::NULL_MAPPING.with(|null| null.set(true));
        let error = pool.checkout_unique_exact(&request).err().unwrap();
        assert!(error.to_string().contains("null base"));

        let retained = if result.is_err() { allocator.page } else { 0 };
        assert_eq!(pool.memory_stats().installed_backing(), retained);
        assert_eq!(pool.memory_stats().backing_charge(), retained);
        assert_eq!(pool.memory_stats().cached_charge(), 0);
        assert_eq!(pool.trim_ready(), 0);

        if result.is_err() {
            assert!(error.to_string().contains("OS code 1234"));
        }
    }

    let events = trace.events();
    assert_eq!(events.len(), 2);
    assert!(events[0].base.is_null());
    assert!(events[1].base.is_null());
    assert_eq!(events[1].bytes, allocator.page);
    assert!(events[0].result.is_ok());
    assert_eq!(events[1].result.unwrap_err().os_code(), 1234);
    assert!(events.iter().all(|event| !event.physical_call));
}

#[test]
fn vm_release_failure_diagnostic_limit_preserves_accounting_subprocess() {
    const CHILD: &str = "TRAIN_STATION_VM_RELEASE_LIMIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        for _ in 0..10 {
            check_pool_release(false);
        }
        return;
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "memory::vm::tests::release_tests::vm_release_failure_diagnostic_limit_preserves_accounting_subprocess",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.matches("virtual-memory ").count(), 8);
    assert!(stderr.contains("OS code=1234"));
    assert!(stderr.contains("diagnostic 8/8"));
}
