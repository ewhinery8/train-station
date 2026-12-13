//! Ownership and failure of generated modules on the real driver: eviction inside the
//! pending window, module-load rejection, launch rejection and post-enqueue failure.
pub(super) mod artifact;
pub(super) mod tuning;
pub(super) mod tuning_verdict;

#[path = "../../../../../tests/fused_support/mod.rs"]
pub(crate) mod support;

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::cuda::context::PENDING;
use crate::cuda::ffi;
use crate::kernel::DispatchMode;
use crate::plan::DeclineReason;
use crate::{ErrorKind, Tensor};
use support::*;

/// Spins on a host-mapped flag until it is nonzero: holds the stream deterministically.
const HOLD: &str = ".version 8.0\n.target sm_75\n.address_size 64\n\
.visible .entry hold(.param .u64 flag)\n{\n    .reg .b64 %a;\n    .reg .b32 %v;\n    .reg .pred %p;\n\
    ld.param.u64 %a, [flag];\n$spin:\n    ld.volatile.u32 %v, [%a];\n    setp.eq.u32 %p, %v, 0;\n\
    @%p bra $spin;\n    ret;\n}\n";

/// A pinned, device-mapped flag word and the held kernel's module.
pub(crate) struct Hold {
    pub(crate) flag: *mut u32,
    module: ffi::Handle,
}

impl Drop for Hold {
    fn drop(&mut self) {
        // SAFETY: freed after the spin kernel finished (release precedes every drop path).
        unsafe {
            let _ = ffi::cuMemFreeHost(self.flag.cast());
            let _ = ffi::cuModuleUnload(self.module);
        }
    }
}

/// A raw pointer that may move to the watchdog thread.
pub(crate) struct SendFlag(pub(crate) usize);

/// Enqueues the hold kernel on the context stream and returns the flag.
pub(crate) fn hold(context: &Arc<crate::cuda::context::Context>) -> Hold {
    let _current = context.enter().unwrap();
    let image = std::ffi::CString::new(HOLD).unwrap();

    let (mut flag, mut module, mut function) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );

    // SAFETY: output slots are initialized; the context is current; the flag word is zeroed
    // before the kernel can observe it and outlives the kernel through `Hold`.
    unsafe {
        assert_eq!(
            ffi::cuMemHostAlloc(&mut flag, 4, 2),
            0,
            "mapped pinned word"
        );
        flag.cast::<u32>().write_volatile(0);

        assert_eq!(ffi::cuModuleLoadData(&mut module, image.as_ptr().cast()), 0);
        assert_eq!(
            ffi::cuModuleGetFunction(&mut function, module, c"hold".as_ptr()),
            0
        );

        let mut argument = flag as u64;
        let mut parameters = [(&mut argument as *mut u64).cast::<c_void>()];
        assert_eq!(
            ffi::cuLaunchKernel(
                function,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                context.stream_handle(),
                parameters.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
            0
        );
    }

    Hold {
        flag: flag.cast(),
        module,
    }
}

fn headline(rig: &Rig) -> Arc<crate::plan::Executable> {
    let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
    rig.runtime.compile(&definition, served(1)).unwrap()
}

fn operands(rig: &Rig, count: usize) -> (Vec<Vec<u32>>, [Tensor; 3]) {
    let cols = columns(3, count, 3);
    let tensors = [0, 1, 2].map(|column| on(&rig.device, &cols[column]));
    (cols, tensors)
}

fn expect(cols: &[Vec<u32>]) -> Vec<u32> {
    (0..cols[0].len())
        .map(|row| expected(HEADLINE, &[cols[0][row], cols[1][row], cols[2][row]]))
        .collect()
}

#[test]
fn eviction_inside_the_pending_window_keeps_module_and_context_until_the_last_retirement() {
    let rig = rig_with_cache(single(), DispatchMode::automatic(), 1);
    let context = Arc::clone(&rig.provider.context);
    let weak = Arc::downgrade(&context);
    let (probe, runtime) = (Arc::clone(&rig.probe), rig.runtime.clone());
    let held = std::cell::Cell::new(false);

    let ([x, y, z], out) = rig.runtime.enter(|| {
        let (cols, [x, y, z]) = operands(&rig, 4099);
        let compiled = headline(&rig);
        assert_eq!(probe.modules_live(), 1);

        let gate = hold(&context);
        // Watchdog: a window that never opens releases the stream instead of hanging.
        let flag = SendFlag(gate.flag as usize);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let watchdog = std::thread::spawn(move || {
            for _ in 0..250 {
                if stopped.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }

            // SAFETY: the word outlives this thread (joined below before `Hold` drops).
            unsafe { (flag.0 as *mut u32).write_volatile(1) };
        });

        let (window_probe, window_runtime) = (Arc::clone(&probe), runtime.clone());
        let gate_flag = SendFlag(gate.flag as usize);
        let held_ref = &held;
        // SAFETY: the closure runs inside `apply` below, on this thread.
        let held_ptr = SendFlag(held_ref as *const _ as usize);

        PENDING.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                assert_eq!(window_probe.modules_live(), 1);

                let before = window_runtime.plan_cache_stats().evictions;
                // A host definition evicts the first from the one-entry cache (a second CUDA
                // module could not load while the held kernel runs).
                let other = chain(&window_runtime, crate::runtime::CPU_DEVICE, (1, MUL_ADD));
                let other = window_runtime.compile(&other, served(1)).unwrap();
                assert!(
                    window_runtime.plan_cache_stats().evictions > before,
                    "evicted"
                );
                drop(other);
                assert_eq!(window_probe.modules_live(), 1, "the pending module stays");

                // SAFETY: the flag and the cell outlive the call that runs this window.
                unsafe {
                    (gate_flag.0 as *mut u32).write_volatile(1);
                    (*(held_ptr.0 as *const std::cell::Cell<bool>)).set(true);
                }
            }))
        });

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        stop.store(true, Ordering::SeqCst);
        watchdog.join().unwrap();

        assert!(held.get(), "the pending window opened before the watchdog");
        assert!(PENDING.with(|slot| slot.borrow().is_none()));

        drop(gate);
        assert_eq!(probe.launches(), 1);
        assert_same(&bits(&out[0], &runtime), &expect(&cols), "held launch");

        // Retired, but the caller's handle keeps the module; its drop is the last owner.
        assert_eq!(probe.modules_live(), 1);

        drop(compiled);
        assert_eq!(probe.modules_live(), 0, "the last owner's drop unloaded it");

        ([x, y, z], out)
    });

    drop(out);
    drop((rig.runtime, runtime));

    assert_eq!(rig.probe.modules_live(), 0, "every module unloaded");
    assert_eq!(
        rig.probe.modules_loaded.load(Ordering::SeqCst),
        rig.probe.modules_unloaded.load(Ordering::SeqCst),
        "each loaded module unloaded exactly once"
    );

    drop((rig.provider, context, x, y, z));
    assert!(
        weak.upgrade().is_none(),
        "the context itself is released after the last owner"
    );
}

#[test]
fn module_load_rejection_fails_generation_and_the_unfused_expression_serves() {
    let rig = default_rig();
    rig.probe.inject.corrupt_ptx.store(true, Ordering::SeqCst);
    rig.runtime.enter(|| {
        let compiled = headline(&rig);
        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(
            report.declined().iter().any(|record| matches!(
                record.reason(),
                DeclineReason::GeneratorFailed {
                    kind: ErrorKind::Device,
                    ..
                }
            )),
            "{:?}",
            report.declined()
        );

        assert_eq!(
            (
                rig.probe.failed(),
                rig.probe.generated(),
                rig.probe.modules_live()
            ),
            (1, 0, 0)
        );

        let (cols, [x, y, z]) = operands(&rig, 777);
        rig.runtime.clear_selected_paths();
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_same(&bits(&out[0], &rig.runtime), &expect(&cols), "unfused");
        assert_eq!(rig.probe.launches(), 0);
        assert!(
            rig.runtime
                .selected_paths()
                .iter()
                .all(|path| path.name != "generated_device")
        );

        // The driver's own error log is carried in the failure.
        let error = rig
            .provider
            .context
            .enter()
            .map(|_| ())
            .and_then(|()| {
                let spec = crate::cuda::fused::ptx::FusedSpec::try_new(
                    &[crate::cuda::fused::ptx::FusedNode {
                        op: crate::cuda::fused::ptx::FusedOp::Add,
                        left: crate::cuda::fused::ptx::Operand::Input(0),
                        right: crate::cuda::fused::ptx::Operand::Input(1),
                    }],
                    (256, &[1]),
                    crate::cuda::fused::ptx::Count::Runtime,
                )?;
                crate::cuda::fused::module::GeneratedModule::load(
                    &rig.provider.context,
                    (&spec, "garbage"),
                    None,
                )
                .map(|_| ())
            })
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(
            error.message().contains("load generated module failed"),
            "{error}"
        );
    });
}

#[test]
fn launch_rejection_and_post_enqueue_failure_are_terminal_and_never_replayed() {
    let rig = single_rig();
    rig.runtime.enter(|| {
        let compiled = headline(&rig);
        let (cols, [x, y, z]) = operands(&rig, 5000);
        let want = expect(&cols);
        let ok = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!((rig.probe.launches(), rig.probe.modules_live()), (1, 1));
        assert_same(&bits(&ok[0], &rig.runtime), &want, "first launch");

        // The driver rejects the launch: terminal error, no fallback and no second attempt.
        rig.probe.inject.bad_launch.store(true, Ordering::SeqCst);
        rig.runtime.clear_selected_paths();
        let error = compiled.apply(&[&x, &y, &z]).expect_err("rejected launch");
        assert_eq!(error.kind(), ErrorKind::Device, "{error}");
        assert!(error.message().contains("launch kernel failed"), "{error}");
        assert_eq!(rig.probe.launches(), 1, "nothing enqueued, nothing retried");
        assert!(
            rig.runtime
                .selected_paths()
                .iter()
                .all(|path| path.name == "generated_device")
        );
        rig.probe.inject.bad_launch.store(false, Ordering::SeqCst);

        // Failure after the kernel was enqueued: the flight drains the stream, the error
        // surfaces once, and the work is neither replayed nor unfused.
        rig.probe
            .inject
            .fail_after_enqueue
            .store(true, Ordering::SeqCst);
        rig.runtime.clear_selected_paths();
        let error = compiled
            .apply(&[&x, &y, &z])
            .expect_err("post-enqueue failure");
        assert!(
            error
                .message()
                .contains("injected failure after the kernel"),
            "{error}"
        );
        assert_eq!(
            rig.probe.launches(),
            2,
            "exactly one more launch, no replay"
        );
        assert!(
            rig.runtime
                .selected_paths()
                .iter()
                .all(|path| path.name == "generated_device")
        );
        rig.probe
            .inject
            .fail_after_enqueue
            .store(false, Ordering::SeqCst);

        // The stream and the module are still good.
        let again = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_same(&bits(&again[0], &rig.runtime), &want, "after failures");
        assert_eq!((rig.probe.launches(), rig.probe.modules_live()), (3, 1));
    });

    drop(rig.runtime);
    assert_eq!(
        rig.probe.modules_live(),
        0,
        "no leaked module after failures"
    );
}

#[test]
#[allow(clippy::print_stderr)] // Prints the driver-reported resources.
fn entries_use_no_local_memory_and_a_bounded_register_file() {
    let rig = single_rig();
    rig.runtime.enter(|| {
        let _compiled = headline(&rig);
        let _exact = {
            let definition = chain(&rig.runtime, rig.device.identity(), (1, MUL_MUL_ADD));
            rig.runtime.compile(&definition, served(1)).unwrap()
        };
    });

    let probe = &rig.probe;
    assert_eq!(
        probe.entries_inspected(),
        4,
        "scalar and width-4 entries of two modules"
    );

    eprintln!(
        "generated entry registers: scalar {} vector {}, local {} shared {}",
        probe.registers(1),
        probe.registers(4),
        probe.max_local_bytes(),
        probe.max_shared_bytes()
    );

    assert_eq!(probe.max_local_bytes(), 0, "no spill or stack frame");
    assert_eq!(probe.max_shared_bytes(), 0);
    for width in [1, 4] {
        assert!((1..=64).contains(&probe.registers(width)), "width {width}");
    }
    assert_eq!(probe.registers(2), 0, "width 2 was not emitted");
}

/// `out[i] = a[i] * b[i] + c[i]` in the given instruction form, one block of 1024 threads.
fn mul_add_ptx(form: &str) -> String {
    let body = match form {
        "rn" => "mul.rn.f32 %t, %a, %b;\n    add.rn.f32 %o, %t, %c;",
        "plain" => "mul.f32 %t, %a, %b;\n    add.f32 %o, %t, %c;",
        _ => "fma.rn.f32 %o, %a, %b, %c;",
    };

    format!(
        ".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry k(.param .u64 pa, .param .u64 pb, \
.param .u64 pc, .param .u64 po)\n{{\n    .reg .b64 %pa, %pb, %pc, %po, %off;\n    .reg .b32 %i;\n\
    .reg .f32 %a, %b, %c, %t, %o;\n    ld.param.u64 %pa, [pa];\n    ld.param.u64 %pb, [pb];\n\
    ld.param.u64 %pc, [pc];\n    ld.param.u64 %po, [po];\n    mov.u32 %i, %tid.x;\n\
    mul.wide.u32 %off, %i, 4;\n    add.u64 %pa, %pa, %off;\n    add.u64 %pb, %pb, %off;\n\
    add.u64 %pc, %pc, %off;\n    add.u64 %po, %po, %off;\n    ld.global.f32 %a, [%pa];\n\
    ld.global.f32 %b, [%pb];\n    ld.global.f32 %c, [%pc];\n    {body}\n    st.global.f32 [%po], %o;\n    ret;\n}}\n"
    )
}

/// Runs the form over `inputs` (three columns) on the context and returns the output bits.
fn run_mul_add(
    context: &Arc<crate::cuda::context::Context>,
    form: &str,
    inputs: &[Vec<f32>; 3],
) -> Vec<u32> {
    let count = inputs[0].len();
    let bytes = count * 4;
    let _current = context.enter().unwrap();
    let image = std::ffi::CString::new(mul_add_ptx(form)).unwrap();
    let (mut module, mut function) = (std::ptr::null_mut(), std::ptr::null_mut());
    let mut buffers = [0u64; 4];
    let mut out = vec![0f32; count];

    // SAFETY: the context is current; each device buffer holds `count` floats, the host
    // slices are that long, and the stream is synchronized before anything is read or freed.
    unsafe {
        assert_eq!(
            ffi::cuModuleLoadData(&mut module, image.as_ptr().cast()),
            0,
            "{form}"
        );
        assert_eq!(
            ffi::cuModuleGetFunction(&mut function, module, c"k".as_ptr()),
            0
        );

        for (index, buffer) in buffers.iter_mut().enumerate() {
            assert_eq!(ffi::cuMemAlloc_v2(buffer, bytes), 0);
            if index < 3 {
                assert_eq!(
                    ffi::cuMemcpyHtoDAsync_v2(
                        *buffer,
                        inputs[index].as_ptr().cast(),
                        bytes,
                        context.stream_handle()
                    ),
                    0
                );
            }
        }

        let mut parameters = buffers.map(|buffer| buffer);
        let mut pointers = parameters
            .each_mut()
            .map(|parameter| (parameter as *mut u64).cast::<c_void>());
        assert_eq!(
            ffi::cuLaunchKernel(
                function,
                1,
                1,
                1,
                count as u32,
                1,
                1,
                0,
                context.stream_handle(),
                pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
            0
        );

        assert_eq!(
            ffi::cuMemcpyDtoHAsync_v2(
                out.as_mut_ptr().cast(),
                buffers[3],
                bytes,
                context.stream_handle()
            ),
            0
        );
        assert_eq!(ffi::cuStreamSynchronize(context.stream_handle()), 0);

        for buffer in buffers {
            assert_eq!(ffi::cuMemFree_v2(buffer), 0);
        }
        assert_eq!(ffi::cuModuleUnload(module), 0);
    }

    out.iter().map(|value| value.to_bits()).collect()
}

#[test]
#[allow(clippy::print_stderr)] // Prints the measured contraction.
fn contraction_control_the_rounded_form_matches_two_roundings_and_a_fused_form_does_not() {
    let context = crate::cuda::context::Context::new(0, "contraction-control").unwrap();
    let count = 1024;

    let value = |salt: u32, index: u32| {
        let mix = index
            .wrapping_mul(2654435761)
            .wrapping_add(salt.wrapping_mul(40503));
        1.0 + f32::from_bits(0x3f80_0000 | (mix >> 9)) * 0.37
            - f32::from_bits(0x3f80_0000 | ((mix ^ salt) >> 9))
    };
    let inputs: [Vec<f32>; 3] = [0, 1, 2].map(|salt| (0..count).map(|i| value(salt, i)).collect());
    let two_roundings: Vec<u32> = (0..count as usize)
        .map(|i| (inputs[0][i] * inputs[1][i] + inputs[2][i]).to_bits())
        .collect();

    let rn = run_mul_add(&context, "rn", &inputs);
    assert_same(&rn, &two_roundings, "mul.rn + add.rn is two roundings");

    let fused = run_mul_add(&context, "fma", &inputs);
    let differing = fused
        .iter()
        .zip(&two_roundings)
        .filter(|(got, want)| got != want)
        .count();
    assert!(
        differing > 0,
        "a fused form must be distinguishable from two roundings"
    );

    let plain = run_mul_add(&context, "plain", &inputs);
    let plain_differing = plain
        .iter()
        .zip(&two_roundings)
        .filter(|(got, want)| got != want)
        .count();

    eprintln!(
        "contraction control: fma differs in {differing}/1024, unmodified mul/add differs in {plain_differing}/1024"
    );
}
