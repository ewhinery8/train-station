//! Bounded two-panel experiment. Never selected by production dispatch.
//! Rank0 prepares the next K panel while peers consume the current one. A
//! single joined barrier establishes both initialized-ready and last-reader.
use std::cell::Cell;

use crate::kernel::PackingChoice;
use crate::memory::AllocationRequest;

use super::*;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static ENTRIES: Cell<usize> = const { Cell::new(0) };
    static HOOKS: std::cell::RefCell<Option<std::sync::Arc<Hooks>>> = const { std::cell::RefCell::new(None) };
}

fn with_overlap<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENABLED.set(self.0);
        }
    }
    let _restore = Restore(ENABLED.replace(true));
    body()
}

pub(super) fn selected<T: GemmElement>(plan: &TeamPlan<T>) -> bool {
    ENABLED.get()
        && plan.workers >= 2
        && plan.workers <= 8
        && plan.schedule.packing == PackingChoice::SharedPanel
        && plan.gemm.batch_rank == 0
        && plan.gemm.n <= plan.schedule.nc
        && plan.gemm.k > plan.schedule.kc
        && plan.gemm.rows.div_ceil(plan.schedule.mc) >= plan.workers - 1
}

pub(super) fn run<T: GemmElement>(
    plan: TeamPlan<T>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    ENTRIES.set(ENTRIES.get() + 1);
    let TeamPlan {
        mut gemm,
        schedule,
        workers,
    } = plan;

    gemm.out = crate::ops::matmul::kernels::gemm::setup::output_of(&gemm, call);

    // Both buffers and every A panel are reserved before the first write. A
    // failed second checkout drops the first without publishing any output.
    let packs = checkout_packs::<T>(call, schedule, workers)?.expect("eligible packing");
    let next = call
        .pool()
        .expect("pack pool")
        .checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: crate::ops::matmul::kernels::pack::pack_bytes(
                schedule.kc * schedule.nc,
                T::BYTES,
            ),
            alignment: 64,
            device: call.device().expect("CPU"),
        })?;
    let panels = [packs.1.as_ptr() as usize, next.as_ptr() as usize];

    let shared = TeamShared {
        gemm,
        schedule,
        packs: PackPtrs {
            packed_a: Some(packs.0.as_ptr() as usize),
            packed_b: Some(panels[0]),
            a_panel: schedule.mc * schedule.kc,
        },
        window_bytes: 0,
        batch: 1,
        left_s: std::ptr::null(),
        right_s: std::ptr::null(),
        out_s: std::ptr::null(),
        shape_s: std::ptr::null(),
        rank_axes: 0,
        blocks: Spread::new((gemm.rows, schedule.mr), schedule.mc, 1),
        b_broadcast: false,
        b_ready: AtomicBool::new(false),
        m_cursor: AtomicUsize::new(0),
        barrier: TeamBarrier::new(workers),
        // This experiment packs with the per-tile packers, so the per-tile kernels read them.
        whole: false,
    };

    let bases = Offsets {
        left: gemm.left_off,
        right: gemm.right_off,
        out: gemm.out_off,
    };
    let hooks = HOOKS.with(|slot| slot.borrow().clone());

    call.run_ranked(workers, |rank| {
        if rank == 0 {
            pack_panel::<T>(&shared, panels[0], 0);
        }

        shared.barrier.wait(rank);

        for panel in 0..gemm.k.div_ceil(schedule.kc) {
            let k0 = panel * schedule.kc;
            let kc = (gemm.k - k0).min(schedule.kc);
            let next_k = k0 + schedule.kc;

            if rank == 0
                && panel == 0
                && let Some(hooks) = &hooks
            {
                hold(&hooks.next_pack);
            }
            if rank == 1
                && panel == 0
                && let Some(hooks) = &hooks
            {
                hold(&hooks.old_reader);
            }

            if rank == 0 && next_k < gemm.k {
                pack_panel::<T>(&shared, panels[(panel + 1) % 2], next_k);
            }

            if rank != 0 || next_k >= gemm.k {
                let (compute_rank, compute_workers) = if next_k < gemm.k {
                    (rank - 1, workers - 1)
                } else {
                    (rank, workers)
                };
                let (start, end) = crate::ops::matmul::kernels::cpu::partition_tiles(
                    shared.blocks.count(),
                    compute_rank,
                    compute_workers,
                );
                let mut run = worker_run::<T>(&shared, rank, bases);
                run.packs.packed_b = Some(panels[panel % 2]);

                for tile in start..end {
                    let rows = shared.blocks.block(tile);
                    // SAFETY: each rank owns its tiles and A lease; the active B buffer
                    // was packed before the barrier that released its readers.
                    unsafe { row_block::<T>((&run, false), rows, (0, k0, gemm.n, kc)) };
                }
            }

            // No next-pack publication or old-buffer reuse precedes this join.
            shared.barrier.wait(rank);
        }
    })?;

    drop((next, packs));

    Ok(())
}

fn pack_panel<T: GemmElement>(shared: &TeamShared<T>, dest: usize, k0: usize) {
    let gemm = shared.gemm;

    // SAFETY: this is the sole writer of the inactive B buffer; its prior readers
    // joined at the previous barrier. Only logical K and N are initialized/read.
    unsafe {
        pack_b(PackJob {
            #[cfg(feature = "validation")]
            native: shared.schedule.native_packing,
            dest: dest as *mut T,
            live: LiveMatrix {
                base: gemm.right.wrapping_add(gemm.right_off),
                row_stride: gemm.right_k,
                col_stride: gemm.right_n,
            },
            major0: 0,
            k0,
            major_len: gemm.n,
            kc: (gemm.k - k0).min(shared.schedule.kc),
            micro: shared.schedule.nr,
        });
    }
}

#[test]
fn two_panel_candidate_preserves_strict_chain_and_bounded_backing() {
    use crate::kernel::DispatchMode;
    use crate::{BuiltinCpuProvider, CpuExecutionOptions, MemoryPolicy, Runtime, Tensor};

    if !crate::ops::matmul::tests::host_runs_avx2() {
        return;
    }

    for workers in [2, 4] {
        let policy = MemoryPolicy::bounded(256 * 1024 * 1024, 64 * 1024 * 1024).unwrap();
        let runtime = Runtime::builder()
            .memory_policy(policy)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .dispatch_mode(DispatchMode::force_schedule(
                ("matmul_cpu_avx2", "1.0.0"),
                (
                    if workers == 2 {
                        "team2-mnk-packed-dynamic"
                    } else {
                        "team4-mnk-packed-dynamic"
                    },
                    workers,
                ),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            // Deeper than the deepest analytic K panel, so every run has a next panel.
            for k in [513, 767, 1025] {
                let left = Tensor::from_iter(
                    (0..513 * k).map(|i| (i % 17) as f32 * 0.125 - 1.0),
                    &[513, k],
                )
                .unwrap();
                let right =
                    Tensor::from_iter((0..k * 65).map(|i| (i % 13) as f32 * 0.25 - 0.75), &[k, 65])
                        .unwrap();
                let expected = left.matmul(&right).unwrap().to_vec::<f32>().unwrap();

                let before = ENTRIES.get();
                let actual = with_overlap(|| left.matmul(&right).unwrap().to_vec::<f32>().unwrap());

                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert!(ENTRIES.get() > before);
                assert!(runtime.memory_stats().backing_charge() <= policy.backing_limit());
            }
        });
    }
}

#[test]
#[ignore = "bounded release-only single-panel/two-panel completed-work comparison"]
#[allow(clippy::print_stdout)]
fn two_panel_completed_work_timing() {
    use crate::kernel::DispatchMode;
    use crate::{BuiltinCpuProvider, CpuExecutionOptions, Runtime, Tensor};

    if !crate::ops::matmul::tests::host_runs_avx2() {
        return;
    }

    for workers in [2, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .dispatch_mode(DispatchMode::force_schedule(
                ("matmul_cpu_avx2", "1.0.0"),
                (
                    if workers == 2 {
                        "team2-mnk-packed-dynamic"
                    } else {
                        "team4-mnk-packed-dynamic"
                    },
                    workers,
                ),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for (rows,k,columns) in [(257,513,65),(513,1025,65),(1025,1025,129)] {
                let left = Tensor::from_iter((0..rows*k).map(|i| (i%17) as f32*0.125-1.0), &[rows,k]).unwrap();
                let right = Tensor::from_iter((0..k*columns).map(|i| (i%13) as f32*0.25-0.75), &[k,columns]).unwrap();
                for _ in 0..3 { left.matmul(&right).unwrap().eval().unwrap(); }
                for round in 0..5 {
                    for candidate in if round%2==0 { [false,true] } else { [true,false] } {
                        let start = std::time::Instant::now();
                        for _ in 0..8 {
                            let execute = || { left.matmul(&right).unwrap().eval().unwrap(); };
                            if candidate { with_overlap(execute); } else { execute(); }
                        }
                        println!("overlap_timing\t{workers}\t{rows}/{k}/{columns}\t{round}\t{candidate}\t{}",start.elapsed().as_nanos()/8);
                    }
                }
            }
        });
    }
}

#[derive(Default)]
struct Hooks {
    next_pack: AtomicUsize,
    old_reader: AtomicUsize,
}

fn hold(phase: &AtomicUsize) {
    if phase
        .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        while phase.load(Ordering::Acquire) == 2 {
            std::thread::yield_now();
        }
    }
}

fn sampled(phase: &AtomicUsize) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);

    while phase.load(Ordering::Acquire) != 2 {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::yield_now();
    }

    true
}

#[test]
fn held_next_pack_and_old_reader_prevent_early_publication_and_reuse() {
    if std::env::var("TS78_OVERLAP_LATCH").as_deref() != Ok("1") {
        crate::runtime::tests::support::assert_exact_child_passes(
            "ops::matmul::kernels::gemm::parallel::tests::held_next_pack_and_old_reader_prevent_early_publication_and_reuse",
            ("TS78_OVERLAP_LATCH", "1"),
            None,
        );
        return;
    }

    use crate::kernel::DispatchMode;
    use crate::{BuiltinCpuProvider, CpuExecutionOptions, Runtime, Tensor};

    if !crate::ops::matmul::tests::host_runs_avx2() {
        return;
    }

    let hooks = std::sync::Arc::new(Hooks::default());
    hooks.next_pack.store(1, Ordering::Release);
    hooks.old_reader.store(1, Ordering::Release);
    let child_hooks = std::sync::Arc::clone(&hooks);
    let (send, recv) = std::sync::mpsc::channel();

    let child = std::thread::spawn(move || {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
            .dispatch_mode(DispatchMode::force_schedule(
                ("matmul_cpu_avx2", "1.0.0"),
                ("team2-mnk-packed-dynamic", 2),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let left = Tensor::from_iter(
                (0..513 * 513).map(|i| (i % 7) as f32 * 0.25 - 0.5),
                &[513, 513],
            )
            .unwrap();
            let right = Tensor::from_iter(
                (0..513 * 65).map(|i| (i % 11) as f32 * 0.125 - 0.25),
                &[513, 65],
            )
            .unwrap();
            let expected = left.matmul(&right).unwrap().to_vec::<f32>().unwrap();

            HOOKS.with(|slot| *slot.borrow_mut() = Some(child_hooks));
            let actual = with_overlap(|| left.matmul(&right).unwrap().to_vec::<f32>().unwrap());
            HOOKS.with(|slot| slot.borrow_mut().take());

            assert_eq!(actual, expected);
            send.send(()).unwrap();
        });
    });

    let pack_sampled = sampled(&hooks.next_pack);
    let pending_pack = recv.try_recv().is_err();
    hooks.next_pack.store(3, Ordering::Release);
    let reader_sampled = sampled(&hooks.old_reader);
    let pending_reader = recv.try_recv().is_err();
    hooks.old_reader.store(3, Ordering::Release);
    child.join().unwrap();

    assert!(pack_sampled && reader_sampled && pending_pack && pending_reader);
}

#[test]
#[ignore = "isolated pool-backing comparison and second-panel allocation rollback"]
#[allow(clippy::print_stdout)]
fn two_panel_peak_backing_and_failed_reservation() {
    use crate::kernel::DispatchMode;
    use crate::{BuiltinCpuProvider, CpuExecutionOptions, MemoryPolicy, Runtime, Tensor};

    if !crate::ops::matmul::tests::host_runs_avx2() {
        return;
    }

    for workers in [2, 4] {
        let probe = |candidate, cap| {
            let runtime = Runtime::builder()
                .memory_policy(MemoryPolicy::bounded(cap, 0).unwrap())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_mode(DispatchMode::force_schedule(
                    ("matmul_cpu_avx2", "1.0.0"),
                    (
                        if workers == 2 {
                            "team2-mnk-packed-dynamic"
                        } else {
                            "team4-mnk-packed-dynamic"
                        },
                        workers,
                    ),
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                let left = Tensor::ones(&[513, 513]).unwrap();
                let right = Tensor::ones(&[513, 65]).unwrap();
                left.eval().unwrap();
                right.eval().unwrap();
                let live = runtime.memory_stats().requested_live_bytes();

                let run = || {
                    let output = left.matmul(&right).unwrap();
                    output.to_vec::<f32>()
                };

                let actual = if candidate { with_overlap(run) } else { run() };
                let peak = runtime.pool().diagnostics().peak_installed;

                assert_eq!(runtime.memory_stats().requested_live_bytes(), live);

                (actual, peak)
            })
        };

        let (single, single_peak) = probe(false, 256 * 1024 * 1024);
        let (pipelined, pipeline_peak) = probe(true, 256 * 1024 * 1024);

        assert_eq!(single.unwrap(), pipelined.unwrap());
        assert!(pipeline_peak > single_peak);

        let (failure, failed_peak) = probe(true, single_peak);
        assert_eq!(failure.unwrap_err().kind(), crate::ErrorKind::Allocation);
        assert!(failed_peak <= single_peak);

        println!("overlap_backing\t{workers}\t{single_peak}\t{pipeline_peak}\t{failed_peak}");
    }
}
