//! Timing recipe: F32 `relu(input @ weights + bias)`, width 128,
//! alternating weight columns +2/-2 and bias +1. Input row `r` contains `r`;
//! inference reads the shared window starting at row 1, then a private copy
//! with its first element incremented. One batch-4 warmup precedes batches
//! 4, 4, 17, 1, 65, 4, pressure/refusal, recovery, idle trim and regrowth.
//! Run caller-only and helpers-allowed separately, both capped at two workers,
//! with 1 MiB backing and 256 KiB fixed ready retention. Cold includes digest-
//! checked checkpoint load; warm/tail includes input creation, both completed
//! inferences, observation and drop. Collect timing separately from counters.

use std::io::Cursor;

use train_station::io::{Archive, ArchiveOptions, Limits, LimitsSpec, LoadContext, write_archive};
use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::runtime::{CpuExecutionOptions, CpuThreading, TuningMode, TuningPolicy};
use train_station::{BuiltinCpuProvider, Runtime, Tensor, no_grad};

use crate::{MIB, allocation_refused, build};

const WIDTH: usize = 128;
const MODEL_BYTES: usize = (WIDTH * WIDTH + WIDTH) * 4;

fn bounded_runtime(threading: CpuThreading) -> Runtime {
    Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_threading(threading)
                .with_max_workers(2),
        )
        .memory_policy(
            MemoryPolicy::bounded(MIB, MIB / 4)
                .unwrap()
                .with_retention(RetentionMode::Fixed),
        )
        .packed_cache_limits(0, 0)
        .plan_cache_limit(0, 0)
        .dispatch_trace_limit(64)
        .tuning(TuningPolicy::DEFAULT.with_mode(TuningMode::Disabled))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn checkpoint() -> Vec<u8> {
    let runtime = build(Runtime::builder());
    runtime.enter(|| {
        let weights = Tensor::from_iter(
            (0..WIDTH * WIDTH).map(|index| if index % 2 == 0 { 2.0f32 } else { -2.0 }),
            &[WIDTH, WIDTH],
        )
        .unwrap();
        let bias = Tensor::ones(&[WIDTH]).unwrap();
        let mut bytes = Vec::new();
        write_archive(
            &mut bytes,
            &[("weights", &weights), ("bias", &bias)],
            &ArchiveOptions::default().with_digests(true),
        )
        .unwrap();
        bytes
    })
}

fn infer(input: &Tensor, weights: &Tensor, bias: &Tensor) -> Vec<f32> {
    let output = input
        .matmul(weights)
        .unwrap()
        .add(bias)
        .unwrap()
        .relu()
        .unwrap();
    assert_eq!(output.shape(), input.shape());
    output.to_vec::<f32>().unwrap()
}

fn batch(runtime: &Runtime, model: (&Tensor, &Tensor), rows: usize) -> Vec<f32> {
    runtime.clear_selected_paths();
    runtime.enter(|| {
        let source_values: Vec<_> = (0..(rows + 2) * WIDTH)
            .map(|index| (index / WIDTH) as f32)
            .collect();
        let source = Tensor::from_iter(source_values.iter().copied(), &[rows + 2, WIDTH]).unwrap();
        let mut input = source.narrow(0, 1, rows).unwrap();
        let snapshot = input.clone();

        assert_eq!(input.layout().byte_offset(), WIDTH * 4);
        let expected: Vec<_> = (0..rows * WIDTH)
            .map(|index| {
                if index % 2 == 0 {
                    (2 * WIDTH * (index / WIDTH + 1) + 1) as f32
                } else {
                    0.0
                }
            })
            .collect();

        let actual = infer(&input, model.0, model.1);
        assert_eq!(actual, expected);

        // The offset and both aliases survive partial copy-on-write mutation.
        input
            .host_write::<f32, _>(|values| {
                assert_eq!(values, &source_values[WIDTH..(rows + 1) * WIDTH]);
                values[0] += 1.0;
            })
            .unwrap();

        assert_eq!(input.layout().byte_offset(), WIDTH * 4);
        let mut changed = expected;
        for column in (0..WIDTH).step_by(2) {
            changed[column] += 2.0;
        }

        assert_eq!(infer(&input, model.0, model.1), changed);
        assert_eq!(source.to_vec::<f32>().unwrap(), source_values);
        assert_eq!(
            snapshot.to_vec::<f32>().unwrap(),
            source_values[WIDTH..(rows + 1) * WIDTH]
        );

        actual
    })
}

#[test]
fn bounded_checkpoint_inference_recovers_after_pressure() {
    let bytes = checkpoint();
    let limits = Limits::try_new(LimitsSpec {
        entries: 2,
        tensor_bytes: WIDTH * WIDTH * 4,
        selected_bytes: MODEL_BYTES,
        chunk_bytes: 1024,
        ..LimitsSpec::default()
    })
    .unwrap();

    for threading in [CpuThreading::CallerOnly, CpuThreading::HelpersAllowed] {
        let runtime = bounded_runtime(threading);
        let ceiling = if threading == CpuThreading::CallerOnly {
            1
        } else {
            2
        };

        assert!(
            (1..=ceiling as usize).contains(
                &runtime
                    .cpu_executor()
                    .client_worker_limit(runtime.cpu_client())
            )
        );

        let _guard = no_grad();
        let context = LoadContext::new(&runtime).with_limits(limits);
        let mut archive = Archive::open_with(Cursor::new(&bytes), &context).unwrap();
        let mut loaded = archive
            .load(&["weights", "bias"], &context)
            .unwrap()
            .into_iter();
        let (_, weights) = loaded.next().unwrap();
        let (_, bias) = loaded.next().unwrap();

        let resident = runtime.memory_stats();
        assert_eq!(resident.requested_live_bytes(), MODEL_BYTES);
        assert_eq!(resident.backing_charge(), MODEL_BYTES);
        let warmup = batch(&runtime, (&weights, &bias), 4);
        let warmed = runtime.memory_diagnostics();

        for (iteration, rows) in [4, 4, 17, 1, 65, 4].into_iter().enumerate() {
            let output = batch(&runtime, (&weights, &bias), rows);
            if rows == 4 {
                assert_eq!(output, warmup);
            }
            if iteration < 2 {
                assert_eq!(runtime.memory_diagnostics().upstream, warmed.upstream);
            }
            let paths = runtime.selected_paths();
            assert!(!paths.is_empty());
            assert!(!runtime.dispatch_trace_truncated());
            assert!(
                paths
                    .iter()
                    .all(|path| (1..=ceiling).contains(&path.workers()))
            );
            assert_eq!(runtime.memory_stats().requested_live_bytes(), MODEL_BYTES);
            assert!(runtime.memory_stats().cached_charge() <= MIB / 4);
            assert!(runtime.memory_diagnostics().peak_charged <= MIB);
        }

        allocation_refused(&runtime, 1);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), MODEL_BYTES);
        assert_eq!(batch(&runtime, (&weights, &bias), 4), warmup);
        let idle = runtime.memory_stats();
        assert!(idle.cached_charge() > 0);
        assert_eq!(runtime.trim_memory(), idle.cached_charge());
        assert_eq!(runtime.memory_stats(), resident);
        assert_eq!(runtime.trim_memory(), 0);
        let trimmed = runtime.memory_diagnostics();

        assert_eq!(batch(&runtime, (&weights, &bias), 4), warmup);
        assert!(runtime.memory_diagnostics().upstream > trimmed.upstream);
        assert!(runtime.memory_diagnostics().peak_charged <= MIB);
        assert!(
            weights
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .enumerate()
                .all(|(index, value)| *value == if index % 2 == 0 { 2.0 } else { -2.0 })
        );
        assert_eq!(bias.to_vec::<f32>().unwrap(), vec![1.0; WIDTH]);

        drop((weights, bias));
        runtime.trim_memory();
        let released = runtime.memory_stats();
        assert_eq!(
            (released.backing_charge(), released.installed_backing()),
            (0, 0)
        );
        assert_eq!(
            (released.requested_live_bytes(), released.cached_charge()),
            (0, 0)
        );
    }
}
