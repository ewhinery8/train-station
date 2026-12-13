//! Critical construction contracts, including exact wide ranges and deferred owner capture: the
//! plan rebinding and explicit-key tests live here, the rest in the child modules.
use train_station::kernel::DispatchMode;
use train_station::memory::MemoryPolicy;
use train_station::runtime::CpuExecutionOptions;
use train_station::{
    BuiltinCpuProvider, Distribution, ErrorKind, GeneratorState, IntegerRange, Runtime, Tensor,
};
const KEY: GeneratorState = GeneratorState::new(23).with_counter(7);
const UNIT: Distribution = Distribution::new(0.0, 1.0);
fn runtime(workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn plan_zero_input_constructor_rebinds_after_original_graph_and_owner_drop() {
    let original = runtime(1);
    let invoking = original.fork();
    let artifact = original.enter(|| {
        Tensor::uniform(&[17], KEY, UNIT)
            .unwrap()
            .executable()
            .unwrap()
    });

    drop(original);
    assert!(artifact.plan().inputs().is_empty());

    for _ in 0..2 {
        let outputs = artifact.run(&invoking, &[]).unwrap();
        let expected = invoking
            .enter(|| Tensor::uniform(&[17], KEY, UNIT))
            .unwrap();
        assert_eq!(
            outputs[0].to_vec::<f32>().unwrap(),
            expected.to_vec::<f32>().unwrap()
        );
    }

    let artifact = std::thread::spawn(move || artifact).join().unwrap();
    assert_eq!(artifact.run(&invoking, &[]).unwrap()[0].shape(), &[17]);
}

#[test]
fn explicit_keys_replay_advance_and_survive_deferred_runtime_scope() {
    let serial = runtime(1);
    let pooled = runtime(2);
    for op in [Tensor::uniform, Tensor::normal] {
        let first = serial.enter(|| op(&[257, 257], KEY, UNIT)).unwrap();
        let parallel = pooled.enter(|| op(&[257, 257], KEY, UNIT)).unwrap();
        let first_values = first.to_vec::<f32>().unwrap();

        // Cross the inline/spilled shape-metadata boundary without changing logical draws.
        for shape in [&[][..], &[1][..], &[1, 1][..], &[1, 1, 1][..]] {
            let singleton = serial.enter(|| op(shape, KEY, UNIT)).unwrap();
            assert_eq!(singleton.shape(), shape);
            assert_eq!(singleton.to_vec::<f32>().unwrap(), first_values[..1]);
            let integer = serial
                .enter(|| Tensor::randint(shape, KEY, IntegerRange::new(-5, 6)))
                .unwrap();
            assert_eq!(integer.shape(), shape);
            assert_eq!(
                integer.to_vec::<i64>().unwrap(),
                serial
                    .enter(|| Tensor::randint(&[1], KEY, IntegerRange::new(-5, 6)))
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap()
            );
        }
        assert_eq!(first_values, parallel.to_vec::<f32>().unwrap());
        assert_eq!(
            first_values,
            serial
                .enter(|| op(&[66049], KEY, UNIT))
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        );
        assert_eq!(
            &first_values[256..],
            serial
                .enter(|| op(&[65793], KEY.advance(256).unwrap(), UNIT))
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        );
        assert_ne!(
            first_values,
            op(&[66049], KEY.advance(66049).unwrap(), UNIT)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        );
        assert!(first.grad().is_none());
    }

    let leaf = Tensor::normal(&[3], KEY, UNIT)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    leaf.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(
        leaf.grad().unwrap().to_vec::<f32>().unwrap(),
        leaf.to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|value| value * 2.0)
            .collect::<Vec<_>>()
    );

    let graph = serial.enter(|| {
        Tensor::uniform(&[17], KEY, UNIT)
            .unwrap()
            .square()
            .unwrap()
            .sum()
            .unwrap()
    });
    assert!(graph.to_vec::<f32>().unwrap()[0].is_finite());

    let failed_runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(0, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let delayed = failed_runtime
        .enter(|| Tensor::uniform(&[4], KEY, UNIT))
        .unwrap();

    assert_eq!(
        delayed.eval().expect_err("allocation failure").kind(),
        ErrorKind::Allocation
    );
    assert_eq!(
        delayed.eval().expect_err("allocation failure").kind(),
        ErrorKind::Allocation
    );

    let maximum = GeneratorState::new(1).with_counter(u64::MAX);
    assert!(Tensor::uniform(&[1], maximum, UNIT).is_err());
    assert_eq!(Tensor::uniform(&[0], maximum, UNIT).unwrap().numel(), 0);
    assert!(Tensor::randint(&[usize::MAX, 2], KEY, IntegerRange::new(0, 3)).is_err());
}

mod aliasing;
mod distributions;
mod logical_elements;
mod values;
