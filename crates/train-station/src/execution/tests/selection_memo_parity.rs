use crate::kernel::SelectedPath;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

fn runtime() -> Runtime {
    Runtime::builder()
        .fusion(false)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_trace_limit(256)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn input(shape: &[usize]) -> Tensor {
    Tensor::from_iter(
        (0..shape.iter().product()).map(|index: usize| (index as f32 - 3.0) / 7.0),
        shape,
    )
    .unwrap()
}

fn compare(runtime: &Runtime, operation: impl Fn() -> Tensor) {
    let evaluate = || {
        runtime.clear_selected_paths();
        let output = operation();
        let values = bits(&output);
        let paths = runtime.selected_paths();
        assert!(!paths.is_empty());
        assert!(!runtime.dispatch_trace_truncated());
        (output.shape().to_vec(), values, paths)
    };

    let cold = evaluate();
    let warm = evaluate();
    let ordinary = runtime.selection_memo().without(evaluate);

    assert_eq!(cold, ordinary);
    assert_eq!(warm, ordinary);
}

#[test]
fn add_and_mul_have_identical_bits_and_paths_with_the_memo_disabled() {
    let runtime = runtime();
    runtime.enter(|| {
        for shape in [&[][..], &[0], &[17], &[8193], &[2, 3]] {
            let left = input(shape);
            let right = input(shape);
            compare(&runtime, || left.add(&right).unwrap());
            compare(&runtime, || left.mul(&right).unwrap());
        }

        let left = input(&[2, 3]).transpose(0, 1).unwrap();
        left.eval().unwrap();
        let right = input(&[2]);
        compare(&runtime, || left.add(&right).unwrap());
        compare(&runtime, || left.mul(&right).unwrap());

        let special = Tensor::from_slice(&[
            -0.0f32,
            0.0,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc12345),
        ])
        .unwrap();
        let scale = Tensor::from_slice(&[0.0f32]).unwrap();
        compare(&runtime, || special.add(&scale).unwrap());
        compare(&runtime, || special.mul(&scale).unwrap());
    });
}

#[test]
fn matmul_and_linear_have_identical_bits_and_paths_with_the_memo_disabled() {
    let runtime = runtime();
    runtime.enter(|| {
        for (rows, inner, columns) in [(2, 3, 4), (32, 65, 33), (0, 3, 4), (2, 0, 4)] {
            let left = input(&[rows, inner]);
            let right = input(&[inner, columns]);
            let weight = input(&[columns, inner]);
            let bias = input(&[columns]);
            compare(&runtime, || left.matmul(&right).unwrap());
            compare(&runtime, || left.linear(&weight, None).unwrap());
            compare(&runtime, || left.linear(&weight, Some(&bias)).unwrap());
        }

        let left = input(&[3, 2]).transpose(0, 1).unwrap();
        left.eval().unwrap();
        let right = input(&[4, 3]).transpose(0, 1).unwrap();
        right.eval().unwrap();
        compare(&runtime, || left.matmul(&right).unwrap());
        let vector = input(&[3]);
        compare(&runtime, || vector.matmul(&vector).unwrap());
        compare(&runtime, || left.linear(&vector, None).unwrap());
    });
}

fn tracked_step(runtime: &Runtime) -> (Vec<Vec<u32>>, Vec<SelectedPath>) {
    runtime.clear_selected_paths();
    let left = input(&[2, 3]).requires_grad(true).unwrap();
    let right = input(&[2, 3]).requires_grad(true).unwrap();
    let weight = input(&[4, 3]).requires_grad(true).unwrap();
    let bias = input(&[4]).requires_grad(true).unwrap();
    let projection = input(&[4, 2]).requires_grad(true).unwrap();

    let output = left
        .add(&right)
        .unwrap()
        .mul(&left)
        .unwrap()
        .linear(&weight, Some(&bias))
        .unwrap()
        .matmul(&projection)
        .unwrap();
    let forward = bits(&output);

    output
        .backward_with(crate::BackwardOptions {
            seed: Some(input(&[2, 2])),
            retain: false,
        })
        .unwrap();

    let mut values = vec![forward];
    for leaf in [&left, &right, &weight, &bias, &projection] {
        values.push(bits(&leaf.grad().unwrap()));
    }

    let paths = runtime.selected_paths();
    assert!(!paths.is_empty());
    assert!(!runtime.dispatch_trace_truncated());

    (values, paths)
}

#[test]
fn tracked_forward_and_seeded_backward_match_without_the_memo() {
    let runtime = runtime();
    runtime.enter(|| {
        let cold = tracked_step(&runtime);
        let warm = tracked_step(&runtime);
        let ordinary = runtime.selection_memo().without(|| tracked_step(&runtime));

        assert_eq!(cold, ordinary);
        assert_eq!(warm, ordinary);
    });
}
