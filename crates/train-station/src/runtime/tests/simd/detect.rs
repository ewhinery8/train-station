use crate::Tensor;
use crate::error::ErrorKind;
use crate::runtime::{BuiltinCpuProvider, Runtime};

#[test]
fn strict_sum_reports_input_work_and_scalar_accumulation() {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(2)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for count in [3usize, 513] {
            let input = Tensor::from_slice(&vec![1f32; count]).unwrap();
            assert_eq!(
                input.sum().unwrap().to_vec::<f32>().unwrap(),
                [count as f32]
            );
            let paths = runtime.selected_paths();
            let selected = paths.last().unwrap();
            assert_eq!(selected.estimated_flops(), count as u64);
            assert_eq!(selected.configuration().name(), "serial-reduction-tree");
            assert_eq!(selected.version, "1.0.0");
        }
    });
}

#[test]
fn cpu_features_cannot_enable_absent_isa_or_run_disabled_simd() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;
    let host = CpuFeatures::detect();

    let none = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .cpu_features(CpuFeatures::none())
        .dispatch_mode(DispatchMode::force("add_cpu_avx2", "1.0.0"))
        .build()
        .expect("build");
    assert!(!none.cpu_features().avx2());

    none.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32, 4.0]).expect("right");
        let output = left.add(&right).expect("deferred");
        let error = output.to_vec::<f32>().expect_err("disabled avx2");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });

    // AVX-512 kernels are disabled in this release: requesting every feature cannot force one.
    assert!(!host.avx512f());
    let forced = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .cpu_features(CpuFeatures::all())
        .dispatch_mode(DispatchMode::force("add_cpu_avx512", "1.0.0"))
        .build()
        .expect("build");
    assert!(!forced.cpu_features().avx512f());
    forced.enter(|| {
        let left = Tensor::from_slice(&[1.0f32]).expect("left");
        let right = Tensor::from_slice(&[2.0f32]).expect("right");
        let output = left.add(&right).expect("deferred");
        let error = output.to_vec::<f32>().expect_err("disabled avx512");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });
}

#[test]
fn forced_simd_matches_scalar_on_widths_offset_and_tails() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;

    let host = CpuFeatures::detect();
    let widths = [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17];
    let mut names = vec!["add_cpu_scalar"];
    if host.sse2() {
        names.push("add_cpu_sse");
    }
    if host.avx2() {
        names.push("add_cpu_avx2");
    }
    if host.avx512f() {
        names.push("add_cpu_avx512");
    }

    for name in names {
        let runtime = Runtime::builder()
            .cpu_features(CpuFeatures::ALL)
            .dispatch_trace_limit(64)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .expect("build");

        runtime.enter(|| {
            for width in widths {
                let values: Vec<f32> = (0..width).map(|index| index as f32 * 0.25).collect();
                let left = Tensor::from_slice(&values).expect("left");
                let right = Tensor::from_slice(&values).expect("right");
                let out = left.add(&right).expect("add").to_vec::<f32>().expect("v");
                let expected: Vec<f32> = values.iter().map(|value| value + value).collect();
                assert_eq!(out, expected, "{name} width {width}");
            }

            let storage: Vec<f32> = (0..17).map(|index| index as f32).collect();
            let base = Tensor::from_slice(&storage).expect("base");
            let sliced = base.slice(0, crate::SliceRange::new(1, 17)).expect("slice");
            let out = sliced
                .add(&sliced)
                .expect("offset add")
                .to_vec::<f32>()
                .expect("values");
            let expected: Vec<f32> = (1..17).map(|index| (index as f32) * 2.0).collect();
            assert_eq!(out, expected, "{name} offset");

            assert_eq!(
                runtime.selected_paths().last().map(|id| id.name),
                Some(name)
            );
        });
    }
}

#[test]
fn forced_matmul_specialists_handle_tiles_empty_k_and_batch() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;

    let host = CpuFeatures::detect();
    let mut names = vec!["matmul_cpu_scalar"];
    if host.sse2() {
        names.push("matmul_cpu_sse");
    }
    if host.avx2() {
        names.push("matmul_cpu_avx2");
    }
    if host.avx512f() {
        names.push("matmul_cpu_avx512");
    }

    for name in names {
        let runtime = Runtime::builder()
            .cpu_features(CpuFeatures::ALL)
            .dispatch_trace_limit(16)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .expect("build");

        runtime.enter(|| {
            let left =
                Tensor::from_iter((0..85).map(|index| index as f32 * 0.1), &[5, 17]).expect("left");
            let right = Tensor::from_iter((0..153).map(|index| index as f32 * 0.05), &[17, 9])
                .expect("right");
            let out = left.matmul(&right).expect("gemm");
            assert_eq!(out.shape(), &[5, 9]);
            assert_eq!(out.numel(), 45);
            let actual = out.to_vec::<f32>().expect("execute nonempty matmul");

            for row in 0..5 {
                for col in 0..9 {
                    let expected = (0..17).fold(0.0f32, |acc, inner| {
                        ((row * 17 + inner) as f32 * 0.1)
                            .mul_add((inner * 9 + col) as f32 * 0.05, acc)
                    });
                    assert_eq!(actual[row * 9 + col].to_bits(), expected.to_bits());
                }
            }

            let empty = Tensor::zeros(&[4, 0])
                .expect("empty left")
                .matmul(&Tensor::zeros(&[0, 6]).expect("empty right"))
                .expect("empty k");
            assert_eq!(empty.to_vec::<f32>().expect("zeros"), vec![0.0; 24]);

            assert_eq!(
                runtime.selected_paths().last().map(|id| id.name),
                Some(name)
            );
        });
    }

    if host.sse2() {
        let automatic = Runtime::builder()
            .dispatch_trace_limit(1)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .build()
            .expect("automatic");

        // Live operands share no panel, so an AVX2 team may claim whole matrices of a batch.
        // Packed panels meet at barriers for every matrix, which one matrix's work cannot
        // repay, so every other kernel stays serial.
        for (batch, rows, k, columns) in [(16, 8, 512, 128), (16, 128, 32, 128)] {
            automatic.clear_selected_paths();

            let values = automatic.enter(|| {
                let left = Tensor::ones(&[batch, rows, k]).expect("batched left");
                let right = Tensor::ones(&[k, columns]).expect("broadcast right");
                let output = left.matmul(&right).expect("batched gemm");
                assert_eq!(output.shape(), &[batch, rows, columns]);
                output.to_vec::<f32>().expect("values")
            });

            assert!(
                values
                    .iter()
                    .all(|value| value.to_bits() == (k as f32).to_bits())
            );

            let path = automatic.selected_paths()[0];
            let widest = if path.name == "matmul_cpu_avx2" { 4 } else { 1 };
            assert!(
                path.workers() <= widest,
                "{} workers for {batch}x{rows}x{k}x{columns}",
                path.workers()
            );
            assert_eq!(
                path.estimated_flops(),
                (2 * batch * rows * k * columns) as u64
            );
        }
    }
}
