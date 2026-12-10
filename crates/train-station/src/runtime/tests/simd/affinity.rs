use crate::Tensor;
use crate::error::ErrorKind;
use crate::runtime::{BuiltinCpuProvider, Runtime};

#[test]
fn forced_div_nonzero_matches_scalar_and_zero_is_ieee() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuFeatures;

    let host = CpuFeatures::detect();
    let widths = [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17];

    let mut names = vec!["div_cpu_scalar"];
    if host.sse2() {
        names.push("div_cpu_sse");
    }
    if host.avx2() {
        names.push("div_cpu_avx2");
    }
    if host.avx512f() {
        names.push("div_cpu_avx512");
    }

    for name in names {
        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_trace_limit(64)
            .install(BuiltinCpuProvider)
            .expect("builtin")
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .expect("build");

        runtime.enter(|| {
            for width in widths {
                let left_vals: Vec<f32> = (0..width).map(|index| index as f32 * 0.25).collect();
                let right_vals: Vec<f32> = (0..width)
                    .map(|index| (index as f32 + 1.0) * 0.25)
                    .collect();
                let left = Tensor::from_slice(&left_vals).expect("left");
                let right = Tensor::from_slice(&right_vals).expect("right");
                let out = left.div(&right).expect("div").to_vec::<f32>().expect("v");
                let expected: Vec<f32> = left_vals
                    .iter()
                    .zip(&right_vals)
                    .map(|(left, right)| left / right)
                    .collect();
                assert_eq!(out, expected, "{name} width {width}");
            }

            let storage: Vec<f32> = (0..17).map(|index| (index as f32) + 1.0).collect();
            let base = Tensor::from_slice(&storage).expect("base");
            let sliced = base.slice(0, crate::SliceRange::new(1, 17)).expect("slice");
            let out = sliced
                .div(&sliced)
                .expect("offset div")
                .to_vec::<f32>()
                .expect("values");
            assert_eq!(out, vec![1.0; 16], "{name} offset");

            let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).expect("left");
            let right = Tensor::from_slice(&[1.0f32, 0.0, 1.0, 1.0]).expect("right");
            // A zero divisor is the IEEE quotient, not an error.
            let out = left
                .div(&right)
                .expect("div")
                .to_vec::<f32>()
                .expect("values");
            assert_eq!(out, [1.0, f32::INFINITY, 3.0, 4.0], "{name} /0");

            let neg_zero = Tensor::from_slice(&[-0.0f32]).expect("neg zero");
            let out = Tensor::from_slice(&[1.0f32])
                .expect("one")
                .div(&neg_zero)
                .expect("div")
                .to_vec::<f32>()
                .expect("values");
            assert_eq!(out, [f32::NEG_INFINITY], "{name} /-0");

            assert_eq!(
                runtime.selected_paths().last().map(|id| id.name),
                Some(name)
            );
        });
    }
}

#[test]
fn avx2_without_fma_refuses_matmul_fma_kernel() {
    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, CpuFeatures};

    let host = CpuFeatures::detect();
    if !host.avx2() {
        return;
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_features(host.with_fma(false))
        .dispatch_mode(DispatchMode::force("matmul_cpu_avx2", "1.0.0"))
        .build()
        .unwrap();

    assert!(runtime.cpu_features().avx2());
    assert!(!runtime.cpu_features().fma());

    runtime.enter(|| {
        let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let right = Tensor::from_iter([1.0f32, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let output = left.matmul(&right).unwrap();

        let error = output.to_vec::<f32>().expect_err("fma kernel ineligible");
        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert!(error.to_string().contains("ineligible"));
    });
}

#[test]
fn contraction_negative_zero_is_preserved() {
    use crate::kernel::DispatchMode;
    use crate::runtime::BuiltinCpuProvider;

    let host = crate::runtime::CpuFeatures::detect();
    let mut names = vec!["matmul_cpu_scalar"];
    if host.sse2() {
        names.push("matmul_cpu_sse");
    }
    if host.avx2() && host.fma() {
        names.push("matmul_cpu_avx2");
    }

    let value = f32::from_bits(0x8000_0001);
    for name in names {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .build()
            .unwrap();

        runtime.enter(|| {
            // A chain keeps the negative zero of its one underflowing product.
            let left = Tensor::from_iter([value], &[1, 1]).unwrap();
            let right = Tensor::from_iter([0.5f32, 0.5], &[1, 2]).unwrap();
            let bits: Vec<u32> = left
                .matmul(&right)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits, [0x8000_0000; 2], "{name}");

            // One output column is the sum tree, whose absent lanes add nothing.
            let column = Tensor::from_iter([0.5f32], &[1, 1]).unwrap();
            let bits = left.matmul(&column).unwrap().to_vec::<f32>().unwrap()[0].to_bits();
            assert_eq!(bits, 0x8000_0000, "{name}");
        });
    }
}

#[test]
fn pack_capacity_padding_does_not_flip_negative_zero() {
    // Counterexample for padded-K: an extra fma(0,0,−0) yields +0.
    let neg_zero = f32::from_bits(0x8000_0000);
    let flipped = 0.0f32.mul_add(0.0, neg_zero);
    assert_eq!(
        flipped.to_bits(),
        0,
        "checker class: fma(0,0,−0) → +0 so padded K would be visible"
    );

    let value = f32::from_bits(0x8000_0001);
    let expected = value.mul_add(0.5, 0.0).to_bits();
    assert_eq!(expected, 0x8000_0000);

    use crate::kernel::DispatchMode;
    use crate::runtime::BuiltinCpuProvider;

    let host = crate::runtime::CpuFeatures::detect();
    if !(host.avx2() && host.fma()) {
        return;
    }

    // K=1 so a logical chain has one FMA; spare pack capacity must not add fma(0,0,−0).
    // M×N meets should_pack (flops ≥ 64³×2) so SharedPanel is enumerated.
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force_schedule(
            ("matmul_cpu_avx2", "1.0.0"),
            ("serial-mnk-avx2-6x16-packed", 1),
        ))
        .build()
        .unwrap();

    runtime.enter(|| {
        let mut left = vec![0.0f32; 512];
        left[0] = value;
        let mut right = vec![0.0f32; 512];
        right[0] = 0.5;

        let left_tensor = Tensor::from_iter(left, &[512, 1]).unwrap();
        let right_tensor = Tensor::from_iter(right, &[1, 512]).unwrap();

        let out = left_tensor
            .matmul(&right_tensor)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(
            out[0].to_bits(),
            expected,
            "packed path must not FMA spare K"
        );
    });
}
