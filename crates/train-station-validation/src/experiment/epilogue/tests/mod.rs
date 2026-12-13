use train_station::runtime::CpuExecutionOptions;
use train_station::{Runtime, Tensor, no_grad};

#[test]
fn fused_epilogue_selects_its_body_and_matches_linear_bits_without_gradient_tracking() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        runtime.with_dispatch_trace(256, || {
            let _guard = no_grad();
            for rows in [1, 256] {
                let input = Tensor::from_iter(
                    (0..rows * 64).map(|i| (i % 17) as f32 / 8.0 - 1.0),
                    &[rows, 64],
                )
                .unwrap();
                let weight =
                    Tensor::from_iter((0..4096).map(|i| (i % 13) as f32 / 16.0 - 0.25), &[64, 64])
                        .unwrap();
                let bias =
                    Tensor::from_iter((0..64).map(|i| (i % 7) as f32 / 8.0 - 0.5), &[64]).unwrap();

                let expected = super::apply(&input, &weight, &bias)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();

                runtime.clear_selected_paths();
                let result =
                    super::with_fusion(&runtime, || super::apply(&input, &weight, &bias)).unwrap();

                assert!(!result.tracks_grad());
                let actual = result.to_vec::<f32>().unwrap();
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );

                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "structured_matmul_relu"),
                    "rows={rows}"
                );
            }
        })
    });
}
