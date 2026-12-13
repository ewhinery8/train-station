use crate::kernel::DispatchMode;
use crate::{Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

fn check<H: crate::dtype::Half>() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());

    for count in [1, 3, 8] {
        // At least 256 KiB of half inputs admits four workers under the byte cap.
        let rows = 131075;
        let values: Vec<_> = (0..rows * count)
            .map(|index| H::narrow(((index % 17) as f32 - 8.0) * 0.125))
            .collect();

        // Dyadic inputs and bounded partial sums make every F32 add exact here.
        let expected: Vec<_> = (0..count)
            .map(|column| {
                H::narrow(
                    (0..rows)
                        .map(|row| f64::from(values[row * count + column].widen()))
                        .sum::<f64>() as f32,
                )
                .widen()
                .to_bits()
            })
            .collect();

        for (workers, name) in [
            (1, "serial-reduction-tree"),
            (2, "team2-reduction-tree"),
            (4, "team4-reduction-tree"),
        ] {
            if workers > limit {
                continue;
            }

            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_trace_limit(8)
                .dispatch_mode(DispatchMode::force_schedule(
                    ("sum_to_cpu", "1.0.0"),
                    (name, workers as u32),
                ))
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let source = Tensor::from_slice(&values)
                    .unwrap()
                    .reshape(&[rows, count])
                    .unwrap();
                crate::ops::shared::sum::adjoint::sum_to(&source, &[count])
                    .unwrap()
                    .to_vec::<H>()
                    .unwrap()
                    .into_iter()
                    .map(|value| value.widen().to_bits())
                    .collect::<Vec<_>>()
            });

            assert_eq!(actual, expected, "{count}/{name}");
            let paths = runtime.selected_paths();
            assert!(!paths.is_empty());
            assert!(
                paths
                    .iter()
                    .all(|path| path.isa() == crate::kernel::IsaLane::Scalar
                        && path.workers() == workers as u32)
            );
        }
    }
}

#[test]
fn half_broadcast_reduction_executes_scalar_leaf_and_complete_teams() {
    check::<F16>();
    check::<Bf16>();
}
