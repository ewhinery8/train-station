use super::super::LogSoftmaxStatistics;
use crate::runtime::CpuExecutionOptions;
use crate::{BuiltinCpuProvider, Runtime, Tensor};
#[test]
fn every_actual_compact_log_softmax_configuration_keeps_split_normalizers() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        for extent in [0, 1, 7, 15, 16, 17, 1023, 1024, 1025, 8193] {
            let source = Tensor::from_iter(
                (0..extent * 4).map(|index| (index % 17) as f32 * 0.25 - 0.75),
                &[extent, 4],
            )
            .unwrap()
            .transpose(0, 1)
            .unwrap();
            let packed = source.contiguous().unwrap();
            crate::kernel::verify_multi_output(&runtime, &LogSoftmaxStatistics::new(1), &[source]);
            crate::kernel::verify_multi_output(&runtime, &LogSoftmaxStatistics::new(1), &[packed]);
        }
    });
}
