//! Query the split-panel kernel with the fixture's complex width and projected output.

use train_station::kernel::{ConfigurationQuery, KernelSignature};
use train_station::kernels::MatmulComplexPackedCpuKernel;
use train_station::operation::{InferredOutputs, Numerics, Operation, TensorSpec};
use train_station::ops::Matmul;
use train_station::runtime::CPU_DEVICE;

use crate::Fixture;
use crate::correctness::oracle::invariance::catalog::names_of_attr;

pub(super) fn schedules(path: &str, fixture: &Fixture, limit: u32) -> Vec<(String, u32)> {
    let Ok(inputs) = fixture.import() else {
        return Vec::new();
    };
    let [left, right] = inputs.as_slice() else {
        return Vec::new();
    };

    let attributes = Matmul::new(left.rank() == 1, right.rank() == 1);
    let specs: Vec<_> = inputs
        .iter()
        .map(|input| TensorSpec::new(input.dtype().identity(), input.layout(), CPU_DEVICE))
        .collect();
    let Ok(InferredOutputs::One(output)) = Matmul::infer(&attributes, &specs) else {
        return Vec::new();
    };
    let outputs = [TensorSpec::new(output.dtype, &output.layout, output.device)];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &specs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        limit,
    );

    match path {
        "matmul_complex_packed_cpu" => {
            names_of_attr(&MatmulComplexPackedCpuKernel::<0>, &attributes, query)
        }
        "matmul_complex_packed_sse" => {
            names_of_attr(&MatmulComplexPackedCpuKernel::<1>, &attributes, query)
        }
        "matmul_complex_packed_avx2" => {
            names_of_attr(&MatmulComplexPackedCpuKernel::<2>, &attributes, query)
        }
        _ => Vec::new(),
    }
}
