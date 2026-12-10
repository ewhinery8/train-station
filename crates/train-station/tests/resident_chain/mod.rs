//! D7 keeps the synchronous CUDA incumbent until paired timing and peak in-flight
//! backing measurements justify dependency admission. Counters here distinguish
//! actual native waits from launch counts; they never select a schedule.
use std::sync::Arc;

use train_station::cuda::CudaProbe;
use train_station::{Choice, CompileOptions, SpecializationPolicy, Tensor};

use crate::fused_support::{
    HEADLINE, assert_same, bits, chain, columns, expected, observed_rig, on, served,
};

#[test]
fn resident_chain_counts_host_waits() {
    for count in [1, (1 << 20) + 3] {
        for repetitions in [1, 4] {
            let native = CudaProbe::new();
            let rig = observed_rig(Arc::clone(&native));
            rig.runtime.enter(|| {
                let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
                let fused = rig.runtime.compile(&definition, served(1)).unwrap();
                let ordinary = rig
                    .runtime
                    .compile(
                        &definition,
                        CompileOptions::new().policy(SpecializationPolicy::Disabled),
                    )
                    .unwrap();
                let columns = columns(3, count, 7);
                let inputs: Vec<Tensor> = columns
                    .iter()
                    .map(|column| on(&rig.device, column))
                    .collect();

                for input in &inputs {
                    input.eval().unwrap();
                }

                let operands = [&inputs[0], &inputs[1], &inputs[2]];
                let want: Vec<u32> = (0..count)
                    .map(|row| {
                        expected(
                            HEADLINE,
                            &[columns[0][row], columns[1][row], columns[2][row]],
                        )
                    })
                    .collect();

                assert_eq!(
                    fused.explain(&operands).unwrap().choice(),
                    Choice::Variant(0)
                );
                for (compiled, kernels) in [(&ordinary, 2), (&fused, 1)] {
                    let before = (native.launches(), native.host_waits(), rig.probe.launches());
                    for _ in 0..repetitions {
                        let launches = native.launches();
                        let waits = native.host_waits();
                        let output = compiled.apply(&operands).unwrap();
                        output[0].eval().unwrap();

                        assert_eq!(native.launches() - launches, kernels);
                        assert_eq!(native.host_waits() - waits, kernels);

                        let completed = native.host_waits();
                        output[0].eval().unwrap();
                        assert_eq!(native.host_waits(), completed, "eval reuses completion");
                        assert_same(&bits(&output[0], &rig.runtime), &want, "resident chain");
                        assert_eq!(native.launches() - launches, kernels, "readback is a copy");
                        assert_eq!(
                            native.host_waits() - completed,
                            1,
                            "explicit readback waits"
                        );
                    }

                    assert_eq!(native.launches() - before.0, kernels * repetitions);
                    assert_eq!(native.host_waits() - before.1, (kernels + 1) * repetitions);
                    assert_eq!(
                        rig.probe.launches() - before.2,
                        usize::from(kernels == 1) * repetitions,
                        "only the fused path launches generated code"
                    );
                }
            });

            assert_eq!(rig.probe.failed(), 0);
            let completed = (native.launches(), native.host_waits());

            drop(rig);
            assert_eq!((native.launches(), native.host_waits()), completed);
        }
    }
}
