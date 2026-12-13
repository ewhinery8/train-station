use train_station::kernel::DispatchMode;
use train_station::{BuiltinCpuProvider, Runtime};

use crate::Fixture;
use crate::correctness::dtype_f64::{Operand, family_cases, fixture};
use crate::worker::{CandidateCall, CandidateRegistry};

fn verify(fixture: &Fixture) -> usize {
    let imported = fixture.import().unwrap();
    let expected: Vec<_> = imported[1]
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();

    let configs = super::force_configs(fixture, 4).unwrap();
    assert!(!configs.is_empty());

    let mut vectors = 0;
    for config in configs.into_iter().filter(|config| config.available) {
        let vector = config.name.ends_with("_sse") || config.name.ends_with("_avx2");
        if vector {
            assert!(config.configuration.is_some());
            vectors += 1;
        }

        let mode = if let Some(configuration) = &config.configuration {
            DispatchMode::force_schedule(
                (&config.name, &config.version),
                (configuration, config.workers.unwrap()),
            )
        } else {
            DispatchMode::force(&config.name, &config.version)
        };

        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_trace_limit(4096)
            .dispatch_mode(mode)
            .build()
            .unwrap();

        runtime.enter(|| {
            let inputs = fixture.import().unwrap();
            let output = CandidateRegistry::seed()
                .unwrap()
                .invoke(CandidateCall {
                    name: "copy_f64",
                    version: "1.0.0",
                    attributes: &[],
                    inputs: &inputs,
                })
                .unwrap();

            let bits: Vec<_> = output[0]
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect();

            assert_eq!(bits, expected, "{}", config.name);
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == config.name)
            );
        });
    }

    vectors
}

#[test]
fn transposed_and_expanded_copy_schedules_execute_with_their_actual_layouts() {
    let cases = family_cases("copy_f64").unwrap();
    let mut checked = 0;
    for case in cases
        .iter()
        .filter(|case| matches!(case.scenario.as_str(), "view" | "expanded"))
    {
        verify(&case.fixture);
        checked += 1;
    }

    assert_eq!(checked, 4);
}

#[test]
fn eligible_register_tiles_remain_listed_and_preserve_all_value_bits() {
    let mut values: Vec<_> = (0..4096).map(|index| index as f64).collect();
    for (slot, word) in values.iter_mut().zip([
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        1,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff8_1234_5678_9abc,
    ]) {
        *slot = f64::from_bits(word);
    }

    let fixture = fixture(&[
        Operand::wide("dest", &[4096], vec![0.0; 4096]),
        Operand::wide("source", &[64, 64], values).transposed(),
    ])
    .unwrap();
    let vectors = verify(&fixture);

    if train_station::runtime::CpuFeatures::detect().sse2() {
        assert!(vectors > 0);
    }
}
