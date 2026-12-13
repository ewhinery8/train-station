use super::Prepared;
use crate::Fixture;
use crate::contract::GraphWords;
use crate::developer::optimizer::OptimizerProvider;
use crate::developer::optimizer::frozen_adamw::{Recipe, apply, request};
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime};

#[test]
fn prepared_adamw_resets_exact_packets_and_preserves_immutable_inputs() {
    for variant in 0..3 {
        let request = request(variant, 3).unwrap();
        let words = GraphWords::decode(request.attributes()).unwrap();
        let recipe = Recipe::decode(&words).unwrap();
        let builder = Runtime::builder()
            .cpu_execution(
                CpuExecutionOptions::new()
                    .with_max_workers(1)
                    .with_threading(CpuThreading::CallerOnly),
            )
            .install(BuiltinCpuProvider)
            .unwrap();
        let builder = if variant == 2 {
            builder
                .install(OptimizerProvider(recipe.optimizer()))
                .unwrap()
        } else {
            builder
        };
        let runtime = builder.build().unwrap();
        runtime.enter(|| {
            let inputs = Fixture::decode(request.fixture())
                .unwrap()
                .import()
                .unwrap();
            let before: Vec<_> = inputs
                .iter()
                .map(|input| input.to_vec::<f32>().unwrap())
                .collect();
            let expected = apply(&inputs, &words).unwrap().to_vec::<i64>().unwrap();

            let mut prepared = Prepared::new(&runtime, &inputs, &words).unwrap();
            assert!(prepared.observe().is_err());
            prepared.invoke(&runtime, false).unwrap();
            assert!(prepared.observe().is_err());

            for _ in 0..2 {
                prepared.reset().unwrap();
                prepared.invoke(&runtime, true).unwrap();
                assert_eq!(
                    prepared.observe().unwrap().to_vec::<i64>().unwrap(),
                    expected
                );
            }

            for (input, expected) in inputs.iter().zip(before) {
                assert_eq!(input.to_vec::<f32>().unwrap(), expected);
            }
        });
    }
}
