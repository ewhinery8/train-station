use crate::ops::scaled_dot_product_attention::AttentionOptions;
use crate::ops::scaled_dot_product_attention::tests::dtyped_tests::{Sample, tensor};
use crate::ops::scaled_dot_product_attention::tests::grouped_dropout::multiplier;
use crate::{
    BackwardOptions, Bf16, Bool, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures,
    Distribution, ErrorKind, F16, GeneratorState, Runtime, SliceRange, Tensor,
};

mod empty;

const KEY: GeneratorState = GeneratorState {
    seed: 51,
    counter: 7,
};

#[test]
fn zero_dropout_preserves_default_bits_and_needs_no_random_counters() {
    let query = tensor::<f32>(&[0.25, -0.5, 1.0, 0.75], &[2, 2]);
    let key = tensor::<f32>(&[0.5, -1.0, 0.0, 0.25, 1.5, 0.5], &[3, 2]);
    let value = tensor::<f32>(&[1.0, -2.0, 0.5], &[3, 1]);
    let expected = query.scaled_dot_product_attention(&key, &value).unwrap();

    let actual = query
        .scaled_dot_product_attention_with(
            &key,
            &value,
            None,
            AttentionOptions::new()
                .with_dropout_p(-0.0)
                .with_generator(GeneratorState {
                    seed: 999,
                    counter: u64::MAX,
                }),
        )
        .unwrap();

    assert_eq!(
        expected
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        actual
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn dropout_replays_the_recipe_stream_and_has_bernoulli_statistics() {
    let count = 4096;
    let query = Tensor::zeros(&[count, 1]).unwrap();
    let key = Tensor::zeros(&[1, 1]).unwrap();
    let value = tensor::<f32>(&[1.0], &[1, 1]);
    let options = AttentionOptions::new()
        .with_dropout_p(0.5)
        .with_generator(KEY);

    let actual = query
        .scaled_dot_product_attention_with(&key, &value, None, options)
        .unwrap();

    let draws = Tensor::uniform(
        &[count, 1],
        KEY,
        Distribution {
            loc: 0.0,
            scale: 1.0,
        },
    )
    .unwrap();
    let recipe = draws
        .ge(&Tensor::scalar(0.5f32).unwrap())
        .unwrap()
        .cast(&crate::F32_DTYPE)
        .unwrap()
        .div(&Tensor::scalar(0.5f32).unwrap())
        .unwrap();

    let actual = actual.to_vec::<f32>().unwrap();
    assert_eq!(actual, recipe.to_vec::<f32>().unwrap());
    let expected: Vec<_> = (0..count)
        .map(|index| multiplier(index, 0.5) as f32)
        .collect();
    assert_eq!(actual, expected);
    let kept = actual.iter().filter(|&&value| value != 0.0).count();
    assert!((1800..2300).contains(&kept), "kept {kept} of {count}");

    let repeated = query
        .scaled_dot_product_attention_with(&key, &value, None, options)
        .unwrap();
    assert_eq!(actual, repeated.to_vec::<f32>().unwrap());

    let advanced = query
        .scaled_dot_product_attention_with(
            &key,
            &value,
            None,
            options.with_generator(KEY.advance(count as u64).unwrap()),
        )
        .unwrap();
    assert_ne!(actual, advanced.to_vec::<f32>().unwrap());

    let _guard = crate::no_grad();
    assert_eq!(
        actual,
        query
            .scaled_dot_product_attention_with(&key, &value, None, options)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    );
}

#[test]
fn f64_thresholds_compare_exact_uniform_draws_before_accumulator_rounding() {
    let query = Tensor::zeros(&[257, 1]).unwrap();
    let key = Tensor::zeros(&[1, 1]).unwrap();
    let value = tensor::<f32>(&[1.0], &[1, 1]);

    for probability in [0.1, 0.5f64.next_up(), 1.0 - f64::EPSILON] {
        let actual = query
            .scaled_dot_product_attention_with(
                &key,
                &value,
                None,
                AttentionOptions::new()
                    .with_dropout_p(probability)
                    .with_generator(KEY),
            )
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        for (index, actual) in actual.into_iter().enumerate() {
            let expected = if multiplier(index, probability) == 0.0 {
                0.0
            } else {
                1.0f32 / (1.0 - probability) as f32
            };
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

fn subnormal<S: Sample>() {
    let output = tensor::<S>(&[0.0; 4], &[4, 1, 1])
        .scaled_dot_product_attention_with(
            &tensor::<S>(&[0.0], &[1, 1, 1]),
            &tensor::<S>(&[S::SUBNORMAL], &[1, 1, 1]),
            None,
            AttentionOptions::new().with_enable_gqa(true),
        )
        .unwrap();

    assert!(
        output
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .all(|value| value.bits() == S::encode(S::SUBNORMAL).bits())
    );
}

#[test]
fn grouped_singleton_heads_preserve_subnormal_values() {
    subnormal::<f32>();
    subnormal::<f64>();
    subnormal::<F16>();
    subnormal::<Bf16>();
}

#[test]
fn rejects_invalid_probabilities_heads_and_exhausted_streams_at_the_boundary() {
    let query = Tensor::zeros(&[4, 2, 1]).unwrap();
    let key = Tensor::zeros(&[2, 3, 1]).unwrap();
    let value = Tensor::zeros(&[2, 3, 1]).unwrap();

    for probability in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert_eq!(
            query
                .scaled_dot_product_attention_with(
                    &key,
                    &value,
                    None,
                    AttentionOptions::new().with_dropout_p(probability),
                )
                .map(|_| ())
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
    }

    for probability in [0.5, 1.0] {
        assert_eq!(
            query
                .scaled_dot_product_attention_with(
                    &key,
                    &value,
                    None,
                    AttentionOptions::new()
                        .with_enable_gqa(true)
                        .with_dropout_p(probability)
                        .with_generator(GeneratorState {
                            seed: 0,
                            counter: u64::MAX
                        }),
                )
                .map(|_| ())
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
    }

    for shape in [&[3, 3, 1][..], &[0, 3, 1], &[3, 1]] {
        let invalid = Tensor::zeros(shape).unwrap();
        assert_eq!(
            query
                .scaled_dot_product_attention_with(
                    &invalid,
                    &value,
                    None,
                    AttentionOptions::new().with_enable_gqa(true),
                )
                .map(|_| ())
                .unwrap_err()
                .kind(),
            ErrorKind::Shape
        );
    }

    let empty_query = Tensor::zeros(&[4, 0, 1]).unwrap();
    assert!(
        empty_query
            .scaled_dot_product_attention_with(
                &key,
                &value,
                None,
                AttentionOptions::new().with_dropout_p(f64::NAN),
            )
            .is_err()
    );
}

fn boundaries<S: Sample>() {
    let query = tensor::<S>(&[0.0; 8], &[4, 2, 1]);
    let key = tensor::<S>(&[0.0; 3], &[1, 3, 1]);
    let value = tensor::<S>(&[1.0, 2.0, 3.0], &[1, 3, 1])
        .requires_grad(true)
        .unwrap();
    let options = AttentionOptions::new()
        .with_enable_gqa(true)
        .with_generator(KEY);
    let mask = Tensor::from_iter((0..3).map(|_| Bool::from_bool(false)), &[3]).unwrap();

    for probability in [0.0, 0.5, 1.0] {
        let output = query
            .scaled_dot_product_attention_with(
                &key,
                &value,
                Some(&mask),
                options.with_dropout_p(probability),
            )
            .unwrap();
        assert!(
            output
                .to_vec::<S>()
                .unwrap()
                .into_iter()
                .all(|value| value.number() == 0.0)
        );
    }

    let output = query
        .scaled_dot_product_attention_with(&key, &value, None, options.with_dropout_p(1.0))
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<S>(
                &[0.5, -0.75, 1.25, -0.125].repeat(2),
                &[4, 2, 1],
            )),
            retain: false,
        })
        .unwrap();

    assert!(query.grad().is_none());
    assert!(key.grad().is_none());
    assert!(
        value
            .grad()
            .unwrap()
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .all(|value| value.number() == 0.0)
    );

    let empty_key = tensor::<S>(&[], &[1, 0, 1]);
    let empty_value = tensor::<S>(&[], &[1, 0, 1]);
    let output = query
        .scaled_dot_product_attention_with(
            &empty_key,
            &empty_value,
            None,
            options.with_dropout_p(0.5),
        )
        .unwrap();

    assert_eq!(output.shape(), [4, 2, 1]);
    assert!(
        output
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .all(|value| value.number() == 0.0)
    );

    let zero_depth = tensor::<S>(&[], &[4, 2, 0]);
    let output = zero_depth
        .scaled_dot_product_attention_with(
            &tensor::<S>(&[], &[1, 3, 0]),
            &value,
            None,
            options.with_dropout_p(0.5),
        )
        .unwrap();

    assert!(
        output
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .all(|value| value.number().is_finite())
    );

    let nonfinite = tensor::<S>(&[f64::INFINITY], &[1, 1, 1]);
    let output = nonfinite
        .scaled_dot_product_attention_with(
            &tensor::<S>(&[1.0], &[1, 1, 1]),
            &tensor::<S>(&[1.0], &[1, 1, 1]),
            None,
            options.with_dropout_p(1.0),
        )
        .unwrap();

    assert!(output.to_vec::<S>().unwrap()[0].number().is_nan());
}

#[test]
fn dropout_grouped_boundaries_masks_and_requested_value_gradients() {
    boundaries::<f32>();
    boundaries::<f64>();
    boundaries::<F16>();
    boundaries::<Bf16>();
}

fn configuration_bits<S: Sample>() {
    let mut expected = None;

    for workers in [1, 2, 4] {
        for features in [
            CpuFeatures::NONE,
            CpuFeatures::ALL.with_avx2(false).with_avx512f(false),
            CpuFeatures::ALL,
        ] {
            let runtime = Runtime::builder()
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let query = tensor::<S>(
                    &[0.25, -0.5, 0.75, 0.125, -0.25, 1.0, 0.0, -0.0],
                    &[1, 4, 2, 1],
                )
                .expand(&[2, 4, 2, 1])
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let key = Tensor::from_iter(
                    (0..18).map(|index| S::encode((index % 7) as f64 * 0.125 - 0.5)),
                    &[1, 1, 18],
                )
                .unwrap()
                .slice(-1, SliceRange::new(1, 18))
                .unwrap()
                .transpose(-1, -2)
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let value = Tensor::from_iter(
                    (0..2 * 17).map(|index| S::encode((index % 5) as f64 * 0.25 - 0.5)),
                    &[2, 17, 1],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();

                let output = query
                    .scaled_dot_product_attention_with(
                        &key,
                        &value,
                        None,
                        AttentionOptions::new()
                            .with_enable_gqa(true)
                            .with_causal(true)
                            .with_dropout_p(0.25)
                            .with_generator(KEY),
                    )
                    .unwrap();
                let seed = Tensor::from_iter(
                    (0..16).map(|index| S::encode((index % 5) as f64 * 0.25 - 0.25)),
                    &[2, 4, 2, 1],
                )
                .unwrap();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                [
                    &output,
                    &query.grad().unwrap(),
                    &key.grad().unwrap(),
                    &value.grad().unwrap(),
                ]
                .iter()
                .flat_map(|tensor| tensor.to_vec::<S>().unwrap().into_iter().map(S::bits))
                .collect::<Vec<_>>()
            });

            if let Some(expected) = &expected {
                assert_eq!(&actual, expected);
            } else {
                expected = Some(actual);
            }
        }
    }
}

#[test]
fn dropout_and_grouped_views_preserve_bits_across_features_and_workers() {
    configuration_bits::<f32>();
    configuration_bits::<f64>();
    configuration_bits::<F16>();
    configuration_bits::<Bf16>();
}
