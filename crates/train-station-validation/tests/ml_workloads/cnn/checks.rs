//! Boundary observations, reference derivative checks and planted faults.
use train_station::{ConvOptions, ConvPadding, Tensor};
use train_station_examples::layers::Activation;
use train_station_validation::correctness::oracle::gamma_d;
use train_station_validation::ml_workload::{ConvLayer, Workload};

use super::{batch, floats, independent, update};
use crate::budget::{A_PRIORI_C, Packs, judge};
use crate::cnn_math::Map;

fn tensor(map: &Map) -> Tensor {
    Tensor::from_slice(
        &map.values
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>(),
    )
    .unwrap()
    .reshape(&map.shape)
    .unwrap()
}

fn actual_convolution(input: &Tensor, layer: ConvLayer, parameters: (&Tensor, &Tensor)) -> Tensor {
    input
        .conv2d(
            parameters.0,
            Some(parameters.1),
            ConvOptions::new()
                .with_stride([layer.stride; 2])
                .with_padding(ConvPadding::Zeros([layer.padding; 2]))
                .with_dilation([layer.dilation; 2])
                .with_groups(layer.groups),
        )
        .unwrap()
}

fn boundary_matches((actual, reference): (&[f32], &[f64]), depth: u64) -> bool {
    if actual.len() != reference.len() {
        return false;
    }

    let scale = reference
        .iter()
        .fold(0.0f64, |scale, value| scale.max(value.abs()));
    let bound = A_PRIORI_C * gamma_d(depth).unwrap() * scale;
    actual
        .iter()
        .zip(reference)
        .all(|(&value, &reference)| (f64::from(value) - reference).abs() <= bound)
}

#[test]
fn independent_cnn_checker_rejects_every_update_group_and_convolution_option_fault() {
    let mut checked = 0;

    for row in crate::rows::rows()
        .into_iter()
        .filter(|row| !row.invariance_only && matches!(&row.spec.workload, Workload::Cnn(_)))
    {
        checked += 1;
        let data = crate::data::generate(&row.spec, crate::rows::SEEDS[0], row.plan);
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|&value| value as f32).collect();
        let layout = row.spec.layout();

        let baseline = judge(
            &layout,
            Packs {
                candidate: &exact,
                reference: &exact,
                shadow: &expected,
            },
            A_PRIORI_C,
        );

        assert_eq!(baseline.candidate_failures(), 0, "{} baseline", row.name);
        assert_eq!(baseline.reference_failures(), 0, "{} baseline", row.name);
        let mut offset = 0;
        for segment in &layout {
            for element in 0..if segment.group.is_exact() {
                segment.len
            } else {
                1
            } {
                let mut bad = exact.clone();
                bad[offset + element] += 1.0;

                let verdict = judge(
                    &layout,
                    Packs {
                        candidate: &bad,
                        reference: &bad,
                        shadow: &expected,
                    },
                    A_PRIORI_C,
                );

                assert!(
                    verdict.candidate_failures() > 0 && verdict.reference_failures() > 0,
                    "{} step{} {:?}",
                    row.name,
                    segment.step,
                    segment.group
                );
            }

            offset += segment.len;
        }
    }

    assert_eq!(checked, 8, "all eight CNN parity rows");

    let row = crate::rows::rows()
        .into_iter()
        .find(|row| row.name == "cnn_include_pad")
        .unwrap();
    let data = crate::data::generate(&row.spec, crate::rows::SEEDS[0], row.plan);
    let expected = independent(&row.spec, &data);

    for option in 0..3 {
        let mut faulty = row.spec.clone();
        let Workload::Cnn(body) = &mut faulty.workload else {
            unreachable!()
        };

        match option {
            0 => {
                body.conv2.dilation = 2;
                body.conv2.padding = 2;
            }
            1 => {
                body.conv1.dilation = 1;
                body.conv1.padding = 0;
            }
            _ => body.residual = false,
        }

        // Preserve external geometry while replacing only the named mechanism.
        let bad = independent(&faulty, &data);
        let bad: Vec<_> = bad.iter().map(|&value| value as f32).collect();
        let exact: Vec<_> = expected.iter().map(|&value| value as f32).collect();

        assert!(
            bad.len() != exact.len()
                || judge(
                    &row.spec.layout(),
                    Packs {
                        candidate: &bad,
                        reference: &bad,
                        shadow: &expected
                    },
                    A_PRIORI_C
                )
                .candidate_failures()
                    > 0
        );
    }
}

#[test]
fn cnn_convolution_activation_and_residual_boundaries_match_scalar_equations() {
    for row in crate::rows::rows()
        .into_iter()
        .filter(|row| !row.invariance_only && matches!(&row.spec.workload, Workload::Cnn(_)))
    {
        let Workload::Cnn(body) = &row.spec.workload else {
            unreachable!()
        };

        let data = crate::data::generate(&row.spec, crate::rows::SEEDS[0], row.plan);
        let mut parameters: Vec<_> = (0..6).map(|index| floats(&data, index)).collect();
        let mut velocity: Vec<_> = parameters
            .iter()
            .map(|parameter| vec![0.0; parameter.len()])
            .collect();

        for step in 0..row.spec.steps {
            let input = Map::new(
                [body.batch, body.input_channels, body.height, body.width],
                floats(&data, 6 + 2 * step),
            );

            let expected = batch(
                body,
                &parameters,
                (input.clone(), &floats(&data, 7 + 2 * step)),
            );

            let tensors: Vec<_> = parameters
                .iter()
                .zip(body.parameter_shapes())
                .map(|(parameter, (_, shape))| {
                    Tensor::from_slice(
                        &parameter
                            .iter()
                            .map(|&value| value as f32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap()
                    .reshape(&shape)
                    .unwrap()
                })
                .collect();

            let first = actual_convolution(&tensor(&input), body.conv1, (&tensors[0], &tensors[1]));
            let hidden = first.tanh().unwrap();
            let maximum = &expected.boundaries[2];
            let second =
                actual_convolution(&tensor(maximum), body.conv2, (&tensors[2], &tensors[3]));
            let activated = Activation::Gelu.apply(&second).unwrap();
            let residual = if body.residual {
                activated.add(&tensor(maximum)).unwrap()
            } else {
                activated.clone()
            };

            for (index, actual) in [
                (0, first),
                (1, hidden),
                (3, second),
                (4, activated),
                (5, residual),
            ] {
                let values = actual.to_vec::<f32>().unwrap();
                let reference = &expected.boundaries[index].values;
                assert_eq!(
                    values.len(),
                    reference.len(),
                    "{} boundary{index}",
                    row.name
                );

                let first_depth =
                    body.input_channels / body.conv1.groups * body.conv1.kernel.pow(2) + 4;
                let depth = if index <= 1 {
                    first_depth
                } else {
                    first_depth
                        + body.conv1.out_channels / body.conv2.groups * body.conv2.kernel.pow(2)
                        + 4
                } as u64;

                assert!(
                    boundary_matches((&values, reference), depth),
                    "{} step{step} boundary{index}",
                    row.name
                );

                let mut faulty = values.clone();
                faulty[0] += 1.0;
                assert!(
                    !boundary_matches((&faulty, reference), depth),
                    "{} boundary{index} fault",
                    row.name
                );
            }

            update(&mut parameters, &mut velocity, (&expected.gradients, body));
        }
    }
}

#[test]
fn independent_cnn_reverse_equations_match_smooth_finite_differences() {
    let mut body =
        crate::rows::cnn(train_station_examples::layers::pooling::AverageDivisor::IncludePad);
    body.batch = 1;
    body.height = 4;
    body.width = 4;
    body.conv1 = ConvLayer {
        out_channels: 4,
        kernel: 1,
        stride: 1,
        padding: 0,
        dilation: 1,
        groups: 2,
    };
    body.conv2 = ConvLayer {
        groups: 4,
        ..body.conv1
    };
    body.max_pool = train_station_validation::ml_workload::PoolLayer {
        size: 2,
        step: 2,
        border: 0,
    };
    body.avg_pool = train_station_validation::ml_workload::PoolLayer {
        size: 1,
        step: 1,
        border: 0,
    };

    let row = crate::rows::network_row("cnn_finite_difference", Workload::Cnn(body));
    let Workload::Cnn(body) = &row.spec.workload else {
        unreachable!()
    };

    let data = crate::data::generate(&row.spec, crate::rows::SEEDS[0], row.plan);
    let parameters: Vec<_> = (0..6).map(|index| floats(&data, index)).collect();
    let input = Map::new(
        [body.batch, body.input_channels, body.height, body.width],
        floats(&data, 6),
    );
    let target = floats(&data, 7);
    let expected = batch(body, &parameters, (input.clone(), &target));

    let delta = 1e-5;

    for (parameter_index, gradient) in expected.gradients.iter().enumerate() {
        for (element, &gradient) in gradient.iter().enumerate() {
            let mut point = parameters.clone();
            point[parameter_index][element] += delta;
            let plus = batch(body, &point, (input.clone(), &target)).loss;
            point[parameter_index][element] -= 2.0 * delta;
            let minus = batch(body, &point, (input.clone(), &target)).loss;
            let numeric = (plus - minus) / (2.0 * delta);

            assert!(
                (gradient - numeric).abs() <= 1e-7 * (1.0 + gradient.abs()),
                "parameter{parameter_index} element{element}"
            );
        }
    }

    for (element, &gradient) in expected.input_gradient.iter().enumerate() {
        let mut point = input.clone();
        point.values[element] += delta;
        let plus = batch(body, &parameters, (point.clone(), &target)).loss;
        point.values[element] -= 2.0 * delta;
        let minus = batch(body, &parameters, (point, &target)).loss;
        let numeric = (plus - minus) / (2.0 * delta);

        assert!(
            (gradient - numeric).abs() <= 1e-7 * (1.0 + gradient.abs()),
            "input element{element}"
        );
    }
}
