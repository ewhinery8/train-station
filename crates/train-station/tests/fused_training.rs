#![cfg(feature = "cuda")]
//! Tracked inputs never enter generated code: the compiled definition expands to the
//! ordinary composition, whose seeded gradients equal the CPU composition bit for bit and
//! an F64 central difference at smooth points.
mod fused_support;
use fused_support::*;
use train_station::cuda::FusedOptions;
use train_station::kernel::DispatchMode;
use train_station::plan::Choice;
use train_station::{BackwardOptions, Tensor};

fn smooth(count: usize, base: f32, step: f32) -> Vec<f32> {
    (0..count).map(|i| base + step * i as f32).collect()
}

fn leaf(values: &[f32], tracked: bool) -> Tensor {
    Tensor::from_iter(values.iter().copied(), &[values.len()])
        .unwrap()
        .requires_grad(tracked)
        .unwrap()
}

fn host_bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .host_read::<f32>()
        .unwrap()
        .as_ref()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// `(x + y) * z` in F64.
fn product(x: f64, y: f64, z: f64) -> f64 {
    (x + y) * z
}

#[test]
fn tracked_inputs_expand_and_gradients_match_the_cpu_composition_and_finite_differences() {
    let rig = rig(FusedOptions::new(), DispatchMode::automatic());
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
        let compiled = rig.runtime.compile(&definition, served(1)).unwrap();

        assert_eq!(
            compiled.report().unwrap().variants().len(),
            1,
            "generation is enabled"
        );

        let mut expanded = 0;
        for count in [5usize, 64, 1000] {
            let (xs, ys, zs) = (
                smooth(count, -3.0, 0.25),
                smooth(count, 1.5, -0.125),
                smooth(count, 0.5, 0.0625),
            );
            let seeds = smooth(count, 1.0, 0.03125);

            for mask in [
                [true, false, false],
                [false, true, false],
                [false, false, true],
                [true, true, true],
            ] {
                // CPU composition through the eager operations.
                let cpu: Vec<Tensor> = [&xs, &ys, &zs]
                    .iter()
                    .zip(mask)
                    .map(|(values, track)| leaf(values, track))
                    .collect();
                let want = cpu[0].add(&cpu[1]).unwrap().mul(&cpu[2]).unwrap();
                want.backward_with(
                    BackwardOptions::new()
                        .with_seed(leaf(&seeds, false))
                        .with_retain(false),
                )
                .unwrap();

                // Device leaves through the compiled definition.
                let up = |values: &[f32], track| {
                    let raw: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
                    on(&rig.device, &raw).requires_grad(track).unwrap()
                };

                let inputs: Vec<Tensor> = [&xs, &ys, &zs]
                    .iter()
                    .zip(mask)
                    .map(|(values, track)| up(values, track))
                    .collect();

                let launches = rig.probe.launches();
                let explained = compiled
                    .explain(&[&inputs[0], &inputs[1], &inputs[2]])
                    .unwrap();
                assert!(
                    !matches!(explained.choice(), Choice::Variant(_)),
                    "{:?}",
                    explained.choice()
                );

                rig.runtime.clear_selected_paths();
                let out = compiled
                    .apply(&[&inputs[0], &inputs[1], &inputs[2]])
                    .unwrap()
                    .remove(0);

                assert_eq!(
                    rig.probe.launches(),
                    launches,
                    "tracked calls never launch generated code"
                );
                assert!(
                    rig.runtime
                        .selected_paths()
                        .iter()
                        .all(|path| path.name != "generated_device")
                );

                assert_eq!(
                    bits(&out, &rig.runtime),
                    host_bits(&want.detach()),
                    "forward {count}"
                );

                out.backward_with(
                    BackwardOptions::new()
                        .with_seed(on(
                            &rig.device,
                            &seeds
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                        ))
                        .with_retain(false),
                )
                .unwrap();

                expanded += 1;

                for (index, name) in ["x", "y", "z"].into_iter().enumerate() {
                    if !mask[index] {
                        assert!(
                            inputs[index].grad().is_none() && cpu[index].grad().is_none(),
                            "{name}"
                        );
                        continue;
                    }

                    let device_grad = bits(&inputs[index].grad().unwrap(), &rig.runtime);
                    assert_eq!(
                        device_grad,
                        host_bits(&cpu[index].grad().unwrap()),
                        "{name} bits {count} {mask:?}"
                    );

                    // F64 central difference of the same function at the same f32 points.
                    let step = 1.0 / 1024.0;

                    for (row, &got) in device_grad.iter().enumerate() {
                        let point = [f64::from(xs[row]), f64::from(ys[row]), f64::from(zs[row])];
                        let shifted = |sign: f64| {
                            let mut shifted_point = point;
                            shifted_point[index] += sign * step;
                            product(shifted_point[0], shifted_point[1], shifted_point[2])
                        };

                        let fd =
                            (shifted(1.0) - shifted(-1.0)) / (2.0 * step) * f64::from(seeds[row]);
                        let got = f64::from(f32::from_bits(got));

                        assert!(
                            (got - fd).abs() <= 5e-7 * fd.abs() + 1e-7,
                            "{name} row {row} count {count}: {got} vs {fd}"
                        );
                    }
                }
            }
        }

        assert_eq!(expanded, 12);

        // The same artifact still serves untracked calls with generated code afterwards.
        let cols = columns(3, 64, 1);
        let plain: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();
        compiled.apply(&[&plain[0], &plain[1], &plain[2]]).unwrap();
        assert_eq!(rig.probe.launches(), 1);
    });
}

#[test]
fn resident_mul_functional_second_derivative_and_seed_device_preflight() {
    let rig = rig(FusedOptions::new(), DispatchMode::automatic());
    rig.runtime.enter(|| {
        for count in [1usize, 17, 1025] {
            let left = on(&rig.device, &vec![2.0f32.to_bits(); count])
                .requires_grad(true)
                .unwrap();
            let right = on(&rig.device, &vec![3.0f32.to_bits(); count])
                .requires_grad(true)
                .unwrap();

            let output = left.mul(&right).unwrap();
            let bad = Tensor::from_slice(&vec![1.0f32; count]).unwrap();
            let rejected = Tensor::gradients(
                &[&output],
                &[&left],
                train_station::GradientOptions::new()
                    .with_seeds(vec![bad])
                    .with_create_graph(true),
            );

            assert_eq!(
                rejected.err().unwrap().kind(),
                train_station::ErrorKind::Device
            );

            let seed = on(&rig.device, &vec![1.0f32.to_bits(); count]);
            let first = Tensor::gradients(
                &[&output],
                &[&left],
                train_station::GradientOptions::new()
                    .with_seeds(vec![seed.clone()])
                    .with_create_graph(true),
            )
            .unwrap()
            .remove(0)
            .unwrap();
            assert_eq!(bits(&first, &rig.runtime), vec![3.0f32.to_bits(); count]);

            let second = Tensor::gradients(
                &[&first],
                &[&right],
                train_station::GradientOptions::new()
                    .with_seeds(vec![seed])
                    .with_create_graph(false),
            )
            .unwrap()
            .remove(0)
            .unwrap();
            assert_eq!(bits(&second, &rig.runtime), vec![1.0f32.to_bits(); count]);

            assert!(left.grad().is_none() && right.grad().is_none());
        }

        let raw = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].map(f32::to_bits);
        let left = on(&rig.device, &raw)
            .reshape(&[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = on(&rig.device, &raw)
            .reshape(&[3, 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = left.matmul(&right).unwrap();

        let first = Tensor::gradients(
            &[&output],
            &[&left],
            train_station::GradientOptions::new()
                .with_seeds(vec![
                    on(&rig.device, &[1.0f32.to_bits(); 4])
                        .reshape(&[2, 2])
                        .unwrap(),
                ])
                .with_create_graph(true),
        )
        .unwrap()
        .remove(0)
        .unwrap();

        assert_eq!(
            bits(&first, &rig.runtime),
            [3.0f32, 7.0, 11.0, 3.0, 7.0, 11.0].map(f32::to_bits)
        );

        let second = Tensor::gradients(
            &[&first],
            &[&right],
            train_station::GradientOptions::new()
                .with_seeds(vec![on(&rig.device, &raw).reshape(&[2, 3]).unwrap()])
                .with_create_graph(false),
        )
        .unwrap()
        .remove(0)
        .unwrap();

        assert_eq!(
            second
                .to_device(rig.runtime.cpu_device().unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [5.0f32, 5.0, 7.0, 7.0, 9.0, 9.0]
        );

        assert!(left.grad().is_none() && right.grad().is_none());
    });
}
