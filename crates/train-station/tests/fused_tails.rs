#![cfg(feature = "cuda")]
//! Compile floors, exact variants across tail-elision geometries, and finite mul-then-add
//! chains where a contracting instruction form would change bits.
mod fused_support;
use fused_support::*;
use train_station::Tensor;
use train_station::cuda::FusedOptions;
use train_station::kernel::DispatchMode;
use train_station::operation::TensorSpec;
use train_station::plan::{
    Choice, CompileOptions, MissReason, Specialization, SpecializationPolicy, VariantKind,
};

#[test]
fn compile_minimum_guards_empty_tiny_and_boundary_calls_without_changing_results() {
    let rig = single_rig();
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
        let default = rig
            .runtime
            .compile(&definition, CompileOptions::new())
            .unwrap();
        let explicit = rig.runtime.compile(&definition, served(1)).unwrap();

        let disabled = rig
            .runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        for (compiled, minimum) in [(&default, 1024), (&explicit, 1)] {
            let report = compiled.report().unwrap();
            assert_eq!(report.variants().len(), 1);
            assert_eq!(report.variants()[0].floor(), minimum);

            for count in [0, 1, 17, 1023, 1024, 1025] {
                let columns = columns(3, count, minimum);
                let inputs: Vec<Tensor> = columns
                    .iter()
                    .map(|column| on(&rig.device, column))
                    .collect();
                let refs = [&inputs[0], &inputs[1], &inputs[2]];

                let admitted = count >= minimum;
                let explained = compiled.explain(&refs).unwrap();
                assert_eq!(
                    explained.choice(),
                    if admitted {
                        Choice::Variant(0)
                    } else {
                        Choice::Fallback
                    },
                    "minimum {minimum}, count {count}"
                );
                assert_eq!(
                    explained.miss(),
                    if count == 0 {
                        Some(MissReason::Empty)
                    } else if admitted {
                        None
                    } else {
                        Some(MissReason::BelowMinimum)
                    }
                );

                let launches = rig.probe.launches();
                let output = compiled.apply(&refs).unwrap().remove(0);
                assert_eq!(output.device().identity(), rig.device.identity());
                assert_eq!(rig.probe.launches(), launches + usize::from(admitted));

                let expected: Vec<u32> = (0..count)
                    .map(|row| {
                        expected(
                            HEADLINE,
                            &[columns[0][row], columns[1][row], columns[2][row]],
                        )
                    })
                    .collect();

                assert_same(&bits(&output, &rig.runtime), &expected, "compile minimum");
                let ordinary = disabled.apply(&refs).unwrap();
                assert_same(
                    &bits(&ordinary[0], &rig.runtime),
                    &expected,
                    "ordinary device",
                );
                assert_eq!(rig.probe.launches(), launches + usize::from(admitted));
            }
        }

        assert_eq!(rig.probe.generated(), 2, "binding never regenerates code");
        assert_eq!(rig.probe.failed(), 0);
    });

    drop(rig.runtime);
    assert_eq!(rig.probe.modules_live(), 0);
}

#[test]
fn exact_variants_cover_elided_and_partial_tails_for_every_geometry() {
    // Counts that divide block * width, divide only width, and leave a partial thread.
    let counts = [
        1usize, 3, 4, 5, 8, 37, 128, 256, 257, 1000, 1024, 1032, 2048, 4097, 5000,
    ];

    for (block, width) in [(256, 4), (128, 8), (512, 2), (256, 1), (1024, 4)] {
        let options = FusedOptions::new().with_block(block).with_width(width);
        let rig = rig(options, DispatchMode::automatic());

        rig.runtime.enter(|| {
            for steps in [HEADLINE, MUL_ADD] {
                let definition = chain(&rig.runtime, rig.device.identity(), (1, steps));

                for count in counts {
                    let spec = TensorSpec::new(
                        train_station::F32_DTYPE.identity(),
                        train_station::tensor::Layout::from_shape(&[count], 4).unwrap(),
                        rig.device.identity(),
                    );
                    let exact =
                        Specialization::Exact(Box::from([spec.clone(), spec.clone(), spec]));

                    let compiled = rig
                        .runtime
                        .compile(&definition, served(1).specialize(exact))
                        .unwrap();

                    assert_eq!(
                        compiled.report().unwrap().variants()[0].kind(),
                        VariantKind::Exact
                    );

                    let cols = columns(3, count, count);
                    let inputs: Vec<Tensor> =
                        cols.iter().map(|column| on(&rig.device, column)).collect();
                    let refs = [&inputs[0], &inputs[1], &inputs[2]];

                    assert_eq!(
                        compiled.explain(&refs).unwrap().choice(),
                        Choice::Variant(0)
                    );

                    let before = rig.probe.launches();
                    let out = compiled.apply(&refs).unwrap();
                    assert_eq!(rig.probe.launches(), before + 1);
                    assert_eq!(rig.probe.selected_width(), width_for(options, count, true));

                    let want: Vec<u32> = (0..count)
                        .map(|row| expected(steps, &[cols[0][row], cols[1][row], cols[2][row]]))
                        .collect();
                    let got = bits(&out[0], &rig.runtime);
                    assert_same(&got, &want, &format!("{block}x{width} count {count}"));
                }
            }
        });
    }
}

#[test]
fn finite_mul_then_add_chains_keep_two_roundings_where_a_contracting_form_differs() {
    // Random finite operands where a*b+c rounded once differs from two roundings in about
    // 8% of rows (see the in-crate contraction control): any fma/mad would show here.
    let rig = default_rig();
    rig.runtime.enter(|| {
        let mix = |salt: u32, row: usize| {
            let mixed = (row as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(salt.wrapping_mul(40503));
            (1.0 + f32::from_bits(0x3f80_0000 | (mixed >> 9)) * 0.37
                - f32::from_bits(0x3f80_0000 | ((mixed ^ salt) >> 9)))
            .to_bits()
        };

        for steps in [MUL_ADD, MUL_MUL_ADD] {
            let compiled = rig
                .runtime
                .compile(
                    &chain(&rig.runtime, rig.device.identity(), (1, steps)),
                    served(1),
                )
                .unwrap();

            for count in [5000usize, 65_537] {
                let cols: Vec<Vec<u32>> = (0..operands(steps) as u32)
                    .map(|salt| (0..count).map(|row| mix(salt, row)).collect())
                    .collect();

                let inputs: Vec<Tensor> =
                    cols.iter().map(|column| on(&rig.device, column)).collect();
                let refs: Vec<&Tensor> = inputs.iter().collect();

                let out = compiled.apply(&refs).unwrap();

                let want: Vec<u32> = (0..count)
                    .map(|row| {
                        expected(
                            steps,
                            &cols.iter().map(|column| column[row]).collect::<Vec<_>>(),
                        )
                    })
                    .collect();

                // The oracle itself is two roundings per node (Rust never contracts).
                let got = bits(&out[0], &rig.runtime);
                assert_same(&got, &want, &format!("{} nodes, {count} rows", steps.len()));
            }
        }
    });
}
