#![cfg(feature = "cuda")]
//! Real-device acceptance of generated fusion: bits against an independent rule, the unfused
//! device composition and the CPU fusion, in every width, block, tail and alignment; guard
//! misses; and proof from trace, report and probe counters that the generated kernel ran.
mod fused_context;
mod fused_support;
mod resident_chain;
use fused_support::*;
use train_station::Tensor;
use train_station::cuda::FusedOptions;
use train_station::kernel::DispatchMode;
use train_station::operation::TensorSpec;
use train_station::plan::{
    Choice, CompileOptions, MissReason, Producer, Specialization, SpecializationPolicy, VariantKind,
};

/// Widths that cover the scalar and vector entries, every tail residue and the boundaries.
fn takes(total: usize) -> Vec<usize> {
    (1..=70)
        .chain([255, 256, 257, 1000, total - 3, total - 2, total - 1, total])
        .collect()
}

fn assert_generated(rig: &Rig, calls: usize) {
    assert_eq!(rig.probe.launches(), calls, "one generated launch per call");

    let paths = rig.runtime.selected_paths();
    assert!(
        paths
            .last()
            .is_some_and(|path| path.name == "generated_device"),
        "{paths:?}"
    );
}

#[test]
fn special_triples_and_chains_follow_the_bit_rule_in_every_width_block_and_tail() {
    let [x, y, z] = triples();
    let total = x.len();
    assert_eq!(total, 14 * 14 * 14);
    let w: Vec<u32> = (0..total).map(|i| x[(i * 7 + 3) % total]).collect();

    let cases: [(&[Step], Vec<&[u32]>); 4] = [
        (HEADLINE, vec![&x, &y, &z]),
        (MUL_ADD, vec![&x, &y, &z]),
        (MUL_MUL_ADD, vec![&x, &y, &z, &w]),
        (FLIPPED, vec![&x, &y, &z]),
    ];

    let mut checked = 0;
    for (block, width) in [(256, 4), (128, 1), (512, 2), (1024, 8), (256, 8), (128, 4)] {
        let options = FusedOptions::new().with_block(block).with_width(width);
        let rig = rig(options, DispatchMode::automatic());

        rig.runtime.enter(|| {
            for (steps, columns) in &cases {
                let definition = chain(&rig.runtime, rig.device.identity(), (1, steps));
                let compiled = rig.runtime.compile(&definition, served(1)).unwrap();

                let report = compiled.report().unwrap();
                assert_eq!(report.variants().len(), 1, "{:?}", report.declined());
                assert_eq!(report.variants()[0].kind(), VariantKind::Shape);

                assert!(matches!(
                    report.variants()[0].producer(),
                    Producer::Generator(identity) if identity.name == rig.device.context()
                ));

                let disabled = rig
                    .runtime
                    .compile(
                        &definition,
                        CompileOptions::new().policy(SpecializationPolicy::Disabled),
                    )
                    .unwrap();

                for take in takes(total) {
                    let inputs: Vec<Tensor> = columns
                        .iter()
                        .map(|column| on(&rig.device, &column[..take]))
                        .collect();
                    let refs: Vec<&Tensor> = inputs.iter().collect();
                    let slices: Vec<&[u32]> =
                        columns.iter().map(|column| &column[..take]).collect();

                    let want: Vec<u32> = (0..take)
                        .map(|row| {
                            expected(
                                steps,
                                &slices.iter().map(|column| column[row]).collect::<Vec<_>>(),
                            )
                        })
                        .collect();

                    let before = rig.probe.launches();
                    let out = compiled.apply(&refs).unwrap();
                    assert_eq!(
                        rig.probe.launches(),
                        before + 1,
                        "block {block} width {width} take {take}"
                    );
                    assert_eq!(rig.probe.selected_width(), width_for(options, take, true));

                    let got = bits(&out[0], &rig.runtime);
                    assert_same(
                        &got,
                        &want,
                        &format!("block {block} width {width} take {take}: independent rule"),
                    );

                    // Same bits as the two ordinary device kernels and the CPU fusion.
                    let launches = rig.probe.launches();
                    let unfused = disabled.apply(&refs).unwrap();
                    assert_eq!(
                        rig.probe.launches(),
                        launches,
                        "disabled policy never generates"
                    );
                    assert_same(
                        &bits(&unfused[0], &rig.runtime),
                        &want,
                        "unfused composition",
                    );

                    if take.is_multiple_of(7) || take < 5 {
                        assert_same(&cpu_bits(&rig, steps, &slices), &want, "CPU fusion");
                    }

                    checked += 1;
                }
            }
        });

        assert_eq!(rig.probe.failed(), 0);
    }

    assert_eq!(checked, 6 * 4 * takes(total).len());
}

#[test]
fn large_inputs_cover_full_grids_and_one_partial_thread() {
    let rig = default_rig();

    rig.runtime.enter(|| {
        for count in [(1 << 20) + 3, (1 << 20) + 4, 3 * 1024 * 257 + 1] {
            let cols = columns(3, count, 5);
            let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
            let compiled = rig.runtime.compile(&definition, served(1)).unwrap();
            let inputs: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();

            let out = compiled
                .apply(&[&inputs[0], &inputs[1], &inputs[2]])
                .unwrap();

            let want: Vec<u32> = (0..count)
                .map(|row| expected(HEADLINE, &[cols[0][row], cols[1][row], cols[2][row]]))
                .collect();

            assert_same(
                &bits(&out[0], &rig.runtime),
                &want,
                &format!("count {count}"),
            );
            assert_eq!(rig.probe.selected_width(), 4);
        }
    });
}

#[test]
fn offset_views_choose_the_vector_entry_only_when_every_stream_meets_its_access_alignment() {
    for width in [2, 4, 8] {
        let options = single().with_width(width);
        let rig = rig(options, DispatchMode::automatic());

        rig.runtime.enter(|| {
            let cols = columns(3, 65_541, 9);
            let base: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();

            let compiled = rig
                .runtime
                .compile(
                    &chain(&rig.runtime, rig.device.identity(), (1, HEADLINE)),
                    served(1),
                )
                .unwrap();

            let mut seen = [false; 2];
            for count in [1, 2, 3, 4, 7, 8, 9, 65_537] {
                // Element offsets 0, 1, 2 and 4 cover 0/4/8/16 bytes on each input alone.
                for offsets in [
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [2, 0, 0],
                    [0, 2, 0],
                    [0, 0, 2],
                    [4, 0, 0],
                    [0, 4, 0],
                    [0, 0, 4],
                    [2, 2, 2],
                    [2, 1, 2],
                ] {
                    let views: Vec<Tensor> = base
                        .iter()
                        .zip(offsets)
                        .map(|(tensor, offset)| tensor.narrow(0, offset as i64, count).unwrap())
                        .collect();

                    let want: Vec<u32> = (0..count)
                        .map(|row| {
                            expected(
                                HEADLINE,
                                &[
                                    cols[0][offsets[0] + row],
                                    cols[1][offsets[1] + row],
                                    cols[2][offsets[2] + row],
                                ],
                            )
                        })
                        .collect();

                    let before = rig.probe.launches();
                    let out = compiled.apply(&[&views[0], &views[1], &views[2]]).unwrap();
                    assert_same(
                        &bits(&out[0], &rig.runtime),
                        &want,
                        &format!("width {width}, count {count}, offsets {offsets:?}"),
                    );
                    assert_eq!(rig.probe.launches(), before + 1);

                    let alignment = if width == 2 { 2 } else { 4 };
                    let aligned = offsets.iter().all(|offset| offset % alignment == 0);
                    let selected = width_for(options, count, aligned);
                    assert_eq!(
                        rig.probe.selected_width(),
                        selected,
                        "width {width}, count {count}, offsets {offsets:?}"
                    );

                    seen[usize::from(selected > 1)] = true;
                }
            }

            assert_eq!(seen, [true, true]);
            assert_eq!(rig.probe.failed(), 0);
        });
    }
}

#[test]
fn exact_and_shape_variants_are_selected_traced_and_reuse_one_module_with_fresh_inputs() {
    let rig = default_rig();
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
        let spec = |n| {
            TensorSpec::new(
                train_station::F32_DTYPE.identity(),
                train_station::tensor::Layout::from_shape(&[n], 4).unwrap(),
                rig.device.identity(),
            )
        };

        let options = served(1).specialize(Specialization::Exact(Box::from([
            spec(37),
            spec(37),
            spec(37),
        ])));
        let compiled = rig.runtime.compile(&definition, options).unwrap();

        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), 2, "{:?}", report.declined());
        assert_eq!(report.variants()[0].kind(), VariantKind::Exact);
        assert_eq!(report.variants()[1].kind(), VariantKind::Shape);

        for variant in report.variants() {
            assert!(matches!(variant.producer(), Producer::Generator(i) if i.name == rig.device.context()));
            assert!(
                variant.bytes() > 4096,
                "PTX text plus the resident estimate is charged"
            );
        }

        assert_eq!(rig.probe.generated(), 2);
        // Three blocks (256, 512, 128) of the default schedule neighbourhood, per variant.
        assert_eq!(rig.probe.modules_live(), 2 * 3);

        let mut calls = 0;
        for (round, count) in [37usize, 64, 37, 1, 4097, 37].into_iter().enumerate() {
            // Fresh values every call on the same executable.
            let cols = columns(3, count, round);
            let inputs: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();
            let refs = [&inputs[0], &inputs[1], &inputs[2]];

            let explained = compiled.explain(&refs).unwrap();
            assert_eq!(
                explained.choice(),
                Choice::Variant(usize::from(count != 37)),
                "{count}"
            );

            rig.runtime.clear_selected_paths();
            let out = compiled.apply(&refs).unwrap();
            calls += 1;
            assert_generated(&rig, calls);

            let want: Vec<u32> = (0..count)
                .map(|row| expected(HEADLINE, &[cols[0][row], cols[1][row], cols[2][row]]))
                .collect();

            let got = bits(&out[0], &rig.runtime);
            assert_same(&got, &want, &format!("count {count} round {round}"));
        }

        assert_eq!(rig.probe.generated(), 2, "no regeneration while applying");
    });

    drop(rig.runtime);
    assert_eq!(
        rig.probe.modules_live(),
        0,
        "dropping the last owner unloads every module"
    );
}

#[test]
fn guard_misses_run_the_whole_unfused_expression_and_launch_nothing_generated() {
    let rig = default_rig();
    rig.runtime.enter(|| {
        let device = rig.device.identity();
        let definition = chain(&rig.runtime, device, (1, HEADLINE));
        let compiled = rig.runtime.compile(&definition, served(64)).unwrap();

        let disabled = rig
            .runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        // Below the class minimum: the ordinary kernels give the same bits.
        for count in [1usize, 17, 63] {
            let cols = columns(3, count, 2);
            let inputs: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();
            let refs = [&inputs[0], &inputs[1], &inputs[2]];

            let explained = compiled.explain(&refs).unwrap();
            assert_eq!(explained.choice(), Choice::Fallback);
            assert_eq!(explained.miss(), Some(MissReason::BelowMinimum));

            rig.runtime.clear_selected_paths();
            let out = compiled.apply(&refs).unwrap();
            assert_eq!(
                rig.probe.launches(),
                0,
                "no generated launch below the minimum"
            );

            assert!(
                rig.runtime
                    .selected_paths()
                    .iter()
                    .all(|path| path.name != "generated_device")
            );

            assert_eq!(
                bits(&out[0], &rig.runtime),
                bits(&disabled.apply(&refs).unwrap()[0], &rig.runtime)
            );
        }

        // At the minimum the generated kernel serves.
        let cols = columns(3, 64, 2);
        let inputs: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();
        compiled
            .apply(&[&inputs[0], &inputs[1], &inputs[2]])
            .unwrap();
        assert_eq!(rig.probe.launches(), 1);

        // A zero-stride (broadcast) operand of the right shape misses the packed-only guard;
        // the unfused expression is the same one a disabled artifact runs, diagnostics included.
        let gathered = on(&rig.device, &[0x3fc0_0000]).expand(&[64]).unwrap();
        let refs = [&gathered, &inputs[1], &inputs[2]];
        assert_eq!(
            compiled.explain(&refs).unwrap().miss(),
            Some(MissReason::Gathered)
        );

        let (fused, plain) = (compiled.apply(&refs), disabled.apply(&refs));
        let (fused, plain) = (
            fused.expect_err("CUDA add rejects broadcast"),
            plain.err().unwrap(),
        );

        assert_eq!(
            (fused.kind(), fused.message()),
            (plain.kind(), plain.message())
        );
        assert!(fused.message().contains("operation add@1.0.0"), "{fused}");

        assert_eq!(
            rig.probe.launches(),
            1,
            "the miss launched nothing generated"
        );

        // Still serving afterwards.
        compiled
            .apply(&[&inputs[0], &inputs[1], &inputs[2]])
            .unwrap();
        assert_eq!(rig.probe.launches(), 2);
    });
}

#[test]
fn rank_two_shapes_and_strided_views_follow_the_same_guards() {
    let rig = default_rig();
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, rig.device.identity(), (2, HEADLINE));
        let compiled = rig.runtime.compile(&definition, served(1)).unwrap();

        for shape in [[1usize, 64], [7, 13], [64, 1], [5, 4]] {
            let count = shape[0] * shape[1];
            let cols = columns(3, count, 4);

            let inputs: Vec<Tensor> = cols
                .iter()
                .map(|column| on(&rig.device, column).reshape(&shape).unwrap())
                .collect();

            let out = compiled
                .apply(&[&inputs[0], &inputs[1], &inputs[2]])
                .unwrap();

            let want: Vec<u32> = (0..count)
                .map(|row| expected(HEADLINE, &[cols[0][row], cols[1][row], cols[2][row]]))
                .collect();

            assert_eq!(
                bits(&out[0].reshape(&[count]).unwrap(), &rig.runtime),
                want,
                "{shape:?}"
            );
        }

        assert_eq!(rig.probe.launches(), 4);

        // A transposed (strided) operand of the declared shape misses; the CUDA kernels
        // reject it exactly as they do outside any artifact.
        let cols = columns(3, 35, 1);
        let plain: Vec<Tensor> = cols
            .iter()
            .map(|column| on(&rig.device, column).reshape(&[5, 7]).unwrap())
            .collect();

        let transposed = on(&rig.device, &cols[0])
            .reshape(&[7, 5])
            .unwrap()
            .transpose(0, 1)
            .unwrap();

        let refs = [&transposed, &plain[1], &plain[2]];
        assert_eq!(
            compiled.explain(&refs).unwrap().miss(),
            Some(MissReason::Gathered)
        );

        let error = compiled.apply(&refs).expect_err("strided CUDA add");
        assert!(error.message().contains("operation add@1.0.0"), "{error}");
        assert_eq!(rig.probe.launches(), 4);
    });
}

#[test]
fn lookalikes_and_unsupported_regions_decline_with_a_reason_and_still_run_unfused() {
    use train_station::F64_DTYPE;
    use train_station::plan::DeclineReason;

    let rig = default_rig();
    rig.runtime.enter(|| {
        let device = rig.device.identity();
        // An unsupported dtype on the device: declined, the definition still runs unfused
        // (or fails exactly as the ordinary kernels do for F64).
        let mut builder = train_station::plan::Fusion::builder(&rig.runtime);
        let dims = [train_station::plan::Dimension::Runtime(0)];
        let slots: Vec<_> = (0..2)
            .map(|_| {
                builder
                    .input_dimensions((F64_DTYPE.identity(), device), &dims)
                    .unwrap()
            })
            .collect();

        let sum = builder.operation(train_station::ops::Add, &slots).unwrap()[0];
        let definition = builder.finish(&[sum]).unwrap();
        let compiled = rig.runtime.compile(&definition, served(1)).unwrap();

        assert_eq!(rig.probe.generated(), 0);
        assert!(compiled.report().unwrap().variants().is_empty());

        // A CPU definition is never offered to the CUDA generator's table.
        let cpu = chain(
            &rig.runtime,
            train_station::runtime::CPU_DEVICE,
            (1, HEADLINE),
        );
        let before = rig.probe.generated();
        rig.runtime.compile(&cpu, CompileOptions::new()).unwrap();
        assert_eq!(rig.probe.generated(), before);
        let declined = rig.probe.declined();

        // A non-chain: the same sum read twice by a product is not a linear chain.
        let mut builder = train_station::plan::Fusion::builder(&rig.runtime);
        let dims = [train_station::plan::Dimension::Runtime(0)];
        let slots: Vec<_> = (0..2)
            .map(|_| {
                builder
                    .input_dimensions((train_station::F32_DTYPE.identity(), device), &dims)
                    .unwrap()
            })
            .collect();
        let sum = builder.operation(train_station::ops::Add, &slots).unwrap()[0];
        let both = builder
            .operation(train_station::ops::Mul, &[sum, sum])
            .unwrap()[0];

        let compiled = rig
            .runtime
            .compile(&builder.finish(&[both]).unwrap(), served(1))
            .unwrap();

        assert_eq!(rig.probe.generated(), before);
        assert!(compiled.report().unwrap().variants().is_empty());
        assert_eq!(rig.probe.declined(), declined + 1);

        assert!(
            compiled
                .report()
                .unwrap()
                .declined()
                .iter()
                .any(|record| matches!(
                    record.reason(),
                    DeclineReason::Generator { reason, .. } if reason.contains("not linear")
                ))
        );

        // Five operands exceed the kernel's four.
        let before = rig.probe.declined();
        let five = chain(&rig.runtime, device, (1, &[step(Op::Add); 4]));
        let wide = rig.runtime.compile(&five, served(1)).unwrap();
        assert_eq!(rig.probe.declined(), before + 1);
        assert!(wide.report().unwrap().declined().iter().any(|record| matches!(
            record.reason(),
            DeclineReason::Generator { reason, .. } if reason.contains("one to four operands")
        )));

        let x = on(&rig.device, &[0x3fc0_0000, 0x4000_0000, 0xbf80_0000]);
        let out = compiled.apply(&[&x, &x]).unwrap();
        assert_eq!(
            bits(&out[0], &rig.runtime),
            vec![0x4110_0000, 0x4180_0000, 0x4080_0000]
        );
    });
}
