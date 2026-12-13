#![cfg(feature = "cuda")]
//! Real-device acceptance of the graph path of generated fusion: a pooled graph instance
//! rebound to fresh addresses after each retirement produces the same bits as ordinary
//! launches, for both entry families, every tail and large extents.
mod fused_support;
use fused_support::*;
use train_station::Tensor;
use train_station::cuda::FusedOptions;
use train_station::kernel::DispatchMode;

/// Widths that cover the scalar and vector entries, every tail residue and the boundaries.
fn takes(total: usize) -> Vec<usize> {
    (1..=70).chain([255, 256, 257, 1000, total]).collect()
}

fn graph_options() -> FusedOptions {
    FusedOptions::new().with_graphs(true)
}

fn counters(rig: &Rig) -> [usize; 6] {
    let probe = &rig.probe;
    [
        probe.launches(),
        probe.graph_launches(),
        probe.graph_rebinds(),
        probe.graph_builds(),
        probe.graph_fallbacks(),
        probe.graph_busy_ordinary(),
    ]
}

#[test]
fn rebound_instances_equal_ordinary_launches_over_triples_tails_views_and_large_extents() {
    let graphs = rig(graph_options(), DispatchMode::automatic());
    let ordinary = rig(FusedOptions::new(), DispatchMode::automatic());
    assert!(graph_options().graphs() && !FusedOptions::new().graphs());

    let [x, y, z] = triples();
    let total = x.len();
    let large = 1_048_576 + 3;
    let big = columns(3, large, 11);
    let mut calls = 0;

    {
        {
            let compile = |rig: &Rig| {
                rig.runtime.enter(|| {
                    rig.runtime
                        .compile(
                            &chain(&rig.runtime, rig.device.identity(), (1, HEADLINE)),
                            served(1),
                        )
                        .unwrap()
                })
            };

            let (with, without) = (compile(&graphs), compile(&ordinary));
            let mut check = |cols: &[&[u32]], offsets: [usize; 3], take: usize, what: &str| {
                let run =
                    |rig: &Rig, compiled: &std::sync::Arc<train_station::plan::Executable>| {
                        rig.runtime.enter(|| {
                            let views: Vec<Tensor> = cols
                                .iter()
                                .zip(offsets)
                                .map(|(column, offset)| {
                                    on(&rig.device, column)
                                        .narrow(0, offset as i64, take)
                                        .unwrap()
                                })
                                .collect();

                            let out = compiled.apply(&[&views[0], &views[1], &views[2]]).unwrap();
                            bits(&out[0], &rig.runtime)
                        })
                    };

                let want: Vec<u32> = (0..take)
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

                let got = run(&graphs, &with);
                calls += 1;

                assert_same(&got, &want, &format!("graph {what}"));
                assert_same(&run(&ordinary, &without), &got, &format!("ordinary {what}"));
            };

            let triple_columns = [&x[..], &y[..], &z[..]];

            for take in takes(total) {
                check(
                    &triple_columns,
                    [0; 3],
                    take,
                    &format!("triples take {take}"),
                );
            }

            // Misaligned views take the scalar entry; aligned ones the vector entry.
            for offsets in [[1, 1, 1], [4, 8, 0], [0, 2, 0], [3, 4, 4], [4, 4, 12]] {
                check(
                    &triple_columns,
                    offsets,
                    300,
                    &format!("offsets {offsets:?}"),
                );
            }

            let big_columns = [&big[0][..], &big[1][..], &big[2][..]];
            check(&big_columns, [0; 3], large, "large aligned");
            check(&big_columns, [1, 1, 1], large - 1, "large misaligned");
        }
    }

    let [launches, graph_launches, rebinds, builds, fallbacks, busy] = counters(&graphs);
    assert_eq!(launches, calls);
    assert_eq!(graph_launches, calls, "every call went through an instance");
    assert_eq!((fallbacks, busy), (0, 0));
    assert_eq!(builds, 2, "one instance per entry family (scalar, vector)");
    assert_eq!(
        rebinds,
        calls - builds,
        "every other call rebound a built one"
    );
    assert_eq!(graphs.probe.graph_instances_live(), 2);
    assert_eq!(graphs.probe.graph_bytes(), 2 * 16 * 1024);
    assert_eq!(
        counters(&ordinary)[1..],
        [0; 5],
        "graphs off: ordinary only"
    );
    assert_eq!(ordinary.probe.graph_instances_live(), 0);

    drop(graphs.runtime);
    assert_eq!(graphs.probe.modules_live(), 0);
    assert_eq!(graphs.probe.graph_instances_live(), 0, "no leaked instance");
}

#[test]
fn repeated_same_shape_calls_build_once_and_rebind_every_fresh_address() {
    let rig = rig(graph_options(), DispatchMode::automatic());

    rig.runtime.enter(|| {
        let compiled = rig
            .runtime
            .compile(
                &chain(&rig.runtime, rig.device.identity(), (1, MUL_MUL_ADD)),
                served(1),
            )
            .unwrap();

        // Earlier operands stay alive, so each call reads and writes addresses no earlier
        // call used.
        let mut kept: Vec<Vec<Tensor>> = Vec::new();

        for call in 0..20 {
            let cols = columns(4, 4096, call);
            let inputs: Vec<Tensor> = cols.iter().map(|column| on(&rig.device, column)).collect();
            let refs: Vec<&Tensor> = inputs.iter().collect();
            let out = compiled.apply(&refs).unwrap();

            let want: Vec<u32> = (0..4096)
                .map(|row| {
                    let values: Vec<u32> = cols.iter().map(|column| column[row]).collect();
                    expected(MUL_MUL_ADD, &values)
                })
                .collect();

            assert_same(&bits(&out[0], &rig.runtime), &want, &format!("call {call}"));

            kept.push(inputs);
            kept.push(out);
        }
    });

    assert_eq!(counters(&rig), [20, 20, 19, 1, 0, 0]);
    assert_eq!(rig.probe.graph_instances_live(), 1);
}
