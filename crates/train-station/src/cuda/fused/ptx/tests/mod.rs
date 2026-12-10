//! Emitter text properties that need no driver: contraction and approximation never appear,
//! every node is explicitly rounded, and the spec rejects malformed chains.
use super::*;

fn node(op: FusedOp, left: Operand, right: Operand) -> FusedNode {
    FusedNode { op, left, right }
}

fn headline(count: Count) -> FusedSpec {
    use Operand::{Input, Previous};
    FusedSpec::try_new(
        &[
            node(FusedOp::Add, Input(0), Input(1)),
            node(FusedOp::Mul, Previous, Input(2)),
        ],
        (256, &WIDTHS),
        count,
    )
    .unwrap()
}

#[test]
fn text_has_no_contraction_flush_or_approximation_and_every_node_is_rounded() {
    use Operand::{Input, Previous};
    let long: Vec<FusedNode> = (0..MAX_NODES)
        .map(|index| match index {
            0 => node(FusedOp::Add, Input(0), Input(1)),
            _ if index % 2 == 0 => node(FusedOp::Add, Previous, Input(index as u8 % 4)),
            _ => node(FusedOp::Mul, Input(2), Previous),
        })
        .collect();

    let specs = [
        headline(Count::Runtime),
        headline(Count::Exact(1000)),
        headline(Count::Exact(1 << 20)),
        FusedSpec::try_new(&long, (128, &WIDTHS), Count::Runtime).unwrap(),
    ];

    for spec in specs {
        let text = emit(&spec);
        for banned in ["fma", "mad.f", ".ftz", ".approx", "fast", "rcp", "sqrt"] {
            assert!(!text.contains(banned), "{banned} in\n{text}");
        }

        let nodes = spec.nodes().len();
        let entries = WIDTHS.iter().filter(|w| spec.has_width(**w)).count();
        assert_eq!(entries, 4);

        let adds = text.matches("add.rn.f32").count();
        let muls = text.matches("mul.rn.f32").count();
        let lanes: usize = WIDTHS.iter().map(|w| *w as usize).sum();
        let want = |op: FusedOp| spec.nodes().iter().filter(|n| n.op == op).count() * lanes;

        assert_eq!(adds, want(FusedOp::Add), "every add is add.rn.f32");
        assert_eq!(muls, want(FusedOp::Mul), "every mul is mul.rn.f32");

        for line in text.lines().map(str::trim) {
            if (line.starts_with("add.") || line.starts_with("mul.")) && line.contains("f32") {
                assert!(line.contains(".rn.f32 "), "{line}");
            }
        }

        // Each lane of each node is repaired: three NaN tests and three selects.
        assert_eq!(
            text.matches("testp.notanumber.f32").count(),
            3 * nodes * lanes
        );
        assert_eq!(text.matches("selp.b32").count(), 3 * nodes * lanes);
        assert_eq!(text.matches(".maxntid").count(), 4);
        assert!(text.starts_with(".version 8.0\n.target sm_75\n.address_size 64"));
    }
}

#[test]
fn tails_are_elided_only_when_the_exact_count_divides() {
    let runtime = emit(&headline(Count::Runtime));
    assert!(runtime.contains("setp.ge.u64") && runtime.contains("setp.lt.and.u64"));

    // 1 << 20 divides block * width for every width: no exit test and no partial path.
    let exact = emit(&headline(Count::Exact(1 << 20)));
    assert!(
        !exact.contains("setp.") && !exact.contains("$done"),
        "{exact}"
    );
    assert!(!exact.contains("bra"));

    // 1003 is odd: no width above one divides it.
    let ragged = emit(&headline(Count::Exact(1003)));
    assert!(ragged.contains("setp.ge.u64") && ragged.contains("setp.lt.and.u64"));

    // 1032 = 8 * 129 divides each width but not block * width: exit test, no partial path.
    let widths = emit(&headline(Count::Exact(1032)));
    assert!(widths.contains("setp.ge.u64") && !widths.contains("setp.lt.and.u64"));
}

#[test]
fn global_accesses_are_vectors_for_wide_entries_and_guarded_lane_by_lane_in_the_partial_thread() {
    let text = emit(&headline(Count::Runtime));

    assert!(text.contains("ld.global.nc.v4.f32") && text.contains("st.global.v4.f32"));
    assert!(text.contains("ld.global.nc.v2.f32") && text.contains("st.global.v2.f32"));

    // Eight lanes load two vectors at +0 and +16 per operand.
    assert!(text.contains("+16]"));
    assert!(
        text.lines()
            .any(|line| line.trim().starts_with("@%p") && line.contains("st.global.f32"))
    );
}

#[test]
fn binding_checks_each_input_and_output_against_the_emitted_access_alignment() {
    // Four inputs and the output; these are effective addresses after view offsets.
    for width in WIDTHS {
        let alignment = match width {
            1 => 4,
            2 => 8,
            4 | 8 => 16,
            _ => unreachable!(),
        };
        for elements in [0, 1, 2, 3, 4, 5, 7, 8, 9, 65_537] {
            for stream in 0..=MAX_INPUTS {
                for offset in [0, 4, 8, 16] {
                    let mut pointers = [0x1000; MAX_INPUTS + 1];
                    pointers[stream] += offset;
                    let expected = if elements >= u64::from(width) && offset % alignment == 0 {
                        width
                    } else {
                        1
                    };

                    assert_eq!(
                        binding_width(width, elements, &pointers),
                        expected,
                        "width {width}, elements {elements}, stream {stream}, offset {offset}"
                    );
                }
            }
        }
    }
}

#[test]
fn every_entry_emits_the_access_width_used_by_binding_and_predicates_its_tail() {
    let spec = headline(Count::Runtime);
    for (width, lanes, kind) in [(1, 1, ""), (2, 2, ".v2"), (4, 4, ".v4"), (8, 4, ".v4")] {
        let text = emission::entry(&spec, width);
        assert_eq!(emission::access_lanes(width), lanes);

        let loads = format!("ld.global.nc{kind}.f32");
        let stores = format!("st.global{kind}.f32");
        let accesses = width as usize / lanes;

        assert_eq!(
            text.matches(loads.as_str()).count(),
            spec.inputs() * accesses
        );
        assert_eq!(text.matches(stores.as_str()).count(), accesses);

        if width > 1 {
            assert_eq!(
                text.matches("ld.global.nc.f32").count(),
                spec.inputs() * width as usize
            );
            assert_eq!(text.matches("st.global.f32").count(), width as usize);
            for line in text
                .lines()
                .filter(|line| line.contains("ld.global") || line.contains("st.global"))
            {
                assert!(line.trim().starts_with("@%p"), "{line}");
            }
        }
        if width == 8 {
            assert_eq!(
                text.lines()
                    .filter(|line| line.contains(".v4.f32") && line.contains("+16]"))
                    .count(),
                spec.inputs() + 1
            );
            assert!(!text.contains(".v8"));
        }
    }
}

#[test]
fn specs_reject_malformed_chains() {
    use Operand::{Input, Previous};
    let ok = [node(FusedOp::Add, Input(0), Input(1))];
    let bad = |nodes: &[FusedNode], block, widths: &[u32], count| {
        FusedSpec::try_new(nodes, (block, widths), count).is_err()
    };

    assert!(!bad(&ok, 256, &[1], Count::Runtime));
    assert!(bad(&[], 256, &[1], Count::Runtime));
    assert!(bad(
        &[node(FusedOp::Add, Previous, Input(0))],
        256,
        &[1],
        Count::Runtime
    ));

    let two = [ok[0], node(FusedOp::Mul, Input(0), Input(1))];
    assert!(
        bad(&two, 256, &[1], Count::Runtime),
        "second node must read the previous"
    );

    let both = [ok[0], node(FusedOp::Mul, Previous, Previous)];
    assert!(bad(&both, 256, &[1], Count::Runtime));
    assert!(bad(
        &[node(FusedOp::Add, Input(0), Input(2))],
        256,
        &[1],
        Count::Runtime
    ));
    assert!(bad(
        &[node(FusedOp::Add, Input(0), Input(4))],
        256,
        &[1],
        Count::Runtime
    ));

    let nine: Vec<_> = std::iter::once(ok[0])
        .chain((0..8).map(|_| node(FusedOp::Add, Previous, Input(0))))
        .collect();
    assert!(bad(&nine, 256, &[1], Count::Runtime));

    for (block, widths) in [
        (0, &[1][..]),
        (100, &[1]),
        (2048, &[1]),
        (256, &[2]),
        (256, &[1, 1]),
        (256, &[1, 3]),
    ] {
        assert!(
            bad(&ok, block, widths, Count::Runtime),
            "{block} {widths:?}"
        );
    }

    assert!(bad(&ok, 256, &[1], Count::Exact(0)));
}
