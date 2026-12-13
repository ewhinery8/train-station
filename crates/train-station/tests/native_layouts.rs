#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
//! Layout coverage of the native entry: exact requests, transposed, padded, expanded and
//! negative-stride operands gathered in tiles and blocks, other ranks.
mod native_support;
use std::sync::Arc;

use train_station::operation::TensorSpec;
use train_station::plan::{
    Choice, CompileOptions, NativeAddMulProvider, NativeProbe, Producer, Specialization,
    VariantKind,
};
use train_station::{IndexSpec, Tensor};

use native_support::*;

#[test]
fn exact_requests_serve_packed_and_strided_layouts() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let spec = |tensor: &Tensor| {
            TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout().clone(),
                tensor.device().identity(),
            )
        };

        let [x, y, z] = operands(&[6, 5]);
        let packed = CompileOptions::new().specialize(Specialization::Exact(Box::from([
            spec(&x),
            spec(&y),
            spec(&z),
        ])));
        let compiled = runtime
            .compile(&provider.definition(&runtime).unwrap(), packed)
            .unwrap();

        let variants = compiled.report().unwrap().variants();
        assert_eq!(variants.len(), 1);
        assert!(matches!(variants[0].producer(), Producer::Generator(_)));
        assert_eq!(variants[0].kind(), VariantKind::Exact);
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );
        assert_eq!(probe.runs(), 1);

        let flipped = ramp(&[5, 6], 0.25).transpose(0, 1).unwrap();
        let strided = CompileOptions::new().specialize(Specialization::Exact(Box::from([
            spec(&flipped),
            spec(&y),
            spec(&z),
        ])));
        let compiled = runtime
            .compile(&provider.definition(&runtime).unwrap(), strided)
            .unwrap();

        // A strided exact layout is gathered by the entry: still generated native code.
        assert!(matches!(
            compiled.report().unwrap().variants()[0].producer(),
            Producer::Generator(_)
        ));
        assert_eq!(
            bits(&compiled.apply(&[&flipped, &y, &z]).unwrap()[0]),
            eager(&flipped, &y, &z)
        );
        assert_eq!(probe.runs(), 2, "the strided exact layout ran emitted code");
    });
}

/// Operand layouts of the same logical `[rows, columns]` values, none of them packed.
fn layouts(rows: usize, columns: usize) -> Vec<(&'static str, [Tensor; 3])> {
    let shape = [rows, columns];
    let reversed = IndexSpec::Slice {
        start: None,
        end: None,
        step: -1,
    };
    let forward = IndexSpec::Slice {
        start: None,
        end: None,
        step: 1,
    };

    let padded = |scale: f32| {
        ramp(&[rows, columns + 3], scale)
            .narrow(1, 2, columns)
            .unwrap()
    };
    let flipped = |scale: f32| ramp(&[columns, rows], scale).transpose(0, 1).unwrap();

    vec![
        ("transposed", [flipped(0.25), flipped(-0.5), flipped(0.125)]),
        ("padded", [padded(0.25), padded(-0.5), padded(0.125)]),
        (
            "row-expanded-z",
            [
                ramp(&shape, 0.25),
                ramp(&shape, -0.5),
                ramp(&[1, columns], 0.125).expand(&shape).unwrap(),
            ],
        ),
        (
            "column-expanded-z",
            [
                ramp(&shape, 0.25),
                ramp(&shape, -0.5),
                ramp(&[rows, 1], 0.125).expand(&shape).unwrap(),
            ],
        ),
        (
            "scalar-expanded-z",
            [
                ramp(&shape, 0.25),
                ramp(&shape, -0.5),
                ramp(&[1, 1], 0.5).expand(&shape).unwrap(),
            ],
        ),
        (
            "negative-strides",
            [
                ramp(&shape, 0.25).index(&[forward, reversed]).unwrap(),
                ramp(&shape, -0.5).index(&[reversed, forward]).unwrap(),
                ramp(&shape, 0.125).index(&[reversed, reversed]).unwrap(),
            ],
        ),
        ("mixed", [flipped(0.25), ramp(&shape, -0.5), padded(0.125)]),
    ]
}

#[test]
fn non_packed_layouts_are_gathered_in_tiles_and_equal_the_strict_fallback() {
    for (features, tier) in tiers() {
        let probe = NativeProbe::new();
        let provider = rank_two().with_probe(Arc::clone(&probe));
        let runtime = runtime(&provider, features);
        runtime.enter(|| {
            let compiled = runtime
                .compile(&provider.definition(&runtime).unwrap(), everything_served())
                .unwrap();

            // Widths and heights around the 1024-element tile, one-row and one-column shapes.
            for (rows, columns) in [
                (1usize, 1usize),
                (3, 5),
                (8, 8),
                (7, 9),
                (32, 33),
                (37, 61),
                (1, 1500),
                (1500, 1),
                (3, 1030),
                (1030, 3),
                (64, 100),
                (16, 64),
                (17, 65),
                (15, 63),
                (33, 129),
                (5, 200),
                (200, 200),
                (257, 131),
                (129, 257),
            ] {
                for (name, [x, y, z]) in layouts(rows, columns) {
                    let before = probe.runs();
                    let explained = compiled.explain(&[&x, &y, &z]).unwrap();
                    assert!(
                        matches!(explained.choice(), Choice::Variant(_)),
                        "{tier} {name} {rows}x{columns}: {explained:?}"
                    );
                    assert_eq!(
                        bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                        eager(&x, &y, &z),
                        "{tier} {name} {rows}x{columns}"
                    );
                    assert_eq!(probe.runs(), before + 1, "{tier} {name} {rows}x{columns}");
                }
            }
        });
    }
}

#[test]
fn rank_one_and_rank_three_gather_strided_and_stepped_operands() {
    let stepped = |count: usize, scale: f32| {
        ramp(&[2 * count + 1], scale)
            .index(&[IndexSpec::Slice {
                start: Some(1),
                end: None,
                step: 2,
            }])
            .unwrap()
    };

    let probe = NativeProbe::new();
    let rank_one = NativeAddMulProvider::try_new(1)
        .unwrap()
        .with_probe(Arc::clone(&probe));
    let runtime = runtime(&rank_one, host());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&rank_one.definition(&runtime).unwrap(), everything_served())
            .unwrap();

        for count in [1usize, 7, 8, 9, 100, 1023, 1024, 1025, 3000] {
            let (x, y, z) = (
                stepped(count, 0.25),
                stepped(count, -0.5),
                ramp(&[count], 0.125),
            );
            let before = probe.runs();
            assert_eq!(
                bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                eager(&x, &y, &z),
                "stepped {count}"
            );
            assert_eq!(probe.runs(), before + 1, "stepped {count}");
        }
    });

    let probe = NativeProbe::new();
    let rank_three = NativeAddMulProvider::try_new(3)
        .unwrap()
        .with_probe(Arc::clone(&probe));
    let runtime = self::runtime(&rank_three, host());
    runtime.enter(|| {
        let compiled = runtime
            .compile(
                &rank_three.definition(&runtime).unwrap(),
                everything_served(),
            )
            .unwrap();

        for shape in [
            [2usize, 3, 5],
            [4, 9, 33],
            [3, 20, 40],
            [3, 17, 66],
            [3, 100, 120],
        ] {
            let permuted = |scale: f32| {
                ramp(&[shape[2], shape[0], shape[1]], scale)
                    .permute(&[1, 2, 0])
                    .unwrap()
            };

            let (x, y, z) = (permuted(0.25), ramp(&shape, -0.5), permuted(0.125));
            let before = probe.runs();
            assert_eq!(
                bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                eager(&x, &y, &z),
                "{shape:?}"
            );
            assert_eq!(probe.runs(), before + 1, "{shape:?}");
        }
    });

    assert!(NativeAddMulProvider::try_new(0).is_err() && NativeAddMulProvider::try_new(9).is_err());
}
