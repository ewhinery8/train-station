//! O6: exact F32 tail rounding, independently of LibTorch's overflowing F32 exponential.
//!
//! S17.15 (`da43f882`) already repaired the shared forward body; S17.81 (`31944358`)
//! retains wide seeded slopes. These fixtures prevent premature intermediate narrowing.

use train_station::{BuiltinCpuProvider, CpuFeatures, DispatchMode, Runtime, Tensor};

use crate::{backward, gradient};

// Columns: input, SiLU, VJP at seed 1.5, VJP at seed -2.
// Finite tail words were calculated with Python Decimal at 100 digits from the exact
// F32 input: e = exp(x), s = e/(1+e), y = x*s, dy = seed*s*(1+x*(1-s)).
// Round |y|*2^149 and |dy|*2^149 to nearest-even integers, then attach their signs.
// Decimal rounding uncertainty is below 1e-80 subnormal units for these inputs.
// At -104, |y|/2^-149 is in (50.56809291389170, 50.56809291389171), strictly
// inside (50.5, 51.5). Its adjacent F32 inputs give 50.56847500961347... and
// 50.56771082105677... units, so all three must round to 0x80000033.
// LibTorch 2.14 instead gives -0 at -104 in the committed native grid (tables.rs);
// mathematical accuracy and compatibility are deliberately separate verdicts.
const FIXTURES: [[u32; 4]; 14] = [
    [0xc2ce0000, 0x80000088, 0x800000ca, 0x0000010e], // -103
    [0xc2cfffff, 0x80000033, 0x8000004b, 0x00000064], // neighbor toward zero
    [0xc2d00000, 0x80000033, 0x8000004b, 0x00000064], // -104
    [0xc2d00001, 0x80000033, 0x8000004b, 0x00000064], // neighbor away from zero
    [0xc2d10000, 0x8000001f, 0x8000002e, 0x0000003d], // -104.5
    [0xc2d80000, 0x80000001, 0x80000001, 0x00000002], // -108
    [0xc2d90000, 0x80000001, 0x80000001, 0x00000001], // -108.5
    [0xc2da0000, 0x80000000, 0x80000001, 0x00000001], // -109: only the value is zero
    [0xc2dc0000, 0x80000000, 0x80000000, 0x00000000], // -110
    [0x00000000, 0x00000000, 0x3f400000, 0xbf800000], // +0
    [0x80000000, 0x80000000, 0x3f400000, 0xbf800000], // -0
    [0x7f800000, 0x7f800000, 0x7fc00000, 0x7fc00000], // +Inf
    [0xff800000, 0x7fc00000, 0x7fc00000, 0x7fc00000], // -Inf
    [0x7fc12345, 0x7fc12345, 0x7fc00000, 0x7fc00000], // NaN
];

fn assert_words(actual: &[f32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if f32::from_bits(expected).is_nan() {
            assert!(actual.is_nan(), "lane {index}: {actual:?} vs NaN");
        } else {
            assert_eq!(actual.to_bits(), expected, "lane {index}");
        }
    }
}

fn check_tail(runtime: &Runtime, fixtures: &[[u32; 4]], fused: bool) {
    let width = fixtures.len();
    let values: Vec<_> = fixtures.iter().map(|row| f32::from_bits(row[0])).collect();
    let dimensions = [width];
    let shape = if width == 1 { &[][..] } else { &dimensions[..] };
    let input = Tensor::from_iter(values, shape).unwrap();

    // Negation preserves every tail bit and leaves SiLU's local seed nonunit.
    // Capture explicitly: automatic execution has an additional cache-pressure floor.
    let output = if fused {
        input.silu().unwrap().neg().unwrap()
    } else {
        input.silu().unwrap()
    };
    let executable = fused.then(|| output.executable().unwrap());
    let output = if let Some(executable) = &executable {
        executable.run(runtime, &[&input]).unwrap().remove(0)
    } else {
        output
    };
    let expected: Vec<_> = fixtures
        .iter()
        .map(|row| row[1] ^ if fused { 0x80000000 } else { 0 })
        .collect();

    assert_words(&output.to_vec::<f32>().unwrap(), &expected);

    // Captured tracked applications use the supported source-expansion VJP path.
    let input = input.requires_grad(true).unwrap();
    let output = if let Some(executable) = &executable {
        executable.run(runtime, &[&input]).unwrap().remove(0)
    } else {
        input.silu().unwrap()
    };
    assert_words(&output.to_vec::<f32>().unwrap(), &expected);

    let seeds: Vec<_> = (0..width)
        .map(|index| {
            let seed = if index % 2 == 0 { 1.5 } else { -2.0 };
            if fused { -seed } else { seed }
        })
        .collect();
    let expected: Vec<_> = fixtures
        .iter()
        .enumerate()
        .map(|(index, row)| row[2 + index % 2])
        .collect();
    backward(&output, &seeds);

    assert_words(&gradient(&input), &expected);
}

#[test]
fn silu_preserves_the_negative_subnormal_tail() {
    let rotated = |width, rotation| {
        (0..width)
            .map(|index| FIXTURES[(index + rotation) % FIXTURES.len()])
            .collect::<Vec<_>>()
    };

    let host = CpuFeatures::detect();
    let mut paths = vec![("silu_cpu_scalar", CpuFeatures::none())];

    if host.sse2() {
        paths.push(("silu_cpu_sse", host.with_avx2(false).with_avx512f(false)));
    }

    if host.avx2() {
        paths.push(("silu_cpu_avx2", host.with_avx512f(false)));
    }

    if host.avx512f() {
        paths.push(("silu_cpu_avx512", host));
    }

    for (name, features) in paths {
        let direct = Runtime::builder()
            .cpu_features(features)
            .fusion(false)
            .dispatch_mode(DispatchMode::force(name, "1.0.0"))
            .dispatch_trace_limit(1)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        direct.enter(|| {
            // Rotate every input through scalar, full-vector and scalar/masked-tail positions.
            for width in [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
                for rotation in 0..FIXTURES.len() {
                    direct.clear_selected_paths();
                    check_tail(&direct, &rotated(width, rotation), false);
                    assert_eq!(direct.selected_paths()[0].name, name);
                }
            }
        });

        let fused = Runtime::builder()
            .cpu_features(features)
            .dispatch_trace_limit(64)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        fused.enter(|| {
            for rotation in 0..FIXTURES.len() {
                fused.clear_selected_paths();
                check_tail(&fused, &rotated(1025, rotation), true);
                assert!(
                    fused
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "interpreted_tile"),
                    "SiLU -> Neg must execute the fused forward schedule"
                );
            }
        });
    }
}
