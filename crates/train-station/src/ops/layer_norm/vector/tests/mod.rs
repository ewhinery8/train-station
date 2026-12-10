use super::{CpuFeatures, LeafKind, leaf_for, mapped_at, pair_at, resolve};

fn kinds() -> [LeafKind; 4] {
    [
        LeafKind::Scalar,
        LeafKind::Sse,
        LeafKind::Avx2,
        LeafKind::Avx512,
    ]
}

fn sample_f32(index: usize) -> f32 {
    if index == 0 {
        return -0.0;
    }
    f32::from_bits((index as u32).wrapping_mul(0x9E37_79B9))
}

fn sample_f64(index: usize) -> f64 {
    if index == 1 {
        return -0.0;
    }
    f64::from_bits((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[test]
fn mapped_and_pair_leaves_match_the_scalar_tree_on_every_available_isa() {
    let lengths = [
        0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 2048,
    ];

    for length in lengths {
        let scalar_f32 = mapped_at(LeafKind::Scalar, length, sample_f32);
        let scalar_f64 = mapped_at(LeafKind::Scalar, length, sample_f64);
        let scalar_pair = pair_at(LeafKind::Scalar, length, |index| {
            (sample_f32(index), sample_f32(index.wrapping_mul(3)))
        });
        let scalar_pair_f64 = pair_at(LeafKind::Scalar, length, |index| {
            (sample_f64(index), sample_f64(index.wrapping_add(1)))
        });

        for kind in kinds() {
            if resolve(kind) != kind {
                continue;
            }

            let wide_f32 = mapped_at(kind, length, sample_f32);
            let wide_f64 = mapped_at(kind, length, sample_f64);
            let wide_pair = pair_at(kind, length, |index| {
                (sample_f32(index), sample_f32(index.wrapping_mul(3)))
            });
            let wide_pair_f64 = pair_at(kind, length, |index| {
                (sample_f64(index), sample_f64(index.wrapping_add(1)))
            });

            assert_eq!(
                wide_f32.to_bits(),
                scalar_f32.to_bits(),
                "f32 {length} {kind:?}"
            );
            assert_eq!(
                wide_f64.to_bits(),
                scalar_f64.to_bits(),
                "f64 {length} {kind:?}"
            );
            assert_eq!(wide_pair.0.to_bits(), scalar_pair.0.to_bits());
            assert_eq!(wide_pair.1.to_bits(), scalar_pair.1.to_bits());
            assert_eq!(wide_pair_f64.0.to_bits(), scalar_pair_f64.0.to_bits());
            assert_eq!(wide_pair_f64.1.to_bits(), scalar_pair_f64.1.to_bits());
        }
    }
}

#[test]
fn the_runtime_ceiling_never_selects_a_disabled_leaf() {
    assert_eq!(leaf_for(CpuFeatures::NONE), LeafKind::Scalar);

    let host = CpuFeatures::detect();
    assert_eq!(leaf_for(host), LeafKind::host());
    assert_eq!(leaf_for(host.restrict(CpuFeatures::ALL)), LeafKind::host());

    if host.sse2() {
        assert_eq!(leaf_for(CpuFeatures::NONE.with_sse2(true)), LeafKind::Sse);
    }
    if host.avx2() {
        assert_eq!(
            leaf_for(CpuFeatures::NONE.with_sse2(true).with_avx2(true)),
            LeafKind::Avx2
        );
    }
}
