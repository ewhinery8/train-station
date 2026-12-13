use train_station::kernel::IsaLane;
use train_station::runtime::CpuFeatures;
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::super::exhaustive_isa::ForcedIsa;
use super::super::exhaustive_unary::run_candidate;
use super::super::exhaustive_unary::{CLAMP_MAX, CLAMP_MIN};
use super::{FusedLane, require_tile, supports};

#[test]
fn fused_attribute_chunks_match_direct_bits_on_each_available_isa() {
    let special = [
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0xffc0_0001,
        0x7f80_0001,
        0xff80_0001,
    ];

    let host = CpuFeatures::detect();
    for family in ["clamp", "leaky_relu", "gelu"] {
        for length in [4095, 4096, 4097, 1 << 20] {
            let inputs: Vec<_> = (0..length)
                .map(|index| f32::from_bits(special[index % special.len()]))
                .collect();
            let direct = run_candidate(family, &inputs).unwrap().unwrap();

            for isa in ForcedIsa::ALL {
                if (isa == ForcedIsa::Sse2 && !host.sse2())
                    || (isa == ForcedIsa::Avx2 && !(host.avx2() && host.fma()))
                {
                    continue;
                }

                let lane = FusedLane::new(family, isa, length).unwrap();
                let actual = lane.run(&inputs).unwrap();
                assert_eq!(actual.len(), inputs.len());
                for (index, (actual, expected)) in actual.iter().zip(&direct).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{family} {isa:?} {length} {index}"
                    );
                }
            }
        }
    }
}

#[test]
fn an_unfused_artifact_cannot_certify_tile_coverage() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::from_slice(&vec![0.0f32; 1025]).unwrap();
        let artifact = input
            .clamp(CLAMP_MIN, CLAMP_MAX)
            .unwrap()
            .executable()
            .unwrap();
        assert!(require_tile(&artifact, IsaLane::Scalar).is_err());
    });

    assert!(supports("clamp") && supports("leaky_relu") && supports("gelu"));
    assert!(!supports("silu"));
}
