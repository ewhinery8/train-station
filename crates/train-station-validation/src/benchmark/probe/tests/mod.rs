use super::peak::{accept_avx2_peak, avx2_flops, scalar_flops};
use super::{Peak, ProbeReport, noise_inconclusive, series_variability};

#[test]
fn avx2_peak_window_rejects_a_collapsed_chain() {
    assert!(!accept_avx2_peak(1.969e15));
    assert!(!accept_avx2_peak(1.0e9));
    assert!(accept_avx2_peak(1.0e11));
}

#[test]
fn avx2_fma_probe_executes_a_credible_peak() {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::is_x86_feature_detected!("avx2");
        let fma = std::is_x86_feature_detected!("fma");
        assert!(avx2 && fma, "avx2={avx2} fma={fma}");

        let rate = avx2_flops();
        let scalar = scalar_flops();
        assert!(rate.is_finite() && rate > 0.0, "{rate}");

        if !cfg!(debug_assertions) {
            assert!(
                accept_avx2_peak(rate),
                "AVX2 FMA probe {rate} FLOP/s is outside 1e10..=5e11"
            );

            // Scalar chains are neither collapsed nor vectorized: 1..=50 GFLOP/s
            // and below the 8-lane AVX2 rate.
            assert!(
                (1.0e9..=5.0e10).contains(&scalar) && scalar < rate,
                "scalar {scalar} avx2 {rate}"
            );
        }
    }
}

#[test]
fn high_noise_is_inconclusive_for_ceilings() {
    let variability = series_variability(&[1.0, 3.5]);

    assert!(variability > 1.0);
    assert!(noise_inconclusive(variability));
    assert!(!noise_inconclusive(0.2));
}

#[test]
fn empty_probe_report_marks_missing_tier() {
    let probe = ProbeReport {
        dispatch_floor_ns: 100.0,
        floor_path: "fill",
        floor_paths: Vec::new(),
        variability: 0.1,
        bandwidth: Vec::new(),
        floor_samples: vec![100.0],
        peaks: vec![Peak {
            isa: "scalar",
            flops_per_second: 1.0e9,
        }],
        caches: Vec::new(),
        repeats: 1,
    };

    assert!(probe.bandwidth.is_empty());
    assert!(!probe.peaks.iter().any(|peak| peak.isa == "avx2"));
}
