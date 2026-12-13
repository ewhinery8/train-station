//! Dtype and requested-gradient boundaries; external parity belongs to validation.

use crate::dtype::{Bf16, F16, Half};
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn integral_wrapped_exponents_keep_each_floating_width() {
    let single = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
    assert_eq!(
        single.pow_scalar(3).unwrap().to_vec::<f32>().unwrap(),
        [8.0, 27.0]
    );

    let double = Tensor::from_slice(&[2.0f64, 3.0]).unwrap();
    assert_eq!(
        double.pow_scalar(3i64).unwrap().to_vec::<f64>().unwrap(),
        [8.0, 27.0]
    );

    for boolean in [false, true] {
        let expected = if boolean { [2.0, 3.0] } else { [1.0, 1.0] };
        assert_eq!(
            single.pow_scalar(boolean).unwrap().to_vec::<f32>().unwrap(),
            expected
        );
    }

    for dtype in [&crate::F16_DTYPE, &crate::BF16_DTYPE] {
        let half = single.cast(dtype).unwrap();
        let result = half.pow_scalar(3).unwrap();
        assert_eq!(result.dtype().identity(), dtype.identity());
        assert_eq!(
            result
                .cast(&crate::F32_DTYPE)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [8.0, 27.0]
        );
    }
}

#[test]
fn scalar_power_keys_distinguish_double_nan_snapshots_and_keep_legacy_widenings() {
    use crate::operation::Operation;

    let signaling = f64::from_bits(0x7ff0_0000_0000_0001);
    let quiet = f64::from_bits(0x7ff8_0000_0000_0001);
    let other_payload = f64::from_bits(0x7ff8_0000_0000_0002);
    let keys = [signaling, quiet, other_payload]
        .map(|value| super::super::PowScalar::key(&value.into()).unwrap());

    assert_ne!(keys[0], keys[1]);
    assert_ne!(keys[1], keys[2]);

    for value in [1.25f32, -0.0, f32::INFINITY, f32::from_bits(0x7fc1_2345)] {
        let key = super::super::PowScalar::key(&f64::from(value).into()).unwrap();
        assert_eq!(key.as_bytes(), value.to_le_bytes());
    }

    let runtime = Runtime::builder()
        .plan_cache_limit(8, 1024 * 1024)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f64]).unwrap();
        let first = input.pow_scalar(signaling).unwrap().executable().unwrap();
        let second = input.pow_scalar(quiet).unwrap().executable().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &second));
        assert!(
            first.run(&runtime, &[&input]).unwrap()[0]
                .to_vec::<f64>()
                .unwrap()[0]
                .is_nan()
        );
        assert_eq!(
            second.run(&runtime, &[&input]).unwrap()[0]
                .to_vec::<f64>()
                .unwrap(),
            [1.0]
        );
    });
}

#[test]
fn f64_power_preserves_precision_and_empty_broadcasts() {
    let base = Tensor::from_slice(&[2.0f64]).unwrap();
    let exponent = 1.0 + 2.0f64.powi(-40);
    assert!(base.pow_scalar(exponent).unwrap().to_vec::<f64>().unwrap()[0] > 2.0);

    let empty = Tensor::from_iter([0.0f64; 0], &[0, 3]).unwrap();
    let exponent = Tensor::from_iter([2.0f64; 3], &[1, 3]).unwrap();
    assert_eq!(empty.pow(&exponent).unwrap().shape(), &[0, 3]);
    assert_eq!(empty.pow_scalar(2.0).unwrap().numel(), 0);
}

#[test]
fn f64_forward_specials_are_invariant_across_isa_and_tails() {
    let bases = [
        0.0f64,
        -0.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(1),
        1.0,
        4.0,
    ];
    let exponents = [0.0f64, 3.0, 0.5, -1.0, 3.0, 0.0, 1.0, f64::NAN, 0.5];
    let expected = [
        1.0f64,
        -0.0,
        f64::NAN,
        0.0,
        f64::NEG_INFINITY,
        1.0,
        f64::from_bits(1),
        1.0,
        2.0,
    ];
    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        let kernel = format!("pow_f64_cpu_{suffix}");

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(&kernel, "1.0.0"))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let output = Tensor::from_slice(&bases)
                .unwrap()
                .pow(&Tensor::from_slice(&exponents).unwrap())
                .unwrap()
                .to_vec::<f64>()
                .unwrap();

            for (actual, expected) in output.iter().zip(expected) {
                assert!(if expected.is_nan() {
                    actual.is_nan()
                } else {
                    actual.to_bits() == expected.to_bits()
                });
            }
        });
    }
}

#[test]
fn f64_nonuniform_seed_reduces_both_broadcast_gradients() {
    let base = Tensor::from_iter([2.0f64, 4.0], &[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_iter([2.0f64, 3.0], &[1, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_iter([0.5f64, -2.0, 1.5, -0.25], &[2, 2]).unwrap();

    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(base.grad().unwrap().to_vec::<f64>().unwrap(), [-22.0, 0.0]);
    let actual = exponent.grad().unwrap().to_vec::<f64>().unwrap();

    for (actual, expected) in actual.into_iter().zip([
        50.0 * std::f64::consts::LN_2,
        -48.0 * std::f64::consts::LN_2,
    ]) {
        assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs());
    }
}

fn half_base_gradient<H: Half>() {
    let base = Tensor::from_slice(&[H::narrow(2.0), H::narrow(4.0), H::narrow(-2.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_slice(&[H::narrow(3.0)]).unwrap();
    let seed = Tensor::from_slice(&[H::narrow(0.5), H::narrow(-2.0), H::narrow(0.25)]).unwrap();
    let output = base.pow(&exponent).unwrap();

    assert_eq!(
        output
            .to_vec::<H>()
            .unwrap()
            .into_iter()
            .map(H::widen)
            .collect::<Vec<_>>(),
        [8.0, 64.0, -8.0]
    );

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(
        base.grad()
            .unwrap()
            .to_vec::<H>()
            .unwrap()
            .into_iter()
            .map(H::widen)
            .collect::<Vec<_>>(),
        [6.0, -96.0, 3.0]
    );

    let empty = Tensor::from_slice::<H>(&[]).unwrap();
    assert_eq!(empty.pow_scalar(0.5).unwrap().numel(), 0);
}

#[test]
fn half_power_and_seeded_vjp_preserve_the_primal_dtype() {
    half_base_gradient::<F16>();
    half_base_gradient::<Bf16>();
}

#[test]
fn half_tensor_exponent_subtraction_preserves_rounded_integer_parity() {
    fn check<H: Half>(exponent: f32) {
        let base = Tensor::from_slice(&[H::narrow(-1.0)])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let exponent_tensor = Tensor::from_slice(&[H::narrow(exponent)]).unwrap();

        base.pow(&exponent_tensor)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[H::narrow(1.0)]).unwrap()),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(
            base.grad().unwrap().to_vec::<H>().unwrap()[0].widen(),
            exponent
        );
    }
    check::<F16>(4096.0);
    check::<Bf16>(512.0);
}

#[test]
fn scalar_half_root_shortcuts_follow_the_original_exponent() {
    let half =
        Tensor::from_slice(&[F16::from_f32(-0.0), F16::from_f32(f32::NEG_INFINITY)]).unwrap();
    let result = half.pow_scalar(0.5).unwrap().to_vec::<F16>().unwrap();
    assert_eq!(result[0].to_bits(), 0);
    assert_eq!(result[1].to_f32(), f32::INFINITY);

    let bfloat =
        Tensor::from_slice(&[Bf16::from_f32(-0.0), Bf16::from_f32(f32::NEG_INFINITY)]).unwrap();
    let result = bfloat.pow_scalar(0.5).unwrap().to_vec::<Bf16>().unwrap();
    assert_eq!(result[0].to_bits(), 0x8000);
    assert!(result[1].to_f32().is_nan());

    // It rounds to BF16 0.5, but is not eligible for the original-scalar sqrt shortcut.
    let result = bfloat
        .pow_scalar(0.5001f64)
        .unwrap()
        .to_vec::<Bf16>()
        .unwrap();
    assert_eq!(result[0].to_bits(), 0);
    assert_eq!(result[1].to_f32(), f32::INFINITY);
}

#[test]
fn requested_f32_gradients_keep_the_fused_path_bits() {
    fn gradients(demand: [bool; 2]) -> [Option<Vec<u32>>; 2] {
        let base = Tensor::from_slice(&[1.0f32, 0.0, -2.0, 2.0, f32::MIN_POSITIVE])
            .unwrap()
            .requires_grad(demand[0])
            .unwrap();
        let exponent = Tensor::from_slice(&[f32::MAX, 0.0, 3.0, -0.5, -2.0])
            .unwrap()
            .requires_grad(demand[1])
            .unwrap();
        let seed = Tensor::from_slice(&[-0.0f32, f32::INFINITY, -0.5, 2.0, 0.0]).unwrap();

        base.pow(&exponent)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..Default::default()
            })
            .unwrap();

        [base, exponent].map(|input| {
            input.grad().map(|gradient| {
                gradient
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            })
        })
    }

    let both = gradients([true, true]);
    assert_eq!(gradients([true, false])[0], both[0]);
    assert_eq!(gradients([false, true])[1], both[1]);
}

macro_rules! assert_half_joint {
    ($half:ty) => {{
        let bits = |demand: [bool; 2]| {
            half_demand::<$half>(demand).map(|slot| {
                slot.map(|values| {
                    values
                        .into_iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                })
            })
        };

        let both = bits([true, true]);
        assert_eq!(bits([true, false])[0], both[0]);
        assert_eq!(bits([false, true])[1], both[1]);
    }};
}

#[test]
fn requested_wide_slots_match_the_joint_partials() {
    let both = wide_gradients(false);
    assert_eq!(wide_gradients_demand(false, [true, false])[0], both[0]);
    assert_eq!(wide_gradients_demand(false, [false, true])[1], both[1]);

    let strided = wide_gradients(true);
    assert_eq!(wide_gradients_demand(true, [true, false])[0], strided[0]);
    assert_eq!(wide_gradients_demand(true, [false, true])[1], strided[1]);

    assert_half_joint!(F16);
    assert_half_joint!(Bf16);
}

fn wide_gradients(strided: bool) -> [Option<Vec<u64>>; 2] {
    wide_gradients_demand(strided, [true, true])
}

fn wide_gradients_demand(strided: bool, demand: [bool; 2]) -> [Option<Vec<u64>>; 2] {
    let mut base = Tensor::from_slice(&[2.0f64, 4.0, 0.5, 8.0]).unwrap();
    let mut exponent = Tensor::from_slice(&[3.0f64, 2.0, -1.0, 0.0]).unwrap();

    if strided {
        base = base.reshape(&[2, 2]).unwrap().transpose(0, 1).unwrap();
        exponent = exponent.reshape(&[2, 2]).unwrap().transpose(0, 1).unwrap();
    }

    let base = base.requires_grad(demand[0]).unwrap();
    let exponent = exponent.requires_grad(demand[1]).unwrap();
    let mut seed = Tensor::from_slice(&[0.5f64, -2.0, 1.5, -0.25]).unwrap();
    if strided {
        seed = seed.reshape(&[2, 2]).unwrap();
    }

    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    [base, exponent].map(|input| {
        input.grad().map(|gradient| {
            gradient
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect()
        })
    })
}

fn half_demand<H: Half>(demand: [bool; 2]) -> [Option<Vec<H>>; 2] {
    let base = Tensor::from_slice(&[H::narrow(2.0), H::narrow(4.0), H::narrow(-2.0)])
        .unwrap()
        .requires_grad(demand[0])
        .unwrap();
    let exponent = Tensor::from_slice(&[H::narrow(3.0), H::narrow(0.5), H::narrow(2.0)])
        .unwrap()
        .requires_grad(demand[1])
        .unwrap();
    let seed = Tensor::from_slice(&[H::narrow(0.5), H::narrow(-2.0), H::narrow(0.25)]).unwrap();
    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            ..Default::default()
        })
        .unwrap();

    [base, exponent].map(|input| input.grad().map(|gradient| gradient.to_vec::<H>().unwrap()))
}
