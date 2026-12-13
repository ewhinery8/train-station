//! Cast bits, promotion and gradient dtypes. Expected bits are literals worked out by hand
//! from the rule (sign | quiet bit | payload), not computed by the code under test.

pub(super) mod numeric_tests;
pub(super) mod simd;

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::ErrorKind;
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

fn kernel_names(prefix: &str) -> Vec<String> {
    let mut names = vec![format!("{prefix}_cpu_scalar")];
    for (isa, suffix) in [(Isa::Sse, "sse"), (Isa::Avx2, "avx2")] {
        if isa.host_available() {
            names.push(format!("{prefix}_cpu_{suffix}"));
        }
    }
    names
}

fn forced<R>(kernel: &str, schedule: &str, body: impl FnOnce() -> R) -> R {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("install")
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, 1),
        ))
        .build()
        .expect("runtime");
    runtime.enter(body)
}

const WIDEN: [(u32, u64); 6] = [
    (0x7F80_0001, 0x7FF8_0000_2000_0000),
    (0xFFC0_1234, 0xFFF8_0246_8000_0000),
    (0x7FC0_0000, 0x7FF8_0000_0000_0000),
    (0xFF80_0001, 0xFFF8_0000_2000_0000),
    (0x7FBF_FFFF, 0x7FFF_FFFF_E000_0000),
    (0x8000_0000, 0x8000_0000_0000_0000),
];

const NARROW: [(u64, u32); 8] = [
    (0xFFF8_0000_0000_1234, 0xFFC0_0000),
    (0x7FF0_0000_0000_0001, 0x7FC0_0000),
    (0x7FF1_2345_6789_ABCD, 0x7FC9_1A2B),
    (0xFFF0_0000_0000_0001, 0xFFC0_0000),
    (0x7FFF_FFFF_E000_0000, 0x7FFF_FFFF),
    (0x7FF0_0000_0000_0000, 0x7F80_0000),
    (0x8000_0000_0000_0000, 0x8000_0000),
    (0x47EF_FFFF_E000_0000, 0x7F7F_FFFF),
];

#[test]
fn widening_is_exact_and_nans_follow_the_bit_rule_on_every_isa() {
    // 1..=33 elements cover the 4, 8 and 16 lane bodies, their masked tails and scalar cleanup.
    for kernel in kernel_names("cast_f32_to_f64") {
        for schedule in ["serial-scalar-cleanup", "serial-masked-edge"] {
            if schedule == "serial-masked-edge" && !kernel.ends_with("avx2") {
                continue;
            }
            forced(&kernel, schedule, || {
                for count in 1..=33usize {
                    let source: Vec<u32> = (0..count).map(|index| WIDEN[index % 6].0).collect();
                    let tensor = Tensor::from_slice(
                        &source
                            .iter()
                            .map(|&bits| f32::from_bits(bits))
                            .collect::<Vec<_>>(),
                    )
                    .expect("source");

                    let wide = tensor.cast(&F64_DTYPE).expect("cast");
                    assert_eq!(wide.dtype().identity(), F64_DTYPE.identity());
                    let got: Vec<u64> = wide
                        .to_vec::<f64>()
                        .expect("values")
                        .iter()
                        .map(|value| value.to_bits())
                        .collect();
                    let want: Vec<u64> = (0..count).map(|index| WIDEN[index % 6].1).collect();

                    assert_eq!(got, want, "{kernel} {schedule} n={count}");
                }
            });
        }
    }
}

#[test]
fn narrowing_rounds_to_even_overflows_to_infinity_and_nans_follow_the_bit_rule() {
    for kernel in kernel_names("cast_f64_to_f32") {
        for schedule in ["serial-scalar-cleanup", "serial-masked-edge"] {
            if schedule == "serial-masked-edge" && !kernel.ends_with("avx2") {
                continue;
            }
            forced(&kernel, schedule, || {
                for count in 1..=33usize {
                    let source: Vec<f64> = (0..count)
                        .map(|index| f64::from_bits(NARROW[index % 8].0))
                        .collect();

                    let narrow = Tensor::from_slice(&source)
                        .expect("source")
                        .cast(&F32_DTYPE)
                        .expect("cast");
                    let got: Vec<u32> = narrow
                        .to_vec::<f32>()
                        .expect("values")
                        .iter()
                        .map(|value| value.to_bits())
                        .collect();
                    let want: Vec<u32> = (0..count).map(|index| NARROW[index % 8].1).collect();

                    assert_eq!(got, want, "{kernel} {schedule} n={count}");
                }
            });
        }
    }
}

#[allow(clippy::min_ident_chars)]
#[test]
fn ties_round_to_even_and_the_overflow_midpoint_rounds_up() {
    let one = 1.0f64;
    let half_ulp = 2f64.powi(-24);
    let values = [
        one + half_ulp,             // tie below 1+2^-23: stays 1.0 (even)
        one + 3.0 * half_ulp,       // tie between odd and even: 1+2^-22
        3.402_823_567_797_336_6e38, // midpoint of f32::MAX and 2^128: ties to even = infinity
        3.402_823_567_797_336_2e38, // just below the midpoint: f32::MAX
        1e-46,                      // below half the smallest subnormal: +0
        -1e-46,
    ];

    let narrow = Tensor::from_slice(&values)
        .expect("values")
        .cast(&F32_DTYPE)
        .expect("cast");
    let bits: Vec<u32> = narrow
        .to_vec::<f32>()
        .expect("values")
        .iter()
        .map(|v| v.to_bits())
        .collect();

    assert_eq!(
        bits,
        [
            0x3F80_0000,
            0x3F80_0002,
            0x7F80_0000,
            0x7F7F_FFFF,
            0x0000_0000,
            0x8000_0000
        ]
    );
}

#[test]
fn strided_offset_and_empty_sources_cast_in_logical_order() {
    let base: Vec<f32> = (0..24).map(|index| index as f32 * 0.5 + 0.1).collect();
    let matrix = Tensor::from_iter(base.iter().copied(), &[4, 6]).expect("matrix");
    let view = matrix.transpose(0, 1).expect("view");
    let wide = view.cast(&F64_DTYPE).expect("cast");
    assert_eq!(wide.shape(), &[6, 4]);

    let mut want = Vec::new();
    for column in 0..6 {
        for row in 0..4 {
            want.push(f64::from(base[row * 6 + column]));
        }
    }
    assert_eq!(wide.to_vec::<f64>().expect("values"), want);

    let sliced = Tensor::from_slice(&base)
        .expect("base")
        .slice(0, crate::SliceRange::new(3, 20))
        .expect("view");
    let back = sliced
        .cast(&F64_DTYPE)
        .expect("wide")
        .cast(&F32_DTYPE)
        .expect("narrow");
    assert_eq!(back.to_vec::<f32>().expect("values"), base[3..20]);

    let empty = Tensor::zeros(&[0, 3])
        .expect("empty")
        .cast(&F64_DTYPE)
        .expect("cast");
    assert_eq!((empty.shape(), empty.numel()), (&[0usize, 3][..], 0));

    let same = sliced.cast(&F32_DTYPE).expect("same dtype");
    assert!(same.dtype().identity() == F32_DTYPE.identity());
}

#[test]
fn a_target_outside_the_runtime_catalog_is_a_checked_dtype_error() {
    let outsider = crate::Dtype::try_new(crate::dtype::DtypeSpec {
        identity: crate::dtype::DtypeIdentity {
            name: "outsider",
            version: "1.0.0",
        },
        width: 4,
        alignment: 4,
        element_stride: 4,
        caps: F32_DTYPE.caps(),
        zero: &[0; 4],
    })
    .expect("descriptor");

    let values = Tensor::from_slice(&[1.0f32]).expect("values");
    let error = values.cast(&outsider).expect_err("not installed");
    assert_eq!(error.kind(), ErrorKind::Dtype);
}

#[allow(clippy::min_ident_chars)]
#[test]
fn mixed_binary_ops_promote_to_f64_in_either_order_with_exact_operands() {
    let narrow_values = [1.0f32, 0.1, 3.0e-40, -2.5];
    let wide_values = [1.0 + 2f64.powi(-40), 0.1, 1.0e-300, 2f64.powi(-60)];
    let narrow = Tensor::from_slice(&narrow_values).expect("narrow");
    let wide = Tensor::from_slice(&wide_values).expect("wide");
    for (first, second, reversed) in [(&narrow, &wide, false), (&wide, &narrow, true)] {
        let sum = first.add(second).expect("add");
        assert_eq!(sum.dtype().identity(), F64_DTYPE.identity());
        let got = sum.to_vec::<f64>().expect("values");

        for index in 0..4 {
            let (a, b) = (f64::from(narrow_values[index]), wide_values[index]);
            // Addition is commutative, so either operand order gives the same bits.
            assert_eq!(
                got[index].to_bits(),
                (a + b).to_bits(),
                "add {index} reversed={reversed}"
            );
        }

        let product = first
            .mul(second)
            .expect("mul")
            .to_vec::<f64>()
            .expect("values");
        let want = f64::from(narrow_values[1]) * wide_values[1];
        assert_eq!(product[1].to_bits(), want.to_bits());
    }

    // A 0-dim F64 does not outrank a dimensioned F32 (ATen `result_type`):
    // the result is F32 and the scalar rounds to F32 first, as in LibTorch.
    let scalar = Tensor::scalar(0.1f64).expect("scalar");
    let rounded = narrow.add(&scalar).expect("add");
    assert_eq!(rounded.dtype().identity(), F32_DTYPE.identity());

    let want: Vec<u32> = narrow_values
        .iter()
        .map(|value| (value + 0.1f64 as f32).to_bits())
        .collect();

    let got: Vec<u32> = rounded
        .to_vec::<f32>()
        .expect("values")
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(got, want);

    // Same dtype: no cast node, same dtype out.
    assert_eq!(
        narrow.add(&narrow).expect("add").dtype().identity(),
        F32_DTYPE.identity()
    );
}

#[test]
fn in_place_updates_cannot_change_dtype() {
    // A wider real float is accepted (ATen's `canCast`): the result rounds once into the F32
    // target, which keeps its dtype. A complex source would change the category and is refused.
    let wide = Tensor::from_slice(&[0.5f64, 0.25]).expect("wide");
    let complex = Tensor::from_slice(&[0.5f64, 0.25])
        .expect("complex source")
        .cast(&crate::dtype::C64_DTYPE)
        .expect("complex");
    let wanted = [[1.5f32, 2.25], [0.5, 1.75], [0.5, 0.5], [2.0, 8.0]];

    for (index, wanted) in wanted.iter().enumerate() {
        let mut narrow = Tensor::from_slice(&[1.0f32, 2.0]).expect("narrow");
        let before = narrow.to_vec::<f32>().expect("values");
        let result = match index {
            0 => narrow.add_(&wide),
            1 => narrow.sub_(&wide),
            2 => narrow.mul_(&wide),
            _ => narrow.div_(&wide),
        };
        result.expect("a wider real float source");
        assert_eq!(narrow.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(narrow.to_vec::<f32>().expect("values"), *wanted);

        let mut kept = Tensor::from_slice(&before).expect("kept");
        for result in [
            kept.add_(&complex),
            kept.sub_(&complex),
            kept.mul_(&complex),
            kept.div_(&complex),
        ] {
            assert_eq!(result.expect_err("complex source").kind(), ErrorKind::Dtype);
        }
        assert_eq!(kept.to_vec::<f32>().expect("values"), before);
    }

    let mut target = Tensor::from_slice(&[1.0f64, 2.0]).expect("target");
    target
        .add_(&Tensor::from_slice(&[0.5f32, 0.25]).expect("narrow"))
        .expect("f64 absorbs f32");

    assert_eq!(target.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(target.to_vec::<f64>().expect("values"), [1.5, 2.25]);
}

#[test]
fn mixed_backward_returns_each_gradient_in_its_source_dtype() {
    let narrow = Tensor::from_slice(&[1.0f32, 2.0, 3.0])
        .expect("narrow")
        .requires_grad(true)
        .expect("leaf");
    let wide = Tensor::from_slice(&[0.5f64, 0.25, 0.125])
        .expect("wide")
        .requires_grad(true)
        .expect("leaf");
    let loss = narrow.mul(&wide).expect("mul").sum().expect("sum");
    assert_eq!(loss.dtype().identity(), F64_DTYPE.identity());

    loss.backward().expect("backward");
    let narrow_grad = narrow.grad().expect("narrow gradient");
    let wide_grad = wide.grad().expect("wide gradient");

    assert_eq!(narrow_grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(
        narrow_grad.to_vec::<f32>().expect("values"),
        [0.5, 0.25, 0.125]
    );
    assert_eq!(wide_grad.to_vec::<f64>().expect("values"), [1.0, 2.0, 3.0]);
}

#[test]
fn cast_vjp_rounds_the_cotangent_back_to_the_source_dtype() {
    let leaf = Tensor::from_slice(&[0.1f32, 0.2])
        .expect("leaf")
        .requires_grad(true)
        .expect("leaf");
    let wide = leaf.cast(&F64_DTYPE).expect("cast");
    let seed = Tensor::from_slice(&[1.0 + 2f64.powi(-40), 3.0]).expect("seed");

    wide.mul(&wide)
        .expect("mul")
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .expect("backward");

    let gradient = leaf.grad().expect("gradient");
    assert_eq!(gradient.dtype().identity(), F32_DTYPE.identity());

    let x = f64::from(0.1f32);
    // d/dx x*x with the product rule: seed*x + seed*x in F64, rounded once to F32 by the cast VJP.
    let want = ((1.0 + 2f64.powi(-40)) * x + (1.0 + 2f64.powi(-40)) * x) as f32;
    assert_eq!(
        gradient.to_vec::<f32>().expect("values")[0].to_bits(),
        want.to_bits()
    );
}
