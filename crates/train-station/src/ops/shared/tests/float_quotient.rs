//! Every registered lane of the float `div_trunc` and `fmod` kernels (scalar, SSE2, AVX2,
//! AVX-512) against the host's `trunc(a / b)` and `a % b`, bit for bit, on a grid of the values
//! that decide them (signed zeros, halves, subnormals, the integral limit of the format,
//! infinities and NaN, nonzero divisors on the grid; zero divisors in the test at the end), a 37-element row with a vector tail and a row
//! long enough for a worker team. A lane the host cannot execute is skipped.

use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

/// A float the kernels run on, with the host definitions of the two operations.
trait Real: crate::dtype::Element + Copy + std::fmt::Debug {
    fn grid() -> Vec<Self>;
    fn quotient(left: Self, right: Self) -> Self;
    fn fmod(left: Self, right: Self) -> Self;
    fn is_nan(self) -> bool;
    fn is_zero(self) -> bool;
    fn bits(self) -> u64;
}

macro_rules! real {
    ($ty:ty, $bits:ty, $integral:expr, $subnormal:expr) => {
        impl Real for $ty {
            fn grid() -> Vec<Self> {
                let limit: $ty = $integral;
                let mut values = vec![
                    0.0,
                    -0.0,
                    0.25,
                    -0.25,
                    0.5,
                    -0.5,
                    0.75,
                    1.0,
                    -1.0,
                    1.5,
                    2.5,
                    -2.5,
                    3.5,
                    -3.5,
                    7.0,
                    -7.0,
                    0.1,
                    -0.1,
                    $subnormal,
                    -$subnormal,
                    1.0e10,
                    -1.0e10,
                    limit - 1.5,
                    limit - 0.5,
                    limit,
                    -limit,
                    limit * 2.0,
                    <$ty>::MAX,
                    <$ty>::MIN,
                    <$ty>::INFINITY,
                    <$ty>::NEG_INFINITY,
                    <$ty>::NAN,
                ];
                values.dedup_by(|first, second| first.to_bits() == second.to_bits());
                values
            }

            fn quotient(left: Self, right: Self) -> Self {
                (left / right).trunc()
            }

            fn fmod(left: Self, right: Self) -> Self {
                left % right
            }

            fn is_nan(self) -> bool {
                <$ty>::is_nan(self)
            }

            fn is_zero(self) -> bool {
                self == 0.0
            }

            fn bits(self) -> u64 {
                u64::from(<$ty>::to_bits(self) as $bits)
            }
        }
    };
}
real!(f32, u32, 8_388_608.0, 1.0e-40);
real!(f64, u64, 4_503_599_627_370_496.0, 1.0e-310);

/// The grid as pairs with a nonzero divisor, then the 37-element prefix and a long repetition.
fn rows<T: Real>() -> Vec<(Vec<T>, Vec<T>)> {
    let grid = T::grid();
    let mut left = Vec::new();
    let mut right = Vec::new();
    for &dividend in &grid {
        for &divisor in grid.iter().filter(|value| !value.is_zero()) {
            left.push(dividend);
            right.push(divisor);
        }
    }

    let short = (left[..37].to_vec(), right[..37].to_vec());
    let long = (0..100_003)
        .map(|index| (left[index % left.len()], right[(index * 7) % right.len()]))
        .unzip();

    vec![(left, right), short, long]
}

fn forced_run<T: Real>(
    kernel: (&str, &str),
    operation: fn(&Tensor, &Tensor) -> Result<Tensor, crate::error::TensorError>,
    inputs: (&[T], &[T]),
) -> Vec<T> {
    let runtime = Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force(kernel.0, kernel.1))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let out = runtime.enter(|| {
        let left = Tensor::from_slice(inputs.0).unwrap();
        let right = Tensor::from_slice(inputs.1).unwrap();
        operation(&left, &right).unwrap().to_vec::<T>().unwrap()
    });

    assert_eq!(runtime.selected_paths()[0].name, kernel.0);
    out
}

fn isa_of(name: &str) -> Option<Isa> {
    [
        ("_sse", Isa::Sse),
        ("_avx2", Isa::Avx2),
        ("_avx512", Isa::Avx512),
    ]
    .into_iter()
    .find_map(|(suffix, isa)| name.ends_with(suffix).then_some(isa))
}

/// Runs every lane of `kernels` on the rows and compares with `expected`; returns the lanes run.
fn check<T: Real>(
    kernels: &[(&str, &str)],
    operation: fn(&Tensor, &Tensor) -> Result<Tensor, crate::error::TensorError>,
    expected: fn(T, T) -> T,
) -> Vec<String> {
    let mut ran = Vec::new();
    for &(name, version) in kernels {
        if isa_of(name).is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        for (left, right) in rows::<T>() {
            let out = forced_run::<T>((name, version), operation, (&left, &right));
            assert_eq!(out.len(), left.len());

            for index in 0..left.len() {
                let want = expected(left[index], right[index]);
                let got = out[index];

                assert!(
                    got.bits() == want.bits() || (got.is_nan() && want.is_nan()),
                    "{name} row {} index {index}: {:?} op {:?} gave {got:?}, expected {want:?}",
                    left.len(),
                    left[index],
                    right[index],
                );
            }
        }

        ran.push(name.to_string());
    }

    ran
}

/// Scalar and SSE on every x86 host; ARM64 hosts have only the scalar lane.
const LEAST_LANES: usize = if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
    2
} else {
    1
};

#[test]
fn div_trunc_lanes_match_the_host_definition() {
    let f32_lanes = [
        ("div_trunc_cpu_scalar", "1.0.0"),
        ("div_trunc_cpu_sse", "1.0.0"),
        ("div_trunc_cpu_avx2", "1.0.0"),
        ("div_trunc_cpu_avx512", "1.0.0"),
    ];
    let f64_lanes = [
        ("div_trunc_f64_cpu_scalar", "1.0.0"),
        ("div_trunc_f64_cpu_sse", "1.0.0"),
        ("div_trunc_f64_cpu_avx2", "1.0.0"),
        ("div_trunc_f64_cpu_avx512", "1.0.0"),
    ];

    let ran = check::<f32>(&f32_lanes, Tensor::div_trunc, f32::quotient);
    assert!(ran.len() >= LEAST_LANES, "{ran:?}");
    let ran = check::<f64>(&f64_lanes, Tensor::div_trunc, f64::quotient);
    assert!(ran.len() >= LEAST_LANES, "{ran:?}");
}

#[test]
fn fmod_lanes_match_the_host_definition() {
    let f32_lanes = [
        ("fmod_cpu_scalar", "1.0.0"),
        ("fmod_cpu_sse", "1.0.0"),
        ("fmod_cpu_avx2", "1.0.0"),
        ("fmod_cpu_avx512", "1.0.0"),
    ];
    let f64_lanes = [
        ("fmod_f64_cpu_scalar", "1.0.0"),
        ("fmod_f64_cpu_sse", "1.0.0"),
        ("fmod_f64_cpu_avx2", "1.0.0"),
        ("fmod_f64_cpu_avx512", "1.0.0"),
    ];

    let ran = check::<f32>(&f32_lanes, Tensor::fmod, f32::fmod);
    assert!(ran.len() >= LEAST_LANES, "{ran:?}");
    let ran = check::<f64>(&f64_lanes, Tensor::fmod, f64::fmod);
    assert!(ran.len() >= LEAST_LANES, "{ran:?}");
}

/// The shared F64 truncation (SSE2 compare-and-subtract, scalar and AVX2/AVX-512 rounding
/// instructions) agrees with the host `trunc` on every value of the grid and on each lane
/// position, through the division kernels with a divisor of one.
#[test]
fn f64_truncation_is_exact_at_every_lane_position() {
    let grid = f64::grid();
    for name in [
        "div_trunc_f64_cpu_scalar",
        "div_trunc_f64_cpu_sse",
        "div_trunc_f64_cpu_avx2",
        "div_trunc_f64_cpu_avx512",
    ] {
        if isa_of(name).is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        for shift in 0..8 {
            let mut left = vec![0.0f64; shift];
            left.extend(&grid);
            let right = vec![1.0f64; left.len()];
            let out = forced_run::<f64>((name, "1.0.0"), Tensor::div_trunc, (&left, &right));

            for (index, value) in left.iter().enumerate() {
                let want = value.trunc();
                assert!(
                    out[index].to_bits() == want.to_bits()
                        || (out[index].is_nan() && want.is_nan()),
                    "{name} shift {shift}: trunc({value:?}) gave {:?}",
                    out[index]
                );
            }
        }
    }
}

/// A zero divisor (either sign) anywhere in a row is no failure on any lane: `trunc(a / 0)` is
/// `+-inf` (NaN for `0 / 0`) and `fmod(a, 0)` is NaN, as in LibTorch. The
/// row is checked in a full vector, in the scalar tail and in a late worker partition,
/// bit for bit against the host definitions (a NaN agrees with any NaN).
#[test]
fn a_zero_divisor_gives_the_ieee_result_on_every_lane() {
    type Lanes = [(&'static str, &'static str); 4];
    type Operation = fn(&Tensor, &Tensor) -> Result<Tensor, crate::error::TensorError>;
    fn check<T: Real>(lanes: &Lanes, operation: (Operation, fn(T, T) -> T), values: (T, T, T)) {
        let (operation, host) = operation;
        let (dividend, divisor, zero) = values;

        for &(name, version) in lanes {
            if isa_of(name).is_some_and(|isa| !isa.host_available()) {
                continue;
            }
            for (length, position) in [(37usize, 0usize), (37, 5), (37, 36), (100_003, 99_999)] {
                let runtime = Runtime::builder()
                    .cpu_features(crate::runtime::CpuFeatures::ALL)
                    .dispatch_mode(DispatchMode::force(name, version))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    let left = Tensor::from_slice(&vec![dividend; length]).unwrap();
                    let mut right = vec![divisor; length];
                    right[position] = zero;

                    let out = operation(&left, &Tensor::from_slice(&right).unwrap())
                        .unwrap()
                        .to_vec::<T>()
                        .unwrap();

                    for (index, value) in out.iter().enumerate() {
                        let want = host(dividend, right[index]);
                        assert!(
                            value.bits() == want.bits() || (value.is_nan() && want.is_nan()),
                            "{name} {length} {position} index {index}: {value:?} for {want:?}"
                        );
                    }
                });
            }
        }
    }

    let div_f32: Lanes = [
        ("div_trunc_cpu_scalar", "1.0.0"),
        ("div_trunc_cpu_sse", "1.0.0"),
        ("div_trunc_cpu_avx2", "1.0.0"),
        ("div_trunc_cpu_avx512", "1.0.0"),
    ];
    let div_f64: Lanes = [
        ("div_trunc_f64_cpu_scalar", "1.0.0"),
        ("div_trunc_f64_cpu_sse", "1.0.0"),
        ("div_trunc_f64_cpu_avx2", "1.0.0"),
        ("div_trunc_f64_cpu_avx512", "1.0.0"),
    ];
    let rem_f32: Lanes = [
        ("fmod_cpu_scalar", "1.0.0"),
        ("fmod_cpu_sse", "1.0.0"),
        ("fmod_cpu_avx2", "1.0.0"),
        ("fmod_cpu_avx512", "1.0.0"),
    ];
    let rem_f64: Lanes = [
        ("fmod_f64_cpu_scalar", "1.0.0"),
        ("fmod_f64_cpu_sse", "1.0.0"),
        ("fmod_f64_cpu_avx2", "1.0.0"),
        ("fmod_f64_cpu_avx512", "1.0.0"),
    ];

    for zero in [0.0f32, -0.0] {
        check::<f32>(
            &div_f32,
            (Tensor::div_trunc, f32::quotient),
            (7.5, 2.0, zero),
        );
        check::<f32>(&rem_f32, (Tensor::fmod, f32::fmod), (7.5, 2.0, zero));
    }

    for zero in [0.0f64, -0.0] {
        check::<f64>(
            &div_f64,
            (Tensor::div_trunc, f64::quotient),
            (7.5, 2.0, zero),
        );
        check::<f64>(&rem_f64, (Tensor::fmod, f64::fmod), (7.5, 2.0, zero));
    }
}
