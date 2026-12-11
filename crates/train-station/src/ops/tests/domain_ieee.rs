//! Domain results of the unary math family: a value outside the mathematical domain is the IEEE
//! result, as in PyTorch 2.14. `log(0)` is `-inf`,
//! `log(-1)` and `sqrt(-1)` are NaN, `1/0` is `inf`, `atanh(1)` is `inf`. The operations are
//! `ContentTotal`, so a forced kernel, a SIMD tail and a later worker partition all publish the
//! same values and never fail. LibTorch is the oracle of the same rows in the validation crate.

use crate::error::TensorError;
use crate::operation::{FailureBehavior, Operation};
use crate::tensor::Tensor;

type Unary = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

/// What an input gives: a bit pattern (infinity, signed zero) or any NaN.
#[derive(Clone, Copy, Debug)]
enum Want {
    Is(f32),
    Nan,
}

impl Want {
    fn holds(self, actual: f32) -> bool {
        match self {
            Self::Is(value) => actual.to_bits() == value.to_bits(),
            Self::Nan => actual.is_nan(),
        }
    }
}

const INF: f32 = f32::INFINITY;
const NINF: f32 = f32::NEG_INFINITY;

struct Family {
    name: &'static str,
    version: &'static str,
    run: Unary,
    run_in_place: InPlace,
    /// The domain inputs and the IEEE result of each, beside one valid input.
    cases: &'static [(f32, Want)],
    valid: (f32, f32),
}

const FAMILIES: &[Family] = &[
    Family {
        name: "log",
        version: "1.0.0",
        run: |x| x.log(),
        run_in_place: |x| x.log_(),
        cases: &[
            (0.0, Want::Is(NINF)),
            (-0.0, Want::Is(NINF)),
            (-1.0, Want::Nan),
            (NINF, Want::Nan),
            (f32::MIN, Want::Nan),
        ],
        valid: (1.0, 0.0),
    },
    Family {
        name: "log2",
        version: "1.0.0",
        run: |x| x.log2(),
        run_in_place: |x| x.log2_(),
        cases: &[
            (0.0, Want::Is(NINF)),
            (-0.0, Want::Is(NINF)),
            (-1.0, Want::Nan),
            (NINF, Want::Nan),
        ],
        valid: (1.0, 0.0),
    },
    Family {
        name: "log10",
        version: "1.0.0",
        run: |x| x.log10(),
        run_in_place: |x| x.log10_(),
        cases: &[
            (0.0, Want::Is(NINF)),
            (-0.0, Want::Is(NINF)),
            (-1.0, Want::Nan),
            (NINF, Want::Nan),
        ],
        valid: (1.0, 0.0),
    },
    Family {
        name: "log1p",
        version: "1.0.0",
        run: |x| x.log1p(),
        run_in_place: |x| x.log1p_(),
        cases: &[(-1.0, Want::Is(NINF)), (-1.5, Want::Nan), (NINF, Want::Nan)],
        valid: (0.0, 0.0),
    },
    Family {
        name: "sqrt",
        version: "1.0.0",
        run: |x| x.sqrt(),
        run_in_place: |x| x.sqrt_(),
        cases: &[(-1.0, Want::Nan), (NINF, Want::Nan), (-0.0, Want::Is(-0.0))],
        valid: (4.0, 2.0),
    },
    Family {
        name: "rsqrt",
        version: "1.0.0",
        run: |x| x.rsqrt(),
        run_in_place: |x| x.rsqrt_(),
        cases: &[
            (0.0, Want::Is(INF)),
            (-0.0, Want::Is(NINF)),
            (-1.0, Want::Nan),
            (NINF, Want::Nan),
        ],
        valid: (4.0, 0.5),
    },
    Family {
        name: "reciprocal",
        version: "1.0.0",
        run: |x| x.reciprocal(),
        run_in_place: |x| x.reciprocal_(),
        cases: &[(0.0, Want::Is(INF)), (-0.0, Want::Is(NINF))],
        valid: (4.0, 0.25),
    },
    Family {
        name: "asin",
        version: "1.0.0",
        run: |x| x.asin(),
        run_in_place: |x| x.asin_(),
        cases: &[(2.0, Want::Nan), (-2.0, Want::Nan), (INF, Want::Nan)],
        valid: (0.0, 0.0),
    },
    Family {
        name: "acos",
        version: "1.0.0",
        run: |x| x.acos(),
        run_in_place: |x| x.acos_(),
        cases: &[(2.0, Want::Nan), (-2.0, Want::Nan), (NINF, Want::Nan)],
        valid: (1.0, 0.0),
    },
    Family {
        name: "acosh",
        version: "1.0.0",
        run: |x| x.acosh(),
        run_in_place: |x| x.acosh_(),
        cases: &[(0.5, Want::Nan), (-1.0, Want::Nan), (NINF, Want::Nan)],
        valid: (1.0, 0.0),
    },
    Family {
        name: "atanh",
        version: "1.0.0",
        run: |x| x.atanh(),
        run_in_place: |x| x.atanh_(),
        cases: &[
            (1.0, Want::Is(INF)),
            (-1.0, Want::Is(NINF)),
            (2.0, Want::Nan),
            (-2.0, Want::Nan),
            (INF, Want::Nan),
        ],
        valid: (0.0, 0.0),
    },
];

fn check(family: &Family, (width, at): (usize, usize), context: &str) {
    for &(input, want) in family.cases {
        let mut values = vec![family.valid.0; width];
        values[at] = input;
        let out = (family.run)(&Tensor::from_slice(&values).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert!(
            want.holds(out[at]),
            "{} {context}: f({input:?}) gave {:?}, wanted {want:?}",
            family.name,
            out[at]
        );

        for (index, value) in out.iter().enumerate().filter(|(index, _)| *index != at) {
            assert!(
                (*value - family.valid.1).abs() <= 1e-6,
                "{} {context}: valid element {index} is {value}",
                family.name
            );
        }
    }
}

#[test]
fn a_value_outside_the_domain_is_the_ieee_result_and_never_an_error() {
    for family in FAMILIES {
        // First element, the last element of a vector tail, and a long run.
        check(family, (2, 1), "short");
        check(family, (17, 16), "tail");
        check(family, (1, 0), "single");
    }
}

#[test]
fn the_domain_operations_are_declared_total() {
    use crate::ops::{
        acos::Acos, acosh::Acosh, asin::Asin, atanh::Atanh, log::Log, log1p::Log1p, log2::Log2,
        log10::Log10, reciprocal::Reciprocal, rsqrt::Rsqrt, sqrt::Sqrt,
    };
    for failure in [
        Log::FAILURE,
        Log2::FAILURE,
        Log10::FAILURE,
        Log1p::FAILURE,
        Sqrt::FAILURE,
        Rsqrt::FAILURE,
        Reciprocal::FAILURE,
        Asin::FAILURE,
        Acos::FAILURE,
        Acosh::FAILURE,
        Atanh::FAILURE,
    ] {
        assert_eq!(failure, FailureBehavior::ContentTotal);
    }
}

#[test]
fn a_nan_stays_nan_and_the_closed_boundaries_are_in_the_domain() {
    for family in FAMILIES {
        let out = (family.run)(&Tensor::from_slice(&[f32::NAN]).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(out[0].is_nan(), "{}", family.name);
    }

    let boundary = |run: Unary, value: f32| {
        run(&Tensor::from_slice(&[value]).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
    };

    assert!(boundary(|x| x.asin(), 1.0).is_finite());
    assert!(boundary(|x| x.asin(), -1.0).is_finite());
    assert_eq!(boundary(|x| x.acosh(), 1.0), 0.0);
    assert_eq!(boundary(|x| x.acos(), 1.0), 0.0);
    assert_eq!(boundary(|x| x.log(), 1.0), 0.0);
    assert_eq!(boundary(|x| x.log(), INF), INF);
}

#[test]
fn an_empty_input_gives_an_empty_output() {
    for family in FAMILIES {
        let out = (family.run)(&Tensor::zeros(&[0]).unwrap()).unwrap();
        assert_eq!(out.numel(), 0, "{}", family.name);
    }
}

#[test]
fn in_place_updates_with_out_of_domain_values_succeed() {
    for family in FAMILIES {
        let mut target = Tensor::from_slice(&[family.cases[0].0, family.valid.0]).unwrap();
        (family.run_in_place)(&mut target).unwrap();
        let out = target.to_vec::<f32>().unwrap();
        assert!(family.cases[0].1.holds(out[0]), "{}", family.name);
        assert!((out[1] - family.valid.1).abs() <= 1e-6, "{}", family.name);
    }
}

#[test]
fn every_forced_kernel_gives_the_same_domain_results() {
    use crate::kernel::DispatchMode;
    use crate::ops::shared::simd::Isa;
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    for family in FAMILIES {
        for (isa, lane) in [
            (None, "scalar"),
            (Some(Isa::Sse), "sse"),
            (Some(Isa::Avx2), "avx2"),
        ] {
            if isa.is_some_and(|isa| !isa.host_available()) {
                continue;
            }
            let name = format!("{}_cpu_{lane}", family.name);
            let runtime = Runtime::builder()
                .dispatch_trace_limit(8)
                .dispatch_mode(DispatchMode::force(&name, family.version))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                check(family, (17, 16), &name);
                check(family, (5, 4), &name);
            });

            assert_eq!(runtime.selected_paths()[0].name, name);
        }
    }
}

#[test]
#[cfg(feature = "parallel")]
fn a_domain_value_in_a_later_worker_partition_is_the_ieee_result() {
    use crate::kernel::{DispatchMode, ELEMENTWISE_GRAIN};
    use crate::runtime::{BuiltinCpuProvider, Runtime};
    // The forced AVX2 kernels are ineligible on a host without AVX2 and FMA (ARM64 included).
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let width = ELEMENTWISE_GRAIN * 4;
    let at = ELEMENTWISE_GRAIN + 50;

    for family in FAMILIES {
        let runtime = Runtime::builder()
            .dispatch_mode(
                DispatchMode::force_schedule(
                    (&format!("{}_cpu_avx2", family.name), family.version),
                    ("team2-scalar-cleanup", 2),
                )
                .require_configuration_version("1.0.0"),
            )
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| check(family, (width, at), "team of two"));
    }
}

#[test]
fn the_gradient_at_and_beyond_the_domain_boundary_is_ieee() {
    use crate::BackwardOptions;
    let gradient = |run: Unary, x: f32, seed: f32| {
        let input = Tensor::scalar(x).unwrap().requires_grad(true).unwrap();
        run(&input)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(seed).unwrap()),
                ..Default::default()
            })
            .unwrap();
        input.grad().unwrap().to_vec::<f32>().unwrap()[0]
    };

    // d log / dx = g / x: infinite at zero, negative below it.
    assert_eq!(gradient(|x| x.log(), 0.0, 1.0), INF);
    assert_eq!(gradient(|x| x.log(), -0.0, 1.0), NINF);
    assert_eq!(gradient(|x| x.log(), -2.0, 1.0), -0.5);
    assert!(gradient(|x| x.log(), 0.0, 0.0).is_nan());

    // d sqrt / dx = g / (2 sqrt(x)): infinite at zero, NaN below it.
    assert_eq!(gradient(|x| x.sqrt(), 0.0, 1.0), INF);
    assert!(gradient(|x| x.sqrt(), -1.0, 1.0).is_nan());

    // d reciprocal / dx = -g / x^2: minus infinity at zero.
    assert_eq!(gradient(|x| x.reciprocal(), 0.0, 1.0), NINF);

    // d acos / dx = -g / sqrt(1 - x^2): minus infinity at 1, NaN beyond.
    assert_eq!(gradient(|x| x.acos(), 1.0, 1.0), NINF);
    assert!(gradient(|x| x.acos(), 2.0, 1.0).is_nan());

    // d atanh / dx = g / (1 - x^2): infinite at the pole.
    assert_eq!(gradient(|x| x.atanh(), 1.0, 1.0), INF);
}
