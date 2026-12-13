//! Bool, complex and external `Element` sources and outputs are refused with the Dtype kind at
//! the call, and results are bitwise identical across worker budgets.
use std::sync::OnceLock;

use train_station::dtype::{DtypeCaps, DtypeSpec};
use train_station::runtime::CpuExecutionOptions;
use train_station::{
    BOOL_DTYPE, BuiltinCpuProvider, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, Element, ErrorKind,
    F32_DTYPE, I64_DTYPE, Runtime, Tensor, TensorOptions,
};

/// A downstream one-byte real float: not a built-in source or output.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Quarter(u8);

// SAFETY: one byte, no destructor; the descriptor says width 1, alignment 1, stride 1.
unsafe impl Element for Quarter {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: train_station::dtype::DtypeIdentity {
                    name: "quarter",
                    version: "1.0.0",
                },
                width: 1,
                alignment: 1,
                element_stride: 1,
                caps: DtypeCaps {
                    host_native: true,
                    real_float: true,
                    complex: false,
                    integer: false,
                    boolean: false,
                },
                zero: &[0],
            })
            .expect("quarter dtype")
        })
    }
}

/// A descriptor claiming the built-in F32 identity with a different width.
fn spoofed_f32() -> &'static Dtype {
    static DTYPE: OnceLock<Dtype> = OnceLock::new();
    DTYPE.get_or_init(|| {
        Dtype::try_new(DtypeSpec {
            identity: F32_DTYPE.identity(),
            width: 1,
            alignment: 1,
            element_stride: 1,
            caps: DtypeCaps {
                host_native: true,
                real_float: true,
                complex: false,
                integer: false,
                boolean: false,
            },
            zero: &[0],
        })
        .expect("spoofed dtype")
    })
}

#[track_caller]
fn dtype_refusal(result: Result<Tensor, train_station::TensorError>) {
    assert_eq!(result.map(|_| ()).unwrap_err().kind(), ErrorKind::Dtype);
}

#[test]
fn bool_complex_and_external_sources_are_refused_with_the_dtype_kind() {
    use train_station::Bool;

    dtype_refusal(Tensor::arange(Bool(0), Bool(1), Bool(1)));
    dtype_refusal(Tensor::arange(
        C64::new(0.0, 0.0),
        C64::new(1.0, 0.0),
        C64::new(1.0, 0.0),
    ));
    dtype_refusal(Tensor::arange(
        C128::new(0.0, 0.0),
        C128::new(1.0, 0.0),
        C128::new(1.0, 0.0),
    ));
    dtype_refusal(Tensor::arange(Quarter(0), Quarter(3), Quarter(1)));

    // The source is inspected before any output: a built-in real output does not rescue it,
    // and an empty or invalid-looking range does not skip it.
    for options in [TensorOptions::default(), TensorOptions::new(&I64_DTYPE)] {
        dtype_refusal(Tensor::arange_with(
            Quarter(3),
            Quarter(0),
            Quarter(1),
            options,
        ));
        dtype_refusal(Tensor::arange_with(Bool(0), Bool(0), Bool(0), options));
    }
}

#[test]
fn bool_complex_external_and_spoofed_outputs_are_refused_with_the_dtype_kind() {
    for output in [
        &BOOL_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
        Quarter::descriptor(),
        spoofed_f32(),
    ] {
        let options = TensorOptions::new(output);
        dtype_refusal(Tensor::arange_with(0i64, 3, 1, options));
        dtype_refusal(Tensor::arange_with(0.0f32, 3.0, 1.0, options));

        // An empty range still names its output: the dtype is checked after the count only.
        dtype_refusal(Tensor::arange_with(3i64, 0, 1, options));
    }

    // A zero step reports the value error before the output dtype is consulted.
    let error = Tensor::arange_with(0i64, 3, 0, TensorOptions::new(&BOOL_DTYPE)).map(|_| ());
    assert_eq!(error.unwrap_err().kind(), ErrorKind::Shape);
}

fn bits(workers: u32, [start, end, step]: [f64; 3]) -> Vec<u32> {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let options = TensorOptions::new(&F32_DTYPE);
        let tensor = Tensor::arange_with(start, end, step, options).unwrap();
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    })
}

#[test]
fn large_ranges_are_bitwise_identical_across_worker_budgets() {
    for spec @ [start, _, step] in [
        [-0.0, 1_000_000.0, 1.0],
        [0.1, 70_000.0, 0.7],
        [5.0, -300_000.0, -3.0],
    ] {
        let single = bits(1, spec);
        assert!(single.len() > 90_000);
        assert_eq!(bits(4, spec), single);

        for (index, bits) in single.iter().enumerate().step_by(997).skip(1) {
            let expected = (start + step * index as f64) as f32;
            assert_eq!(*bits, expected.to_bits(), "{index}");
        }

        assert_eq!(single[0], (start as f32).to_bits());
    }
}
