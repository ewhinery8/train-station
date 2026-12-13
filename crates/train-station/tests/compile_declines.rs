//! Public decline diagnostics: why a compiled definition kept no variant, how many
//! records are retained, and why a valid call took the fallback. Reports carry only
//! enums and counts, never tensor data, and no result depends on reading them.

use train_station::operation::TensorSpec;
use train_station::ops::Add;
use train_station::plan::{
    Choice, CompileLimits, CompileOptions, DeclineReason, Dimension, Fusion, MissReason,
    Specialization, SpecializationPolicy, VariantKind,
};
use train_station::runtime::CPU_DEVICE;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor};

fn runtime(fusion: bool) -> Runtime {
    Runtime::builder()
        .fusion(fusion)
        .install(BuiltinCpuProvider)
        .expect("builtin provider")
        .build()
        .expect("freeze catalog")
}

/// `(x + y) + y` over one runtime-labelled axis; fusion saves an intermediate.
fn add_chain(runtime: &Runtime) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let dimensions = [Dimension::Runtime(0)];
    let representation = (F32_DTYPE.identity(), CPU_DEVICE);
    let x = builder
        .input_dimensions(representation, &dimensions)
        .unwrap();
    let y = builder
        .input_dimensions(representation, &dimensions)
        .unwrap();
    let out = builder.operation(Add, &[x, y]).unwrap()[0];
    let out = builder.operation(Add, &[out, y]).unwrap()[0];
    builder.finish(&[out]).unwrap()
}

fn ramp(length: usize) -> Tensor {
    Tensor::from_iter((0..length).map(|index| index as f32 + 0.5), &[length]).unwrap()
}

fn exact(length: usize) -> Specialization {
    let spec = |tensor: &Tensor| {
        TensorSpec::new(
            tensor.dtype().identity(),
            tensor.layout().clone(),
            tensor.device().identity(),
        )
    };
    let (x, y) = (ramp(length), ramp(length));
    Specialization::Exact(Box::from([spec(&x), spec(&y)]))
}

fn expected(length: usize) -> Vec<f32> {
    (0..length)
        .map(|index| 3.0 * (index as f32 + 0.5))
        .collect()
}

#[test]
fn disabled_policy_declines_every_request_and_still_computes() {
    let runtime = runtime(true);
    runtime.enter(|| {
        let compiled = runtime
            .compile(
                &add_chain(&runtime),
                CompileOptions::new()
                    .policy(SpecializationPolicy::Disabled)
                    .specialize(exact(8))
                    .specialize(Specialization::Shape),
            )
            .unwrap();

        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert_eq!(report.omitted_declines(), 0);
        let kinds: Vec<_> = report
            .declined()
            .iter()
            .map(|record| (record.kind(), record.reason()))
            .collect();
        assert_eq!(
            kinds,
            [
                (VariantKind::Exact, DeclineReason::Disabled),
                (VariantKind::Shape, DeclineReason::Disabled),
            ]
        );

        let (x, y) = (ramp(4096), ramp(4096));
        let explained = compiled.explain(&[&x, &y]).unwrap();
        assert_eq!(explained.choice(), Choice::Fallback);
        assert_eq!(explained.miss(), Some(MissReason::NoVariant));
        let out = compiled.apply(&[&x, &y]).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), expected(4096));

        // Disabled is a request, not a failure; a required variant is unmet.
        let required = runtime.compile(
            &add_chain(&runtime),
            CompileOptions::new().policy(SpecializationPolicy::Required),
        );
        let required = required.expect("the two-node chain admits a shape variant");
        assert!(
            required
                .report()
                .unwrap()
                .variants()
                .iter()
                .any(|variant| { variant.kind() == VariantKind::Shape && variant.workers() == 1 })
        );

        let impossible = runtime.compile(
            &add_chain(&runtime),
            CompileOptions::new()
                .policy(SpecializationPolicy::Required)
                .limits(CompileLimits {
                    bytes: 1,
                    ..CompileLimits::DEFAULT
                }),
        );
        assert!(impossible.is_err());
    });
}

#[test]
fn decline_records_are_bounded_and_the_omitted_count_is_exact() {
    let runtime = runtime(true);
    runtime.enter(|| {
        let options = CompileOptions::new()
            .policy(SpecializationPolicy::Disabled)
            .specialize(exact(8))
            .specialize(exact(16))
            .specialize(exact(24))
            .specialize(Specialization::Shape);

        for (retained, omitted) in [(0, 4), (1, 3), (2, 2), (4, 0), (8, 0)] {
            let compiled = runtime
                .compile(
                    &add_chain(&runtime),
                    options.clone().limits(CompileLimits {
                        declined: retained,
                        ..CompileLimits::DEFAULT
                    }),
                )
                .unwrap();
            let report = compiled.report().unwrap();
            assert_eq!(report.declined().len(), retained.min(4), "{retained}");
            assert_eq!(report.omitted_declines(), omitted, "{retained}");
            assert_eq!(
                report.declined().len() + report.omitted_declines(),
                4,
                "{retained}"
            );
            // Retention is bounded and charged to the artifact, never to the call.
            assert!(report.bytes() > 0);
        }
    });
}

#[test]
fn a_runtime_without_fusion_declines_as_target_and_runs_the_source_operations() {
    let runtime = runtime(false);
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_chain(&runtime), CompileOptions::new())
            .unwrap();

        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(!report.declined().is_empty());
        assert!(
            report
                .declined()
                .iter()
                .all(|record| record.reason() == DeclineReason::Target),
            "{:?}",
            report.declined()
        );

        let (x, y) = (ramp(4096), ramp(4096));
        assert_eq!(
            compiled.explain(&[&x, &y]).unwrap().choice(),
            Choice::Fallback
        );
        let out = compiled.apply(&[&x, &y]).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), expected(4096));

        let required = runtime.compile(
            &add_chain(&runtime),
            CompileOptions::new().policy(SpecializationPolicy::Required),
        );
        assert_eq!(
            required.err().map(|error| error.kind()),
            Some(ErrorKind::Catalog)
        );
    });
}

#[test]
fn a_valid_call_below_the_class_minimum_reports_its_miss_without_data() {
    let runtime = runtime(true);
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_chain(&runtime), CompileOptions::new())
            .unwrap();

        let report = compiled.report().unwrap();
        assert!(!report.variants().is_empty());

        let (small, large) = (ramp(8), ramp(65536));
        let tiny = compiled.explain(&[&small, &small]).unwrap();
        assert_eq!(tiny.choice(), Choice::Fallback);
        assert_eq!(tiny.miss(), Some(MissReason::BelowMinimum));
        let big = compiled.explain(&[&large, &large]).unwrap();
        assert!(
            matches!(big.choice(), Choice::Variant(_)),
            "{big:?} {report:?}"
        );
        let out = compiled.apply(&[&small, &small]).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), expected(8));
        let out = compiled.apply(&[&large, &large]).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), expected(65536));

        // The reports are plain enums and counts: their rendering is short and holds
        // none of the tensor values (the ramp is x.5 valued).
        let text = format!("{report:?} {tiny:?}");
        assert!(text.len() < 2048, "{}", text.len());
        assert!(!text.contains(".5"), "{text}");
    });
}

#[cfg(not(feature = "parallel"))]
#[test]
fn a_single_add_declines_unprofitable_serial_tiles_and_still_computes() {
    let runtime = runtime(true);
    runtime.enter(|| {
        let mut builder = Fusion::builder(&runtime);
        let dimensions = [Dimension::Runtime(0)];
        let representation = (F32_DTYPE.identity(), CPU_DEVICE);
        let x = builder
            .input_dimensions(representation, &dimensions)
            .unwrap();
        let y = builder
            .input_dimensions(representation, &dimensions)
            .unwrap();
        let out = builder.operation(Add, &[x, y]).unwrap()[0];
        let definition = builder.finish(&[out]).unwrap();

        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert_eq!(report.declined().len(), 1);
        let decline = report.declined()[0];
        assert_eq!(decline.kind(), VariantKind::Shape);
        assert_eq!(decline.workers(), 1);
        assert_eq!(decline.reason(), DeclineReason::Unprofitable);

        let input = ramp(65536);
        let explanation = compiled.explain(&[&input, &input]).unwrap();
        assert_eq!(explanation.choice(), Choice::Fallback);
        assert_eq!(explanation.miss(), Some(MissReason::NoVariant));

        let output = compiled.apply(&[&input, &input]).unwrap();
        let expected: Vec<_> = (0..65536).map(|index| 2.0 * (index as f32 + 0.5)).collect();
        assert_eq!(output[0].to_vec::<f32>().unwrap(), expected);

        let error = runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Required),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });
}
