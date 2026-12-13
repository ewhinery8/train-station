//! `FusionBuilder::operation_single` equals `operation(..)?[0]` in slots, errors and identity.
use train_station::operation::TensorSpec;
use train_station::ops::{Add, Mul, Sum};
use train_station::plan::{Fusion, FusionBuilder, FusionLimits};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, F32_DTYPE, Runtime, Tensor};
fn spec(shape: &[usize]) -> TensorSpec {
    TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(shape, 4).unwrap(),
        CPU_DEVICE,
    )
}

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn single_form_matches_indexed_form_in_slots_identity_and_results() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut indexed = Fusion::builder(&runtime);
        let mut single = Fusion::builder(&runtime);
        let (x, y) = (
            indexed.input(spec(&[3])).unwrap(),
            indexed.input(spec(&[3])).unwrap(),
        );
        let (first, second) = (
            single.input(spec(&[3])).unwrap(),
            single.input(spec(&[3])).unwrap(),
        );

        let sum = indexed.operation(Add, &[x, y]).unwrap()[0];
        let product = indexed.operation(Mul, &[sum, x]).unwrap()[0];
        let total = indexed.operation(Sum, &[product]).unwrap()[0];
        let sum_single = single.operation_single(Add, &[first, second]).unwrap();
        let product_single = single.operation_single(Mul, &[sum_single, first]).unwrap();
        let total_single = single.operation_single(Sum, &[product_single]).unwrap();

        assert_eq!(
            (sum.index(), product.index(), total.index()),
            (
                sum_single.index(),
                product_single.index(),
                total_single.index()
            )
        );

        let indexed = indexed.finish(&[total]).unwrap();
        let single = single.finish(&[total_single]).unwrap();
        assert!(single.identity().is_some());
        assert_eq!(single.identity(), indexed.identity());

        let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
        let right = Tensor::from_slice(&[0.5f32, -1.0, 2.0]).unwrap();

        let expected = indexed.apply(&runtime, &[&left, &right]).unwrap();
        let actual = single.apply(&runtime, &[&left, &right]).unwrap();

        assert_eq!(expected[0].to_vec::<f32>().unwrap(), [18.5]);
        assert_eq!(
            actual[0].to_vec::<f32>().unwrap(),
            expected[0].to_vec::<f32>().unwrap()
        );
    });
}

#[test]
fn single_form_rejects_foreign_slots_and_exhausted_budgets_like_indexed_form() {
    let runtime = runtime();
    let mut other = Fusion::builder(&runtime);
    let foreign = other.input(spec(&[1])).unwrap();

    let mut builder = Fusion::builder(&runtime);
    let x = builder.input(spec(&[1])).unwrap();

    let single = builder.operation_single(Add, &[foreign, x]).unwrap_err();
    let indexed = builder.operation(Add, &[foreign, x]).unwrap_err();

    assert_eq!(single.to_string(), indexed.to_string());

    for limits in [
        FusionLimits {
            nodes: 0,
            ..FusionLimits::DEFAULT
        },
        FusionLimits {
            edges: 1,
            ..FusionLimits::DEFAULT
        },
        FusionLimits {
            slots: 1,
            ..FusionLimits::DEFAULT
        },
    ] {
        let mut single = FusionBuilder::new(&runtime, limits);
        let mut indexed = FusionBuilder::new(&runtime, limits);
        let single_input = single.input(spec(&[1])).unwrap();
        let indexed_input = indexed.input(spec(&[1])).unwrap();

        let single = single
            .operation_single(Add, &[single_input, single_input])
            .unwrap_err();
        let indexed = indexed
            .operation(Add, &[indexed_input, indexed_input])
            .unwrap_err();

        assert_eq!(single.to_string(), indexed.to_string());
    }
}
