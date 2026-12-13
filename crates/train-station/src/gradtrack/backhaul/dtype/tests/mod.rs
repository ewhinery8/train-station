use crate::gradtrack::{SavedOrigin, SavedValue};
use crate::tensor::Layout;
use crate::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, GradientOptions, Tensor};
#[test]
#[allow(clippy::print_stdout)]
fn metadata_saves_reject_same_width_half_mismatch_and_float_neighbors() {
    let half = Tensor::scalar(F16::from_f32(1.0)).unwrap();
    let brain = Tensor::scalar(Bf16::from_f32(1.0)).unwrap();
    let narrow = Tensor::scalar(1.0f32).unwrap();
    let wide = Tensor::scalar(1.0f64).unwrap();

    for (source, dtype, other) in [
        (&half, &F16_DTYPE, &brain),
        (&brain, &BF16_DTYPE, &half),
        (&narrow, &F32_DTYPE, &wide),
        (&wide, &F64_DTYPE, &narrow),
    ] {
        let saved = SavedValue::from_layout(
            Layout::scalar(dtype.element_stride()).unwrap(),
            SavedOrigin::input(0),
            dtype.identity(),
        );
        assert!(saved.validate_contribution(source, source).is_ok());
        assert_eq!(
            saved
                .validate_contribution(other, source)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::Gradient
        );
    }

    println!(
        "SavedValue={} SavedData={} Layout={} DtypeIdentity={} bytes",
        size_of::<SavedValue>(),
        size_of::<crate::gradtrack::saved::SavedData>(),
        size_of::<Layout>(),
        size_of::<crate::dtype::DtypeIdentity>()
    );
}

#[test]
fn functional_complex_nonfinite_square_and_outer_zero_signs() {
    let x = Tensor::scalar(crate::C64::new(f32::INFINITY, 1.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = x.square().unwrap();

    for create_graph in [false, true] {
        let first = Tensor::gradients(
            &[&output],
            &[&x],
            GradientOptions {
                seeds: Some(vec![Tensor::scalar(crate::C64::new(1.0, 1.0)).unwrap()]),
                create_graph,
            },
        )
        .unwrap()
        .remove(0)
        .unwrap();
        let value = first.to_vec::<crate::C64>().unwrap()[0];
        // LibTorch 2.14 (square, pow(z, 2), with and without create_graph) gives (NaN, NaN):
        // the derivative forms 2 * z as the complex product (2, 0) * (inf, 1) = (inf, NaN).
        assert!(
            value.re.is_nan() && value.im.is_nan(),
            "create_graph {create_graph}: {value:?}"
        );
    }

    for seed in [
        crate::C64::new(-0.0, 0.0),
        crate::C64::new(0.0, -0.0),
        crate::C64::new(-0.0, -0.0),
    ] {
        let x = Tensor::from_slice(&[crate::C64::new(1.0, 0.0)])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let w = Tensor::from_slice(&[crate::C64::new(1.0, 0.0)])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = x.matmul(&w).unwrap();

        let mut baseline = None;
        for create_graph in [false, true] {
            let parts = Tensor::gradients(
                &[&output],
                &[&x, &w],
                GradientOptions {
                    seeds: Some(vec![Tensor::scalar(seed).unwrap()]),
                    create_graph,
                },
            )
            .unwrap();

            let bits: Vec<_> = parts
                .iter()
                .flat_map(|part| part.as_ref().unwrap().to_vec::<crate::C64>().unwrap())
                .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
                .collect();

            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected);
            } else {
                baseline = Some(bits);
            }
        }
    }
}
