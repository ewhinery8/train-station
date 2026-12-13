//! Complex high-rank reductions preserve the independent dyadic baseline definitions.

use train_station::{NormOptions, ReduceOptions, VarOptions};

use crate::correctness::parity_rows::scenario::Scenario;

pub(super) fn scenarios(base: Scenario) -> Vec<Scenario> {
    let mut cases = Vec::new();
    for name in [
        "n10_scalar",
        "n10_heap_rank",
        "n10_mixed_axes",
        "n10_large_empty",
    ] {
        let mut case = base.clone();
        case.fixture_name = name;
        let extent = base.inputs[0].shape[1];
        let (shape, output_shape, dims) = match name {
            "n10_scalar" => (vec![], vec![], vec![]),
            "n10_heap_rank" => (
                vec![2, 1, 1, 1, 1, 1, 1, 1, extent],
                vec![2, 1, 1, 1, 1, 1, 1, 1],
                vec![-1],
            ),
            "n10_mixed_axes" => (
                vec![1, 2, 1, 1, 1, 1, 1, 1, extent],
                vec![2, 1, 1, 1, 1, 1],
                vec![0, 4, 8],
            ),
            _ => (vec![1 << 30, 1 << 30, 0], vec![0], vec![0, 1]),
        };

        case.attributes = match base.family {
            "var" | "std" => VarOptions::new(dims, false, 0).encode(),
            "norm" => NormOptions::new(2.0, Some(dims.into_boxed_slice()), false).encode(),
            _ => ReduceOptions::new(dims, false).encode(),
        };

        if name == "n10_scalar" {
            for values in [
                &mut case.inputs[0],
                &mut case.output,
                &mut case.seed,
                &mut case.gradients[0],
            ] {
                values.values.truncate(1);
            }

            if matches!(base.family, "var" | "std") {
                case.output.values[0] = (0.0, 0.0);
                case.gradients[0].values[0] = (0.0, 0.0);
            }
        } else if name == "n10_large_empty" {
            for values in [
                &mut case.inputs[0],
                &mut case.output,
                &mut case.seed,
                &mut case.gradients[0],
            ] {
                values.values.clear();
            }
        }

        case.inputs[0].shape.clone_from(&shape);
        case.gradients[0].shape = shape;
        case.output.shape.clone_from(&output_shape);
        case.seed.shape = output_shape;

        cases.push(case.clone());
        case.gradient = true;
        cases.push(case);
    }
    for name in ["n10_transposed", "n10_offset", "n10_expanded"] {
        let mut case = base.clone();
        case.fixture_name = name;
        let extent = base.inputs[0].shape[1];

        if name == "n10_transposed" {
            case.attributes = match base.family {
                "var" | "std" => VarOptions::new([0], false, 0).encode(),
                "norm" => NormOptions::new(2.0, Some(vec![0].into_boxed_slice()), false).encode(),
                _ => ReduceOptions::new([0], false).encode(),
            };
        } else if name == "n10_offset" {
            let mut values = vec![(7.0, -2.0); extent];
            values.extend_from_slice(&case.inputs[0].values);
            values.extend(vec![(7.0, -2.0); extent]);
            case.inputs[0].values = values;
            case.inputs[0].shape[0] = 4;
            let mut gradient = vec![(0.0, 0.0); extent];
            gradient.extend_from_slice(&case.gradients[0].values);
            gradient.extend(vec![(0.0, 0.0); extent]);
            case.gradients[0].values = gradient;
            case.gradients[0].shape[0] = 4;
        } else {
            case.inputs[0].shape[0] = 1;
            case.inputs[0].values.truncate(extent);
            case.output.values[1] = case.output.values[0];
            // The second logical row reads the same stored values. The nonuniform seeds
            // sum to the negative of the first seed, so its stored VJP is negated.
            case.seed.values[1] = (-2.0 * case.seed.values[0].0, -2.0 * case.seed.values[0].1);
            case.gradients[0].shape[0] = 1;
            case.gradients[0].values.truncate(extent);
            for gradient in &mut case.gradients[0].values {
                *gradient = (-gradient.0, -gradient.1);
            }
        }

        cases.push(case.clone());
        case.gradient = true;
        cases.push(case);
    }

    cases
}

pub(in crate::correctness::parity_rows) fn fixture(case: &Scenario) -> Option<crate::Fixture> {
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let input = &case.inputs[0];
    let width = crate::fixture::FixtureDtype::named(case.dtype)
        .unwrap()
        .width;
    let extent = *input.shape.get(1)?;

    let (shape, byte_strides, byte_offset, view_recipe) = match case.fixture_name {
        "n10_transposed" => (
            vec![extent, 2],
            vec![width as isize, (extent * width) as isize],
            0,
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ),
        "n10_offset" => (
            vec![2, extent],
            vec![(extent * width) as isize, width as isize],
            extent * width,
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: 3,
            },
        ),
        "n10_expanded" => (
            vec![2, extent],
            vec![0, width as isize],
            0,
            ViewRecipe::Expand {
                shape: vec![2, extent],
            },
        ),
        _ => return None,
    };

    let name = "parity_input_0";
    Some(Fixture::new(
        vec![StorageBase::typed(
            name,
            case.dtype,
            (
                input.shape.clone(),
                input.encoded(case.dtype).bytes().to_vec(),
            ),
        )],
        vec![FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides,
                byte_offset,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: case.gradient.then(|| name.to_string()),
                view_recipe,
            },
        )],
    ))
}
