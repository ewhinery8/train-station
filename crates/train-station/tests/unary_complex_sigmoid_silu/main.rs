//! R03.03c09b: `sigmoid` and `silu` on C64 and C128 against LibTorch 2.14 at the public contract.
//! The tables are the bit words of the native probe `r03-03c09b-probe.cpp`: a grid of both zeros,
//! `+-1`, `-2`, `0.5`, `800`, both infinities and NaN in each component, the poles `i pi` of
//! `sigmoid`, the exponential overflow edges of each width and finite pairs, each pair run alone
//! so LibTorch's scalar `std::` path decides it, with the value of both operations and the
//! gradient of `sigmoid` at five complex seeds. Zeros (with their sign), infinities and NaN agree
//! in class exactly; a finite component agrees within a few ULP of its format, or within the same
//! number of ULP of the larger component of the pair.
//!
//! LibTorch refuses the autograd of complex `silu` when the call would record; so does this
//! library, before computing anything. Also here: the underscore forms equal the functional ones,
//! a transposed view, an offset slice and every prefix equal the grid, empty shapes keep their
//! shape, and the results satisfy independent identities.
#![allow(clippy::min_ident_chars)]
#[path = "../unary_complex/support.rs"]
mod support;
#[rustfmt::skip]
mod table_c128;
#[rustfmt::skip]
mod table_c64;

use train_station::{C64, C128, ErrorKind, Silu, Tensor, enable_grad, no_grad};

use support::{
    Complex, Functional, Tolerance, assert_words, backward, complex_tensor, complex_words,
};

/// The probe rows of one operation; `silu` has no gradient rows.
struct Rows {
    name: &'static str,
    apply: Functional,
    in_place: fn(&mut Tensor) -> Result<(), train_station::TensorError>,
    value: &'static [u64],
    grads: &'static [&'static [u64]],
}

struct Tables {
    values: &'static [u64],
    seeds: &'static [u64],
    rows: Vec<Rows>,
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            rows: vec![
                Rows {
                    name: "sigmoid",
                    apply: Tensor::sigmoid,
                    in_place: Tensor::sigmoid_,
                    value: $module::SIGMOID_VALUE,
                    grads: &$module::SIGMOID_GRADS,
                },
                Rows {
                    name: "silu",
                    apply: Tensor::silu,
                    in_place: Tensor::silu_,
                    value: $module::SILU_VALUE,
                    grads: &[],
                },
            ],
        }
    };
}

/// The seed `index` repeated over `count` elements.
fn repeated<C: Complex>(tables: &Tables, index: usize, count: usize) -> Tensor {
    let words: Vec<u64> = (0..count)
        .flat_map(|_| [tables.seeds[2 * index], tables.seeds[2 * index + 1]])
        .collect();
    complex_tensor::<C>(&words, &[count])
}

fn grid_matches<C: Complex>(tables: &Tables, ulp_limit: u64) {
    let count = tables.values.len() / 2;
    let bound = Tolerance {
        bits: C::BITS,
        ulp_limit,
        group: 2,
        floor: 0.0,
    };

    for rows in &tables.rows {
        let label = format!("{} {}", C::NAME, rows.name);
        let input = complex_tensor::<C>(tables.values, &[count]);
        let value = (rows.apply)(&input).unwrap();

        assert_eq!(
            value.dtype().identity(),
            input.dtype().identity(),
            "{label}"
        );
        assert_words(&label, (&complex_words::<C>(&value), rows.value), bound);

        for (index, wanted) in rows.grads.iter().enumerate() {
            let leaf = complex_tensor::<C>(tables.values, &[count])
                .requires_grad(true)
                .unwrap();
            backward(
                &(rows.apply)(&leaf).unwrap(),
                repeated::<C>(tables, index, count),
            );
            assert_words(
                &format!("{label} gradient at seed {index}"),
                (&complex_words::<C>(&leaf.grad().expect("gradient")), wanted),
                bound,
            );
        }
    }
}

#[test]
fn grid_values_and_seeded_gradients_match_libtorch() {
    grid_matches::<C64>(&tables!(table_c64), 8);
    grid_matches::<C128>(&tables!(table_c128), 8);
}

/// The underscore forms publish the functional bits; a tracked leaf is refused unless gradients
/// are off.
fn in_place_forms<C: Complex>(tables: &Tables) {
    let count = tables.values.len() / 2;
    for rows in &tables.rows {
        let label = format!("{} {}", C::NAME, rows.name);
        let functional = complex_words::<C>(
            &(rows.apply)(&complex_tensor::<C>(tables.values, &[count])).unwrap(),
        );
        let mut target = complex_tensor::<C>(tables.values, &[count]);
        (rows.in_place)(&mut target).unwrap();
        assert_eq!(complex_words::<C>(&target), functional, "{label}_");

        let mut leaf = complex_tensor::<C>(&tables.values[..8], &[4])
            .requires_grad(true)
            .unwrap();
        assert_eq!(
            (rows.in_place)(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{label}_ leaf"
        );
        assert_eq!(
            complex_words::<C>(&leaf),
            tables.values[..8],
            "{label}_ leaf kept"
        );
        let _guard = no_grad();
        (rows.in_place)(&mut leaf).unwrap();
    }
}

#[test]
fn in_place_forms_follow_libtorch() {
    in_place_forms::<C64>(&tables!(table_c64));
    in_place_forms::<C128>(&tables!(table_c128));
}

const SILU_CALLS: [(&str, Functional); 3] = [
    ("silu", Tensor::silu),
    ("apply", |input| input.apply(Silu)),
    ("apply_inputs", |input| input.apply_inputs(Silu, &[])),
];

fn silu_refuses_a_recorded_gradient<C: Complex>(tables: &Tables) {
    let _recording = enable_grad();
    let count = tables.values.len() / 2;
    let plain = complex_tensor::<C>(tables.values, &[count]);
    let leaf = complex_tensor::<C>(tables.values, &[count])
        .requires_grad(true)
        .unwrap();
    let derived = leaf.sigmoid().unwrap();
    let expected = complex_words::<C>(&plain.silu().unwrap());

    for (name, apply) in SILU_CALLS {
        let label = format!("{} silu via {name}", C::NAME);
        for input in [&leaf, &derived] {
            let error = apply(input).expect_err(&label);
            assert_eq!(error.kind(), ErrorKind::Gradient, "{label}");
        }

        let output = apply(&plain).unwrap();
        assert!(!output.tracks_grad(), "{label} untracked input");
        assert_eq!(complex_words::<C>(&output), expected, "{label}");

        let _guard = no_grad();
        let output = apply(&leaf).unwrap();
        assert!(!output.tracks_grad(), "{label} no_grad");
        assert_eq!(complex_words::<C>(&output), expected, "{label} no_grad");
    }

    let mut derived = derived;
    let before = complex_words::<C>(&derived);

    assert_eq!(
        derived.silu_().expect_err("recording complex silu_").kind(),
        ErrorKind::Gradient,
        "{} silu_ nonleaf",
        C::NAME
    );
    assert_eq!(complex_words::<C>(&derived), before, "{} silu_", C::NAME);
}

#[test]
fn complex_silu_refuses_a_recorded_gradient() {
    silu_refuses_a_recorded_gradient::<C64>(&tables!(table_c64));
    silu_refuses_a_recorded_gradient::<C128>(&tables!(table_c128));
}

#[test]
fn real_silu_records_a_gradient_through_all_entry_points() {
    let _recording = enable_grad();
    for (name, apply) in SILU_CALLS {
        let real = Tensor::from_slice(&[0.0_f32])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let result = apply(&real).unwrap();

        assert!(result.tracks_grad(), "{name}");
        backward(&result, Tensor::from_slice(&[1.0_f32]).unwrap());
        assert_eq!(
            real.grad().unwrap().to_vec::<f32>().unwrap(),
            [0.5],
            "{name}"
        );
    }
}

/// A transposed view and an offset slice give the grid's bits, and a prefix of every length
/// equals the full result's prefix.
fn layouts_equal_grid<C: Complex>(tables: &Tables) {
    let count = tables.values.len() / 2;
    for rows in &tables.rows {
        let label = format!("{} {}", C::NAME, rows.name);
        let input = complex_tensor::<C>(tables.values, &[count]);
        let full = complex_words::<C>(&(rows.apply)(&input).unwrap());

        let padded = complex_tensor::<C>(&[&[0, 0], tables.values].concat(), &[count + 1])
            .narrow(0, 1, count)
            .unwrap();
        let sliced = complex_words::<C>(&(rows.apply)(&padded).unwrap());
        assert_eq!(sliced, full, "{label} slice");

        let matrix = complex_tensor::<C>(&tables.values[..2 * 64], &[8, 8]);
        let transposed = matrix.transpose(0, 1).unwrap();
        let produced = complex_words::<C>(&(rows.apply)(&transposed).unwrap());
        let straight = complex_words::<C>(&(rows.apply)(&matrix).unwrap());
        let wanted: Vec<u64> = (0..64)
            .flat_map(|index| {
                let source = (index % 8) * 8 + index / 8;
                straight[2 * source..2 * (source + 1)].to_vec()
            })
            .collect();
        assert_eq!(produced, wanted, "{label} transposed");

        for length in 1..=9 {
            let prefix = complex_tensor::<C>(&tables.values[..2 * length], &[length]);
            let produced = complex_words::<C>(&(rows.apply)(&prefix).unwrap());
            assert_eq!(produced, full[..2 * length], "{label} prefix {length}");
        }
    }
}

#[test]
fn layouts_and_prefixes_equal_the_grid() {
    layouts_equal_grid::<C64>(&tables!(table_c64));
    layouts_equal_grid::<C128>(&tables!(table_c128));
}

fn empty_shapes<C: Complex>(tables: &Tables) {
    for shape in [vec![0], vec![2, 0, 3], vec![0, 1]] {
        let input = Tensor::from_slice(&Vec::<C>::new())
            .unwrap()
            .reshape(&shape)
            .unwrap();

        for rows in &tables.rows {
            let output = (rows.apply)(&input).unwrap();
            assert_eq!(output.shape(), shape.as_slice(), "{}", rows.name);
            assert_eq!(output.dtype().identity(), C::descriptor().identity());
        }
    }
}

#[test]
fn empty_shapes_keep_their_shape_and_dtype() {
    empty_shapes::<C64>(&tables!(table_c64));
    empty_shapes::<C128>(&tables!(table_c128));
}

/// Independent identities over a sweep in C128: `sigmoid(z) + sigmoid(-z) = 1`,
/// `silu(z) = z sigmoid(z)` and `sigmoid(z) = (1 + tanh(z/2)) / 2`.
#[test]
fn results_satisfy_their_identities() {
    let mut pairs = Vec::new();
    for real in [-30.0_f64, -3.5, -1.25, -0.5, 0.25, 1.0, 2.5, 9.0] {
        for imaginary in [-7.0_f64, -2.0, -0.75, 0.5, 1.5, 3.0, 12.0] {
            pairs.push(C128::new(real, imaginary));
        }
    }

    let input = Tensor::from_slice(&pairs).unwrap();
    let values = |tensor: Tensor| tensor.to_vec::<C128>().unwrap();
    let product = |left: C128, right: C128| {
        C128::new(
            left.re * right.re - left.im * right.im,
            left.re * right.im + left.im * right.re,
        )
    };
    let close = |left: C128, right: C128, tolerance: f64| {
        let scale = right.re.abs().max(right.im.abs()).max(1e-300);
        (left.re - right.re).abs() <= tolerance * scale
            && (left.im - right.im).abs() <= tolerance * scale
    };

    let sigmoid = values(input.sigmoid().unwrap());
    let negated: Vec<C128> = pairs.iter().map(|z| C128::new(-z.re, -z.im)).collect();
    let mirrored = values(Tensor::from_slice(&negated).unwrap().sigmoid().unwrap());
    let silu = values(input.silu().unwrap());
    let halved: Vec<C128> = pairs
        .iter()
        .map(|z| C128::new(0.5 * z.re, 0.5 * z.im))
        .collect();
    let half_tanh = values(Tensor::from_slice(&halved).unwrap().tanh().unwrap());

    for (index, z) in pairs.iter().enumerate() {
        let total = C128::new(
            sigmoid[index].re + mirrored[index].re,
            sigmoid[index].im + mirrored[index].im,
        );

        assert!(
            (total.re - 1.0).abs() <= 1e-12 && total.im.abs() <= 1e-12,
            "sigmoid(z) + sigmoid(-z) at {z:?}: {total:?}"
        );
        assert!(
            close(silu[index], product(*z, sigmoid[index]), 1e-13),
            "silu at {z:?}"
        );

        let expected = C128::new(0.5 * (1.0 + half_tanh[index].re), 0.5 * half_tanh[index].im);
        let scale = expected.re.abs().max(expected.im.abs()).max(1e-3);

        assert!(
            (sigmoid[index].re - expected.re).abs() <= 1e-10 * scale
                && (sigmoid[index].im - expected.im).abs() <= 1e-10 * scale,
            "sigmoid by tanh at {z:?}: {:?} vs {expected:?}",
            sigmoid[index]
        );
    }
}
