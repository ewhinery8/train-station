//! R03.03c04b: `sqrt`, `rsqrt`, `reciprocal`, `sin`, `cos` and `tan` on C64 and C128 against
//! LibTorch 2.14 at the public contract. The tables are the bit words of the native probe
//! `r03-03c04b-probe.cpp`: a 110-pair grid (both zeros, `-2`, `1`, `100`, `800`, both infinities
//! and NaN in each component, the branch cut, the exponential-split and scaling edges of each
//! width and a few finite pairs), each pair run alone so LibTorch's scalar `std::` path decides
//! it, with the value and the gradient at five complex seeds. Zeros (with their sign),
//! infinities and NaN agree in class exactly; a finite component agrees within a few ULP of its
//! format, or within the same number of ULP of the larger component of the pair, which is the
//! bound a cancelling component can promise.
//!
//! Also here: the underscore forms equal the functional ones and refuse a tracked leaf, a
//! transposed view, an offset slice and every prefix equal the grid, empty shapes keep their
//! shape, and each result is checked against an independent identity (`sqrt(z)^2`,
//! `rsqrt * sqrt`, `reciprocal * z`, `sin^2 + cos^2`, `tan = sin / cos`).
#![allow(clippy::min_ident_chars)]
#[path = "../unary_complex/support.rs"]
mod support;
#[rustfmt::skip]
mod table_c128;
#[rustfmt::skip]
mod table_c64;

use train_station::{C64, C128, ErrorKind, Tensor, no_grad};

use support::{
    Complex, Functional, Tolerance, assert_words, backward, complex_tensor, complex_words,
};

/// The probe rows of one operation.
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

macro_rules! row {
    ($module:ident, $name:literal, $apply:expr, $in_place:expr, $value:ident, $grads:ident) => {
        Rows {
            name: $name,
            apply: $apply,
            in_place: $in_place,
            value: $module::$value,
            grads: &$module::$grads,
        }
    };
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            rows: vec![
                row!(
                    $module,
                    "sqrt",
                    Tensor::sqrt,
                    Tensor::sqrt_,
                    SQRT_VALUE,
                    SQRT_GRADS
                ),
                row!(
                    $module,
                    "rsqrt",
                    Tensor::rsqrt,
                    Tensor::rsqrt_,
                    RSQRT_VALUE,
                    RSQRT_GRADS
                ),
                row!(
                    $module,
                    "reciprocal",
                    Tensor::reciprocal,
                    Tensor::reciprocal_,
                    RECIPROCAL_VALUE,
                    RECIPROCAL_GRADS
                ),
                row!(
                    $module,
                    "sin",
                    Tensor::sin,
                    Tensor::sin_,
                    SIN_VALUE,
                    SIN_GRADS
                ),
                row!(
                    $module,
                    "cos",
                    Tensor::cos,
                    Tensor::cos_,
                    COS_VALUE,
                    COS_GRADS
                ),
                row!(
                    $module,
                    "tan",
                    Tensor::tan,
                    Tensor::tan_,
                    TAN_VALUE,
                    TAN_GRADS
                ),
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

/// The underscore forms publish the functional bits and gradient; a tracked leaf is refused
/// unless gradients are off.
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

/// A transposed view and an offset slice give the grid's bits, and a prefix of every length (each
/// vector tail) equals the full result's prefix.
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

/// Independent identities over a sweep in C128: `sqrt(z)^2 = z`, `rsqrt(z) sqrt(z) = 1`,
/// `reciprocal(z) z = 1`, `sin^2 + cos^2 = 1` and `tan = sin / cos`.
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

    let root = values(input.sqrt().unwrap());
    let inverse_root = values(input.rsqrt().unwrap());
    let inverse = values(input.reciprocal().unwrap());
    let sine = values(input.sin().unwrap());
    let cosine = values(input.cos().unwrap());
    let tangent = values(input.tan().unwrap());

    for (index, z) in pairs.iter().enumerate() {
        assert!(
            close(product(root[index], root[index]), *z, 1e-14),
            "sqrt {z:?}"
        );
        assert!(root[index].re >= 0.0, "principal root {z:?}");
        assert!(
            close(
                product(inverse_root[index], root[index]),
                C128::new(1.0, 0.0),
                1e-14
            ),
            "rsqrt {z:?}"
        );
        assert!(
            close(product(inverse[index], *z), C128::new(1.0, 0.0), 1e-14),
            "reciprocal {z:?}"
        );

        let squares = product(sine[index], sine[index]);
        let cosines = product(cosine[index], cosine[index]);
        let scale = squares.re.abs().max(cosines.re.abs()).max(1.0);

        assert!(
            (squares.re + cosines.re - 1.0).abs() <= 1e-13 * scale
                && (squares.im + cosines.im).abs() <= 1e-13 * scale,
            "sin^2 + cos^2 at {z:?}"
        );
        assert!(
            close(product(tangent[index], cosine[index]), sine[index], 1e-13),
            "tan {z:?}"
        );
    }
}
