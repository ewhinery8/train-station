//! R03.03c01e: `abs` (a real result), `neg`, `exp`, `exp2`, `expm1`, `log`, `log2`, `log10` and
//! `log1p` on C64 and C128 against LibTorch 2.14 at the public contract. The tables are the bit
//! words of the native probe `r03-03c01e-probe.cpp`: a 70-pair grid (both zeros, `-2`, `1`, `800`,
//! both infinities and NaN in each component, and six finite pairs), each pair run alone so
//! LibTorch's scalar `std::` path decides it, with the value and the gradient at five seeds (a
//! complex seed; `abs` has real seeds). Zeros (with their sign), infinities and NaN agree in
//! class exactly; a finite component agrees within a few ULP of its format, or within the same
//! number of ULP of the larger component of the pair, which is the bound a cancelling component
//! can promise.
//!
//! Also here: `neg_` equals the functional form and `abs_` is a `Dtype` error that keeps the
//! target, a transposed view and an offset slice equal the grid, the empty shape keeps its shape,
//! `sign` stays refused, and each result is checked against an independent identity (`exp` of
//! `log`, `exp2` against `exp`, `log2` and `log10` against `log`, `abs` against `hypot`).
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod table_c128;
#[rustfmt::skip]
mod table_c64;

mod support;

use train_station::{C64, C128, ErrorKind, F32_DTYPE, F64_DTYPE, Tensor, no_grad};

use support::*;

/// The probe rows of one operation.
struct Rows {
    name: &'static str,
    apply: Functional,
    value: &'static [u64],
    grads: &'static [&'static [u64]],
    real_output: bool,
}

struct Tables {
    values: &'static [u64],
    seeds: &'static [u64],
    real_seeds: &'static [u64],
    rows: Vec<Rows>,
}

macro_rules! row {
    ($module:ident, $name:literal, $apply:expr, $value:ident, $grads:ident, $real:literal) => {
        Rows {
            name: $name,
            apply: $apply,
            value: $module::$value,
            grads: &$module::$grads,
            real_output: $real,
        }
    };
}

macro_rules! tables {
    ($module:ident) => {
        Tables {
            values: $module::VALUES,
            seeds: $module::SEEDS,
            real_seeds: $module::REAL_SEEDS,
            rows: vec![
                row!($module, "abs", Tensor::abs, ABS_VALUE, ABS_GRADS, true),
                row!($module, "neg", Tensor::neg, NEG_VALUE, NEG_GRADS, false),
                row!($module, "exp", Tensor::exp, EXP_VALUE, EXP_GRADS, false),
                row!($module, "exp2", Tensor::exp2, EXP2_VALUE, EXP2_GRADS, false),
                row!(
                    $module,
                    "expm1",
                    Tensor::expm1,
                    EXPM1_VALUE,
                    EXPM1_GRADS,
                    false
                ),
                row!($module, "log", Tensor::log, LOG_VALUE, LOG_GRADS, false),
                row!($module, "log2", Tensor::log2, LOG2_VALUE, LOG2_GRADS, false),
                row!(
                    $module,
                    "log10",
                    Tensor::log10,
                    LOG10_VALUE,
                    LOG10_GRADS,
                    false
                ),
                row!(
                    $module,
                    "log1p",
                    Tensor::log1p,
                    LOG1P_VALUE,
                    LOG1P_GRADS,
                    false
                ),
            ],
        }
    };
}

/// The seed `index` repeated over `count` elements.
fn repeated<C: Complex, R: Real>(
    tables: &Tables,
    (index, real_output): (usize, bool),
    count: usize,
) -> Tensor {
    if real_output {
        return real_tensor::<R>(&vec![tables.real_seeds[index]; count], &[count]);
    }

    let words: Vec<u64> = (0..count)
        .flat_map(|_| [tables.seeds[2 * index], tables.seeds[2 * index + 1]])
        .collect();
    complex_tensor::<C>(&words, &[count])
}

/// `expm1`'s derivative `grad * (conj(y) + 1)` cancels when `y` is near `-1`, so LibTorch's own
/// rounding of `y` moves the result by ULPs of the cotangent's magnitude, not of the result.
fn cancellation_floor<C: Complex>(tables: &Tables, rows: &Rows, index: usize) -> f64 {
    if rows.name != "expm1" {
        return 0.0;
    }

    let seed = (tables.seeds[2 * index], tables.seeds[2 * index + 1]);
    let large = magnitude(seed.0, C::BITS).max(magnitude(seed.1, C::BITS));

    if large.is_finite() { large } else { 0.0 }
}

fn grid_matches<C: Complex, R: Real>(tables: &Tables) {
    let count = tables.values.len() / 2;
    let complex_bound = |floor| Tolerance {
        bits: C::BITS,
        ulp_limit: C::ULPS,
        group: 2,
        floor,
    };

    for rows in &tables.rows {
        let label = format!("{} {}", C::NAME, rows.name);
        let input = complex_tensor::<C>(tables.values, &[count]);
        let value = (rows.apply)(&input).unwrap();

        if rows.real_output {
            assert_eq!(
                value.dtype().identity(),
                R::descriptor().identity(),
                "{label}"
            );
            let real_bound = Tolerance {
                group: 1,
                ..complex_bound(0.0)
            };
            assert_words(&label, (&real_words::<R>(&value), rows.value), real_bound);
        } else {
            assert_eq!(
                value.dtype().identity(),
                input.dtype().identity(),
                "{label}"
            );
            assert_words(
                &label,
                (&complex_words::<C>(&value), rows.value),
                complex_bound(0.0),
            );
        }

        for (index, wanted) in rows.grads.iter().enumerate() {
            let leaf = complex_tensor::<C>(tables.values, &[count])
                .requires_grad(true)
                .unwrap();
            backward(
                &(rows.apply)(&leaf).unwrap(),
                repeated::<C, R>(tables, (index, rows.real_output), count),
            );
            assert_words(
                &format!("{label} gradient at seed {index}"),
                (&complex_words::<C>(&leaf.grad().expect("gradient")), wanted),
                complex_bound(cancellation_floor::<C>(tables, rows, index)),
            );
        }
    }
}

#[test]
fn grid_values_and_seeded_gradients_match_libtorch() {
    grid_matches::<C64, f32>(&tables!(table_c64));
    grid_matches::<C128, f64>(&tables!(table_c128));
}

/// `neg_` publishes the functional bits and gradient; `abs_` cannot hold a real result in a
/// complex target (a `Dtype` error that keeps the target); a tracked leaf is refused unless
/// gradients are off.
fn in_place_forms<C: Complex>(tables: &Tables) {
    let count = tables.values.len() / 2;
    let functional =
        complex_words::<C>(&complex_tensor::<C>(tables.values, &[count]).neg().unwrap());
    let mut target = complex_tensor::<C>(tables.values, &[count]);
    target.neg_().unwrap();
    assert_eq!(complex_words::<C>(&target), functional, "{} neg_", C::NAME);

    let mut kept = complex_tensor::<C>(tables.values, &[count]);
    let error = kept.abs_().expect_err("abs_ on complex");
    assert_eq!(error.kind(), ErrorKind::Dtype, "{} abs_", C::NAME);
    assert_eq!(
        complex_words::<C>(&kept),
        tables.values,
        "{} abs_ target",
        C::NAME
    );

    for apply in [Tensor::exp_, Tensor::log_] {
        let mut leaf = complex_tensor::<C>(&tables.values[..8], &[4])
            .requires_grad(true)
            .unwrap();
        assert_eq!(
            apply(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient
        );
        assert_eq!(complex_words::<C>(&leaf), tables.values[..8]);
        let _guard = no_grad();
        apply(&mut leaf).unwrap();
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
        let full = (rows.apply)(&input).unwrap().contiguous().unwrap();

        let full_bytes = if rows.real_output {
            real_bytes(&full, C::BITS)
        } else {
            complex_words::<C>(&full)
        };
        let width = if rows.real_output { 1 } else { 2 };

        let padded = complex_tensor::<C>(&[&[0, 0], tables.values].concat(), &[count + 1])
            .narrow(0, 1, count)
            .unwrap();
        let sliced = (rows.apply)(&padded).unwrap();
        let sliced_bytes = if rows.real_output {
            real_bytes(&sliced, C::BITS)
        } else {
            complex_words::<C>(&sliced)
        };
        assert_eq!(sliced_bytes, full_bytes, "{label} slice");

        let matrix = complex_tensor::<C>(&tables.values[..2 * 64], &[8, 8]);
        let transposed = matrix.transpose(0, 1).unwrap();
        let words = |tensor: &Tensor| {
            if rows.real_output {
                real_bytes(tensor, C::BITS)
            } else {
                complex_words::<C>(tensor)
            }
        };
        let produced = words(&(rows.apply)(&transposed).unwrap());
        let straight = words(&(rows.apply)(&matrix).unwrap());
        let wanted: Vec<u64> = (0..64)
            .flat_map(|index| {
                let source = (index % 8) * 8 + index / 8;
                straight[width * source..width * (source + 1)].to_vec()
            })
            .collect();
        assert_eq!(produced, wanted, "{label} transposed");

        for length in 1..=9 {
            let prefix = complex_tensor::<C>(&tables.values[..2 * length], &[length]);
            let produced = words(&(rows.apply)(&prefix).unwrap());
            assert_eq!(
                produced,
                full_bytes[..width * length],
                "{label} prefix {length}"
            );
        }
    }
}

#[test]
fn layouts_and_prefixes_equal_the_grid() {
    layouts_equal_grid::<C64>(&tables!(table_c64));
    layouts_equal_grid::<C128>(&tables!(table_c128));
}

#[test]
fn empty_shapes_keep_their_shape_and_dtype() {
    empty_shapes::<C64>(&F32_DTYPE);
    empty_shapes::<C128>(&F64_DTYPE);
}

fn empty_shapes<C: Complex>(real: &train_station::Dtype) {
    let dtype = C::descriptor();

    for shape in [vec![0], vec![2, 0, 3], vec![0, 1]] {
        let input = Tensor::from_slice(&Vec::<C>::new())
            .unwrap()
            .reshape(&shape)
            .unwrap();
        for apply in [
            Tensor::neg,
            Tensor::exp,
            Tensor::exp2,
            Tensor::expm1,
            Tensor::log,
            Tensor::log2,
            Tensor::log10,
            Tensor::log1p,
        ] {
            let output = apply(&input).unwrap();
            assert_eq!(output.shape(), shape.as_slice());
            assert_eq!(output.dtype().identity(), dtype.identity());
        }

        let magnitude = input.abs().unwrap();
        assert_eq!(magnitude.shape(), shape.as_slice());
        assert_eq!(magnitude.dtype().identity(), real.identity());
    }
}

#[test]
fn sign_stays_refused_on_complex() {
    for input in [
        Tensor::from_slice(&[C64::new(1.0, 2.0)]).unwrap(),
        Tensor::from_slice(&[C128::new(1.0, 2.0)]).unwrap(),
    ] {
        let error = input.sign().expect_err("sign is refused");
        assert_eq!(error.kind(), ErrorKind::Dtype);
    }
}

/// Independent identities over a sweep: `exp(log z) = z`, `exp2(z) = exp(z ln2)`,
/// `log2` and `log10` against `log`, `abs` against `hypot`, `log1p` and `expm1` against the
/// definitions where they do not cancel.
#[test]
fn results_satisfy_their_identities() {
    let mut pairs = Vec::new();
    for real in [-30.0_f64, -3.5, -1.25, -0.5, 0.25, 1.0, 2.5, 9.0, 40.0] {
        for imaginary in [-7.0_f64, -2.0, -0.75, 0.5, 1.5, 3.0, 12.0] {
            pairs.push(C128::new(real, imaginary));
        }
    }

    let input = Tensor::from_slice(&pairs).unwrap();
    let values = |tensor: Tensor| tensor.to_vec::<C128>().unwrap();
    let close = |left: C128, right: C128, tolerance: f64| {
        let scale = right.re.abs().max(right.im.abs()).max(1e-300);
        (left.re - right.re).abs() <= tolerance * scale
            && (left.im - right.im).abs() <= tolerance * scale
    };

    let round_trip = values(input.log().unwrap().exp().unwrap());
    let exp2 = values(input.exp2().unwrap());
    let scaled: Vec<C128> = pairs
        .iter()
        .map(|z| C128::new(z.re * std::f64::consts::LN_2, z.im * std::f64::consts::LN_2))
        .collect();
    let exp = values(Tensor::from_slice(&scaled).unwrap().exp().unwrap());
    let log = values(input.log().unwrap());
    let log2 = values(input.log2().unwrap());
    let log10 = values(input.log10().unwrap());
    let magnitudes = input.abs().unwrap().to_vec::<f64>().unwrap();

    for (index, z) in pairs.iter().enumerate() {
        assert!(close(round_trip[index], *z, 1e-13), "exp(log {z:?})");
        assert!(close(exp2[index], exp[index], 1e-13), "exp2 {z:?}");
        let ln2 = std::f64::consts::LN_2;
        let ln10 = std::f64::consts::LN_10;
        assert!(close(
            log2[index],
            C128::new(log[index].re / ln2, log[index].im / ln2),
            1e-14
        ));
        assert!(close(
            log10[index],
            C128::new(log[index].re / ln10, log[index].im / ln10),
            1e-14
        ));
        assert!((magnitudes[index] - z.re.hypot(z.im)).abs() <= 1e-14 * magnitudes[index]);
    }

    // `log1p` and `expm1` of a small argument keep relative accuracy where `log(1 + z)` and
    // `exp(z) - 1` would not: compare with the leading series terms.
    let small = C128::new(3e-9, -2e-9);
    let tiny = Tensor::from_slice(&[small]).unwrap();
    let log1p = values(tiny.log1p().unwrap())[0];
    let series = C128::new(
        small.re - (small.re * small.re - small.im * small.im) / 2.0,
        small.im - small.re * small.im,
    );
    assert!(close(log1p, series, 1e-8), "log1p small {log1p:?}");
    let expm1 = values(tiny.expm1().unwrap())[0];
    let series = C128::new(
        small.re + (small.re * small.re - small.im * small.im) / 2.0,
        small.im + small.re * small.im,
    );
    assert!(close(expm1, series, 1e-8), "expm1 small {expm1:?}");
}
