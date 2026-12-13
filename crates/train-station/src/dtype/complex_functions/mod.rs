//! Principal complex elementary functions in the native component width.
//!
//! The algorithms use permissive FreeBSD msun sources and published Hull–Fairgrieve–Tang
//! formulas, with C99 Annex G special values and Kahan's signed branch cuts. The C128 `acos`
//! entry preserves c10's subtraction from `pi/2`. Every body is a pure component function,
//! independent of tensor layout and worker count.

mod circular_hyperbolic;
mod entry_points;
mod inverse;
mod sqrt;
mod support;

#[cfg(test)]
mod tests;

/// The functions of one component width, as the module `$module` over `$real`.
macro_rules! complex_functions {
    ($module:ident, $real:ident, $acos_from_asin:literal) => {
        pub(super) mod $module {
            super::support::support_items!($real);
            super::sqrt::sqrt_items!($real);
            super::circular_hyperbolic::circular_hyperbolic_items!($real);
            super::inverse::inverse_items!($real);
            super::entry_points::entry_points!($real, $acos_from_asin);
        }
    };
}

complex_functions!(single, f32, false);
complex_functions!(double, f64, true);
