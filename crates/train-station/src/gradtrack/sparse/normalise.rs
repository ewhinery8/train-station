//! Dense-add zero normalization for item cotangents.

use crate::gradtrack::sparse::{ItemScalar, Region, Scatter};

impl Scatter {
    /// Adds positive zero to the region, clearing negative zero and quieting signaling NaNs.
    pub(super) fn normalise_region(&mut self, region: Region) {
        self.normalise(region, false);
    }

    pub(super) fn normalise_outside(&mut self, region: Region) {
        self.normalise(region, true);
    }

    fn normalise(&mut self, region: Region, outside: bool) {
        let identity = self
            .runtime
            .dtype(self.checked.dtype)
            .expect("checked dtype")
            .identity();

        match identity {
            identity if identity == crate::dtype::F16_DTYPE.identity() => {
                self.normalise_of::<crate::dtype::F16>(region, outside)
            }
            identity if identity == crate::dtype::BF16_DTYPE.identity() => {
                self.normalise_of::<crate::dtype::Bf16>(region, outside)
            }
            identity if identity == crate::dtype::F64_DTYPE.identity() => {
                self.normalise_of::<f64>(region, outside)
            }
            identity if identity == crate::dtype::C64_DTYPE.identity() => {
                self.normalise_of::<crate::dtype::C64>(region, outside)
            }
            identity if identity == crate::dtype::C128_DTYPE.identity() => {
                self.normalise_of::<crate::dtype::C128>(region, outside)
            }
            _ => self.normalise_of::<f32>(region, outside),
        }
    }

    fn normalise_of<E: ItemScalar>(&mut self, region: Region, outside: bool) {
        if outside {
            self.normalise_outside_of::<E>(region);
            return;
        }

        let cells = self.cells::<E>();
        for outer_at in 0..region.outer {
            let start = region.block(outer_at);
            #[cfg(test)]
            crate::gradtrack::sparse::tests::record_visits(region.inner);
            for cell in &mut cells[start..start + region.inner] {
                *cell = cell.plus(E::ZERO);
            }
        }
    }

    /// `x + 0.0` on every cell outside `region`.
    fn normalise_outside_of<E: ItemScalar>(&mut self, region: Region) {
        let cells = self.cells::<E>();
        let mut next = 0usize;

        for outer_at in 0..region.outer {
            let start = region.block(outer_at);
            #[cfg(test)]
            crate::gradtrack::sparse::tests::record_visits(start - next);
            for cell in &mut cells[next..start] {
                *cell = cell.plus(E::ZERO);
            }
            next = start + region.inner;
        }

        #[cfg(test)]
        crate::gradtrack::sparse::tests::record_visits(cells.len() - next);
        for cell in &mut cells[next..] {
            *cell = cell.plus(E::ZERO);
        }
    }

    /// Only the previous exact region can still need a zero addition. Its intersection
    /// with the arriving region must instead receive the next seeded addition directly.
    #[cfg(test)]
    pub(super) fn normalise_difference(&mut self, held: Region, next: Region) {
        let identity = self
            .runtime
            .dtype(self.checked.dtype)
            .expect("checked dtype")
            .identity();

        match identity {
            identity if identity == crate::dtype::F16_DTYPE.identity() => {
                self.normalise_difference_of::<crate::dtype::F16>(held, next)
            }
            identity if identity == crate::dtype::BF16_DTYPE.identity() => {
                self.normalise_difference_of::<crate::dtype::Bf16>(held, next)
            }
            identity if identity == crate::dtype::F64_DTYPE.identity() => {
                self.normalise_difference_of::<f64>(held, next)
            }
            identity if identity == crate::dtype::C64_DTYPE.identity() => {
                self.normalise_difference_of::<crate::dtype::C64>(held, next)
            }
            identity if identity == crate::dtype::C128_DTYPE.identity() => {
                self.normalise_difference_of::<crate::dtype::C128>(held, next)
            }
            _ => self.normalise_difference_of::<f32>(held, next),
        }
    }

    #[cfg(test)]
    fn normalise_difference_of<E: ItemScalar>(&mut self, held: Region, next: Region) {
        let cells = self.cells::<E>();
        for outer_at in 0..held.outer {
            let start = held.block(outer_at);
            crate::gradtrack::sparse::tests::record_visits(held.inner);
            for (offset, cell) in cells[start..start + held.inner].iter_mut().enumerate() {
                // Regions are nonempty selections in a nonempty, validated parent.
                if ((start + offset) / next.inner) % next.size != next.index {
                    *cell = cell.plus(E::ZERO);
                }
            }
        }
    }
}
