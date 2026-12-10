//! Independent fixed-tree statistics built from outward IEEE intervals.
use crate::correctness::oracle::training_interval::Interval;

pub(super) fn sum(values: &[Interval]) -> Interval {
    let blocks: Vec<_> = values
        .chunks(512)
        .map(|block| {
            let mut lanes = [Interval::point(0.0); 32];
            for (index, &value) in block.iter().enumerate() {
                lanes[index % 32] = lanes[index % 32].add(value);
            }

            for width in [16, 8, 4, 2, 1] {
                for lane in 0..width {
                    lanes[lane] = lanes[lane].add(lanes[lane + width]);
                }
            }

            lanes[0]
        })
        .collect();

    tree(&blocks, Interval::point(0.0), Interval::add)
}

pub(super) fn sum_f32(values: &[Interval]) -> Interval {
    let blocks: Vec<_> = values
        .chunks(1024)
        .map(|block| {
            let mut lanes = [Interval::point(0.0); 64];
            for (index, &value) in block.iter().enumerate() {
                lanes[index % 64] = lanes[index % 64].add(value).f32();
            }

            for width in [32, 16, 8, 4, 2, 1] {
                for lane in 0..width {
                    lanes[lane] = lanes[lane].add(lanes[lane + width]).f32();
                }
            }

            lanes[0]
        })
        .collect();

    tree(&blocks, Interval::point(0.0), |left, right| {
        left.add(right).f32()
    })
}

#[derive(Clone, Copy)]
struct Normalizer {
    maximum: f64,
    sum: Interval,
}

impl Normalizer {
    fn combine(self, right: Self) -> Self {
        let maximum = self.maximum.max(right.maximum);

        if maximum == f64::NEG_INFINITY {
            return Self {
                maximum,
                sum: Interval::point(0.0),
            };
        }

        let left_scale = Interval::point(self.maximum)
            .sub(Interval::point(maximum))
            .f32()
            .exp();
        let right_scale = Interval::point(right.maximum)
            .sub(Interval::point(maximum))
            .f32()
            .exp();

        Self {
            maximum,
            sum: self
                .sum
                .mul(left_scale)
                .f32()
                .add(right.sum.mul(right_scale).f32())
                .f32(),
        }
    }
}

pub(super) fn normalizer(values: &[f64]) -> (f64, Interval) {
    let blocks: Vec<_> = values
        .chunks(1024)
        .map(|block| {
            let maximum = block.iter().copied().fold(f64::NEG_INFINITY, f64::max);

            if maximum == f64::NEG_INFINITY {
                return Normalizer {
                    maximum,
                    sum: Interval::point(0.0),
                };
            }

            let terms: Vec<_> = block
                .iter()
                .map(|&value| {
                    Interval::point(value)
                        .sub(Interval::point(maximum))
                        .f32()
                        .exp()
                })
                .collect();

            Normalizer {
                maximum,
                sum: sum_f32(&terms),
            }
        })
        .collect();

    let result = tree(
        &blocks,
        Normalizer {
            maximum: f64::NEG_INFINITY,
            sum: Interval::point(0.0),
        },
        Normalizer::combine,
    );

    (result.maximum, result.sum)
}

#[derive(Clone, Copy)]
struct Moment {
    count: usize,
    total: Interval,
    mean: Interval,
    centered: Interval,
}

impl Moment {
    const EMPTY: Self = Self {
        count: 0,
        total: Interval::point(0.0),
        mean: Interval::point(0.0),
        centered: Interval::point(0.0),
    };
    fn push(&mut self, value: f64) {
        self.count += 1;
        self.total = self.total.add(Interval::point(value));

        if self.count == 1 {
            self.mean = Interval::point(value);
            return;
        }

        let delta = Interval::point(value).sub(self.mean);
        self.mean = self.mean.add(delta.div(Interval::point(self.count as f64)));
        self.centered = self
            .centered
            .add(delta.mul(Interval::point(value).sub(self.mean)));
    }

    fn combine(self, right: Self) -> Self {
        if self.count == 0 {
            return right;
        }
        if right.count == 0 {
            return self;
        }

        let count = self.count + right.count;
        let delta = right.mean.sub(self.mean);
        let fraction = Interval::point(right.count as f64).div(Interval::point(count as f64));
        let correction = delta
            .mul(delta)
            .mul(Interval::point(self.count as f64).mul(fraction));

        Self {
            count,
            total: self.total.add(right.total),
            mean: self.mean.add(delta.mul(fraction)),
            centered: self.centered.add(right.centered).add(correction),
        }
    }
}

/// Models the declared W32/B512 leaves with an independently recursive tree.
pub(super) fn statistics(values: &[f64], layer: bool, epsilon: f64) -> (Interval, Interval) {
    let extent = values.len();

    let (mean, variance) = if layer {
        let blocks: Vec<_> = values
            .chunks(512)
            .map(|block| {
                let mut lanes = [Moment::EMPTY; 32];
                for (index, &value) in block.iter().enumerate() {
                    lanes[index % 32].push(value);
                }

                for width in [16, 8, 4, 2, 1] {
                    for lane in 0..width {
                        lanes[lane] = lanes[lane].combine(lanes[lane + width]);
                    }
                }

                lanes[0]
            })
            .collect();

        let moments = tree(&blocks, Moment::EMPTY, Moment::combine);
        (
            moments.total.div(Interval::point(extent as f64)),
            moments.centered.div(Interval::point(extent as f64)),
        )
    } else {
        let squares: Vec<_> = values
            .iter()
            .map(|&value| Interval::point(value).mul(Interval::point(value)))
            .collect();
        (
            Interval::point(0.0),
            sum(&squares).div(Interval::point(extent as f64)),
        )
    };

    let rstd = Interval::point(1.0).div(variance.add(Interval::point(epsilon)).sqrt());
    (mean, rstd)
}

pub(super) fn tree<T: Clone>(values: &[T], empty: T, combine: fn(T, T) -> T) -> T {
    if values.is_empty() {
        return empty;
    }
    if values.len() == 1 {
        return values[0].clone();
    }

    let split = 1usize << (values.len() - 1).ilog2();
    combine(
        tree(&values[..split], empty.clone(), combine),
        tree(&values[split..], empty, combine),
    )
}
