//! Materializer gradients, snapshot copies and byte-exact team copies of wide elements.

pub(super) mod snapshot;
pub(super) mod tile;

use crate::dtype::{Bool, C64, C128, Element, F64_DTYPE};
use crate::ops::shared::tests::test_support::forced as forced_runtime;
use crate::tensor::Tensor;

/// A 3 x 4 matrix of `values`, its transpose, a sliced column view, and what each must read.
fn strided_views_match_logical_order<T: Element + PartialEq + std::fmt::Debug + Copy>(
    values: [T; 12],
) {
    let matrix = Tensor::from_slice(&values)
        .unwrap()
        .reshape(&[3, 4])
        .unwrap();
    let transposed = matrix.transpose(0, 1).unwrap();
    let want: Vec<T> = (0..4)
        .flat_map(|column| (0..3).map(move |row| values[row * 4 + column]))
        .collect();

    let packed = transposed.contiguous().unwrap();
    assert!(packed.layout().is_contiguous());
    assert_eq!(packed.to_vec::<T>().unwrap(), want);
    assert_eq!(packed.reshape(&[12]).unwrap().to_vec::<T>().unwrap(), want);

    let offset = matrix.slice(1, crate::SliceRange::new(1, 3)).unwrap();
    let want_offset: Vec<T> = (0..3)
        .flat_map(|row| (1..3).map(move |column| values[row * 4 + column]))
        .collect();
    assert_eq!(
        offset.contiguous().unwrap().to_vec::<T>().unwrap(),
        want_offset
    );
}

#[test]
fn strided_views_of_every_bool_and_integer_dtype_materialize_in_logical_order() {
    strided_views_match_logical_order::<Bool>(std::array::from_fn(|index| {
        Bool((index % 3 == 0) as u8)
    }));
    strided_views_match_logical_order::<i8>(std::array::from_fn(|index| index as i8 - 5));
    strided_views_match_logical_order::<u8>(std::array::from_fn(|index| 250 + index as u8 % 6));
    strided_views_match_logical_order::<i16>(std::array::from_fn(|index| index as i16 * -300));
    strided_views_match_logical_order::<u16>(std::array::from_fn(|index| 65_000 + index as u16));
    strided_views_match_logical_order::<i32>(std::array::from_fn(|index| index as i32 * -70_000));
    strided_views_match_logical_order::<u32>(std::array::from_fn(|index| u32::MAX - index as u32));
    strided_views_match_logical_order::<i64>(std::array::from_fn(|index| i64::MIN + index as i64));
    strided_views_match_logical_order::<u64>(std::array::from_fn(|index| u64::MAX - index as u64));
    strided_views_match_logical_order::<i128>(std::array::from_fn(|index| {
        i128::MIN + (index as i128) * (1 << 100)
    }));
    strided_views_match_logical_order::<u128>(std::array::from_fn(|index| {
        u128::MAX - (index as u128) * (1 << 90)
    }));
}

#[test]
fn strided_views_of_complex_materialize_in_logical_order() {
    strided_views_match_logical_order::<C64>(std::array::from_fn(|index| {
        C64::new(index as f32 - 5.5, -0.0 - index as f32 * 0.25)
    }));
    strided_views_match_logical_order::<C128>(std::array::from_fn(|index| {
        C128::new(
            f64::from(index as u32) * 1e300,
            f64::NEG_INFINITY + index as f64,
        )
    }));
}

/// A tracked transposed complex source returns its cotangent unchanged to the source layout.
#[test]
fn complex_materializer_returns_its_cotangent_to_the_source_layout() {
    let values: Vec<C64> = (0..12)
        .map(|index| C64::new(index as f32, -(index as f32)))
        .collect();

    let source = Tensor::from_slice(&values)
        .unwrap()
        .reshape(&[3, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let packed = source.transpose(0, 1).unwrap().contiguous().unwrap();
    let seed_values: Vec<C64> = (0..12)
        .map(|index| C64::new(0.5 + index as f32, 100.0 - index as f32))
        .collect();
    let seed = Tensor::from_slice(&seed_values)
        .unwrap()
        .reshape(&[4, 3])
        .unwrap();

    packed
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let grad = source.grad().expect("the source receives a gradient");
    assert_eq!(grad.shape(), &[3, 4]);
    let want: Vec<C64> = (0..3)
        .flat_map(|row| (0..4).map(move |column| (row, column)))
        .map(|(row, column)| seed_values[column * 3 + row])
        .collect();
    assert_eq!(grad.to_vec::<C64>().unwrap(), want);

    let mut target = source.detach();
    target.copy_(&source.detach()).unwrap();
    assert_eq!(target.to_vec::<C64>().unwrap(), values);
}

#[test]
fn snapshot_copy_moves_integers_bool_and_f64() {
    let mut target = Tensor::from_slice(&[0i64, 0, 0]).unwrap();
    target
        .copy_(&Tensor::from_slice(&[i64::MIN, 7, i64::MAX]).unwrap())
        .unwrap();
    assert_eq!(target.to_vec::<i64>().unwrap(), [i64::MIN, 7, i64::MAX]);

    let mut flags = Tensor::from_bool_slice(&[false, false]).unwrap();
    flags
        .copy_(&Tensor::from_bool_slice(&[true, false]).unwrap())
        .unwrap();
    assert_eq!(flags.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);

    let mut wide = Tensor::from_slice(&[0u128, 0]).unwrap();
    wide.copy_(&Tensor::from_slice(&[u128::MAX, 1]).unwrap())
        .unwrap();
    assert_eq!(wide.to_vec::<u128>().unwrap(), [u128::MAX, 1]);

    let mut doubles = Tensor::from_slice(&[0.0f64]).unwrap();
    doubles
        .copy_(&Tensor::from_slice(&[1.0f64]).unwrap())
        .unwrap();
    assert_eq!(doubles.to_vec::<f64>().unwrap(), [1.0]);
}

#[test]
fn packed_copy_of_wide_elements_is_byte_exact() {
    let (schedule, workers) = if cfg!(feature = "parallel") {
        ("team2-scalar-cleanup", 2)
    } else {
        ("serial-scalar-cleanup", 1)
    };

    let runtime = forced_runtime("copy_host_cpu", schedule, workers);
    let values: Vec<u64> = (0..40_003u64)
        .map(|index| index * 0x9E37_79B9 + 1)
        .collect();
    // A team is granted when the shared executor has idle workers; concurrent tests can hold
    // them, so an ineligible grant is retried until given (the schedule runs before the assert).

    let copied = (0..200)
        .find_map(|_| {
            let outcome = runtime.enter(|| {
                let source = Tensor::from_slice(&values)?;
                let mut target = Tensor::from_slice(&vec![0u64; values.len()])?;
                target.copy_(&source)?;
                target.to_vec::<u64>()
            });
            match outcome {
                Err(error) if error.to_string().contains("ineligible") => {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    None
                }
                other => Some(other.unwrap()),
            }
        })
        .expect("the forced team is granted");

    assert_eq!(copied, values);
}

/// Seeds with both signs, both zeros, the smallest subnormal, the largest finite value and an
/// ordinary tail: a rounding, a sign flip or a flush changes a bit.
fn edge_seed(count: usize) -> Vec<f64> {
    let edges = [
        -0.0,
        5e-324,
        -5e-324,
        f64::MAX,
        -f64::MAX,
        f64::MIN_POSITIVE,
    ];
    (0..count)
        .map(|index| match edges.get(index) {
            Some(&edge) => edge,
            None if index % 2 == 0 => 0.1 * index as f64,
            None => -0.3 * index as f64,
        })
        .collect()
}

fn bits_of(tensor: &Tensor) -> Vec<u64> {
    tensor
        .to_vec::<f64>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn tracked_f64(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

#[test]
fn f64_materializer_returns_its_cotangent_bit_for_bit_to_the_source_layout() {
    let source = tracked_f64(&[1.0; 12], &[3, 4]);
    let packed = source.transpose(0, 1).unwrap().contiguous().unwrap();
    assert!(packed.layout().is_contiguous());
    assert_eq!(packed.shape(), &[4, 3]);

    let seed = edge_seed(12);
    packed
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::from_slice(&seed).unwrap().reshape(&[4, 3]).unwrap()),
            retain: false,
        })
        .unwrap();

    let grad = source.grad().expect("the source receives a gradient");
    assert_eq!(grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(grad.shape(), &[3, 4]);

    // The output element [j, i] is the source element [i, j], so the cotangent transposes back.
    let want: Vec<u64> = (0..3)
        .flat_map(|row| (0..4).map(move |column| (row, column)))
        .map(|(row, column)| seed[column * 3 + row].to_bits())
        .collect();

    assert_eq!(bits_of(&grad), want);
}

#[test]
fn f64_materializer_of_an_empty_view_publishes_an_empty_gradient() {
    let source = tracked_f64(&[], &[0, 3]);
    let packed = source.transpose(0, 1).unwrap().contiguous().unwrap();
    assert_eq!(packed.shape(), &[3, 0]);

    packed
        .backward_with(crate::BackwardOptions {
            seed: Some(
                Tensor::from_slice::<f64>(&[])
                    .unwrap()
                    .reshape(&[3, 0])
                    .unwrap(),
            ),
            retain: false,
        })
        .unwrap();

    let grad = source.grad().expect("an empty gradient is published");
    assert_eq!(grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(grad.shape(), &[0, 3]);
}

#[test]
fn f64_materializer_gradient_accumulates_over_a_retained_graph_and_ignores_the_destination() {
    let source = tracked_f64(&[2.0; 6], &[2, 3]);
    let packed = source.transpose(0, 1).unwrap().contiguous().unwrap();

    let seed = Tensor::from_slice(&edge_seed(6))
        .unwrap()
        .reshape(&[3, 2])
        .unwrap();

    for retain in [true, false] {
        packed
            .backward_with(crate::BackwardOptions {
                seed: Some(seed.clone()),
                retain,
            })
            .unwrap();
    }

    // Two backward passes add the same exact cotangent: doubling is exact, -0.0 + -0.0 is -0.0.
    let once: Vec<u64> = (0..2)
        .flat_map(|row| (0..3).map(move |column| (row, column)))
        .map(|(row, column)| (2.0 * edge_seed(6)[column * 2 + row]).to_bits())
        .collect();
    assert_eq!(bits_of(&source.grad().unwrap()), once);

    // The packed result is a fresh buffer: the source values are untouched.
    assert_eq!(source.to_vec::<f64>().unwrap(), [2.0; 6]);

    let mut target = Tensor::from_slice(&[0.0f64; 6])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    target.copy_(&source.detach()).unwrap();
    assert_eq!(target.to_vec::<f64>().unwrap(), [2.0; 6]);
}

/// Storage bit patterns that a conversion, a flush or a sign flip would change: both zeros, both
/// smallest subnormals, the smallest normal, both largest finite values, both infinities and
/// quiet NaNs with a payload and with the sign set.
const F16_EDGES: [u16; 12] = [
    0x8000, 0x0001, 0x8001, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x03ff, 0x0000,
];

/// The same kinds of pattern in the BF16 layout (eight exponent bits, seven mantissa bits).
const BF16_EDGES: [u16; 12] = [
    0x8000, 0x0001, 0x8001, 0x0080, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc1, 0x007f, 0x0000,
];

/// The storage bits of a half tensor in logical order.
trait HalfBits: Element + Copy {
    fn make(bits: u16) -> Self;
    fn bits(self) -> u16;
}

impl HalfBits for crate::F16 {
    fn make(bits: u16) -> Self {
        Self(bits)
    }

    fn bits(self) -> u16 {
        self.0
    }
}

impl HalfBits for crate::Bf16 {
    fn make(bits: u16) -> Self {
        Self(bits)
    }

    fn bits(self) -> u16 {
        self.0
    }
}

fn half_bits<T: HalfBits>(tensor: &Tensor) -> Vec<u16> {
    tensor
        .to_vec::<T>()
        .unwrap()
        .into_iter()
        .map(HalfBits::bits)
        .collect()
}

fn tracked_half<T: HalfBits>(bits: &[u16], shape: &[usize]) -> Tensor {
    let values: Vec<T> = bits.iter().map(|bits| T::make(*bits)).collect();
    Tensor::from_slice(&values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

/// A transposed tracked half source executes the half materializer: the values keep every bit
/// (a NaN payload and the signed zeros included), and the cotangent returns bit for bit to the
/// source's layout as a gradient of the source's own dtype. A retained graph accumulates the
/// exact cotangent twice; an empty view publishes an empty gradient; the public `copy_` of a
/// half tensor keeps refusing with Dtype beside the materializer.
fn half_materializer_moves_bits_and_returns_its_cotangent<T: HalfBits>(edges: [u16; 12]) {
    let source = tracked_half::<T>(&edges, &[3, 4]);
    let packed = source.transpose(0, 1).unwrap().contiguous().unwrap();
    assert!(packed.layout().is_contiguous());
    assert_eq!(packed.shape(), &[4, 3]);

    let want: Vec<u16> = (0..4)
        .flat_map(|column| (0..3).map(move |row| edges[row * 4 + column]))
        .collect();
    assert_eq!(half_bits::<T>(&packed), want);

    // Seeds are finite so that doubling them is exact: signed zeros, subnormals, the extremes.
    let finite = [
        0x8000, 0x0001, 0x8001, 0x0400, 0x3c00, 0xbc00, 0x03ff, 0x0000, 0x4000, 0xc000,
    ];

    let seed_bits: Vec<u16> = (0..12).map(|index| finite[index % finite.len()]).collect();
    let seed_values: Vec<T> = seed_bits.iter().map(|bits| T::make(*bits)).collect();
    let seed = Tensor::from_slice(&seed_values)
        .unwrap()
        .reshape(&[4, 3])
        .unwrap();

    packed
        .backward_with(crate::BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    let grad = source.grad().expect("the source receives a gradient");
    assert_eq!(grad.dtype().identity(), T::descriptor().identity());
    assert_eq!(grad.shape(), &[3, 4]);

    // The output element [j, i] is the source element [i, j], so the cotangent transposes back.
    let once: Vec<u16> = (0..3)
        .flat_map(|row| (0..4).map(move |column| (row, column)))
        .map(|(row, column)| seed_bits[column * 3 + row])
        .collect();
    assert_eq!(half_bits::<T>(&grad), once);

    packed
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let twice = half_bits::<T>(&source.grad().unwrap());
    let doubled: Vec<f32> = once
        .iter()
        .map(|bits| 2.0 * T::make(*bits).to_f32_lossless())
        .collect();
    let got: Vec<f32> = twice
        .iter()
        .map(|bits| T::make(*bits).to_f32_lossless())
        .collect();

    assert_eq!(
        got.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        doubled
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );

    // The packed result is a fresh buffer: the source values are untouched.
    assert_eq!(half_bits::<T>(&source.detach()), edges);

    let empty = tracked_half::<T>(&[], &[0, 3]);
    let packed = empty.transpose(0, 1).unwrap().contiguous().unwrap();
    assert_eq!(packed.shape(), &[3, 0]);

    packed
        .backward_with(crate::BackwardOptions {
            seed: Some(
                Tensor::from_slice::<T>(&[])
                    .unwrap()
                    .reshape(&[3, 0])
                    .unwrap(),
            ),
            retain: false,
        })
        .unwrap();

    let grad = empty.grad().expect("an empty gradient is published");
    assert_eq!(grad.dtype().identity(), T::descriptor().identity());
    assert_eq!(grad.shape(), &[0, 3]);

    let mut target = Tensor::from_slice(&[T::make(0); 12])
        .unwrap()
        .reshape(&[3, 4])
        .unwrap();
    target.copy_(&source.detach()).unwrap();
    assert_eq!(half_bits::<T>(&target), edges);
}

/// Exact binary32 value of a half storage word (every half is exact in binary32).
trait Lossless {
    fn to_f32_lossless(self) -> f32;
}

impl<T: HalfBits> Lossless for T {
    fn to_f32_lossless(self) -> f32 {
        Tensor::from_slice(&[self])
            .unwrap()
            .cast(&crate::F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
    }
}

#[test]
fn f16_materializer_moves_bits_and_returns_its_cotangent() {
    half_materializer_moves_bits_and_returns_its_cotangent::<crate::F16>(F16_EDGES);
}

#[test]
fn bf16_materializer_moves_bits_and_returns_its_cotangent() {
    half_materializer_moves_bits_and_returns_its_cotangent::<crate::Bf16>(BF16_EDGES);
}

#[test]
fn packed_copy_tiny_and_large_four_worker_schedules_keep_exact_bits() {
    use crate::ops::shared::tests::test_support::{bits, teams};

    let edges = [0u32, 0x8000_0000, 0x7fc0_0123, 0x7f80_0000, 1, 0x3f80_0000];

    for count in [1, 8, (1 << 20) + 17] {
        for (schedule, workers) in teams() {
            if count < 16_384 && workers > 1 {
                continue;
            }

            let schedule = if count < 16_384 {
                "opaque-serial"
            } else {
                schedule
            };

            let runtime = forced_runtime("copy_f32_cpu", schedule, workers);
            runtime.enter(|| {
                let expected: Vec<_> = (0..count).map(|index| edges[index % edges.len()]).collect();
                let source =
                    Tensor::from_iter(expected.iter().copied().map(f32::from_bits), &[count])
                        .unwrap();
                let mut destination = Tensor::zeros(&[count]).unwrap();
                destination.copy_(&source).unwrap();
                assert_eq!(bits(&destination), expected);
            });

            let paths = runtime.selected_paths();
            assert_eq!(paths.len(), 1);
            assert_eq!(paths[0].configuration().name(), schedule);
            assert_eq!(paths[0].workers(), workers);
        }
    }
}
