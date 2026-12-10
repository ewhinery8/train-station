//! Observations of immutable workers, not a replacement for the mathematical gate.

use std::io::Write;
use std::path::Path;

use super::{Point, class_points, directed_points, point_fixture};
use crate::correctness::oracle::{SignedZeroRule, evaluate_vjp, ulp_distance};
use crate::worker::{BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker};
use crate::worker::{RunKind, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings};

fn values(tensor: &EncodedTensor) -> Vec<f32> {
    tensor
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn observe(worker: &mut IsolatedWorker, body: (&[Point], Option<f32>, bool)) -> Vec<Vec<f32>> {
    let (points, attribute, offset) = body;
    let fixture = point_fixture(points, (attribute.is_some(), offset)).unwrap();
    let attributes = attribute.map_or_else(Vec::new, |value| value.to_le_bytes().to_vec());

    let operation = if attribute.is_some() {
        "pow_scalar"
    } else {
        "pow"
    };

    let seed = EncodedTensor::new(
        vec![points.len() as u64],
        points
            .iter()
            .flat_map(|point| point.seed.to_le_bytes())
            .collect(),
    );
    let request = CaseRequest::new(
        "directed-vjp-observation",
        (operation, "1.0.0"),
        (attributes, fixture.encode().unwrap()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(seed);
    let WorkerOutcome::Checked { outputs, grads, .. } = worker.execute(&request).unwrap() else {
        panic!("expected checked directed VJP outputs");
    };

    assert_eq!(outputs[0].shape(), &[17]);
    assert_eq!(grads.len(), if attribute.is_some() { 1 } else { 2 });
    grads
        .iter()
        .map(|slot| {
            let GradSlot::Defined(tensor) = slot else {
                panic!("missing directed gradient")
            };
            let values = values(tensor);
            if offset && values.len() == points.len() + 1 {
                // Candidate storage-leaf gradient projects through the literal slice(1,18).
                // Native tracked logical leaves have 17 elements; physical layouts differ.
                assert_eq!(values[0], 0.0, "unused backing element received a gradient");
                values[1..].to_vec()
            } else {
                assert_eq!(values.len(), points.len());
                values
            }
        })
        .collect()
}

fn references(points: &[Point], attribute: Option<f32>) -> Vec<Vec<f64>> {
    let bases: Vec<f32> = points.iter().map(|point| point.base).collect();
    let exponents: Vec<f32> = points.iter().map(|point| point.exponent).collect();
    let seeds: Vec<f32> = points.iter().map(|point| point.seed).collect();
    if let Some(attribute) = attribute {
        evaluate_vjp(
            "pow_scalar",
            &[bases],
            &[vec![17]],
            &seeds,
            &attribute.to_le_bytes(),
        )
        .unwrap()
    } else {
        evaluate_vjp(
            "pow",
            &[bases, exponents],
            &[vec![17], vec![17]],
            &seeds,
            &[],
        )
        .unwrap()
    }
}

fn record(
    file: &mut impl Write,
    identity: (&str, Option<f32>, bool),
    data: (&[Point], &[Vec<f32>], &[Vec<f64>]),
) -> (usize, usize) {
    let (label, attribute, offset) = identity;
    let (points, got, oracle) = data;
    let mut smooth_fail = 0;
    let mut classes = 0;
    for (derivative, (actual, expected)) in got.iter().zip(oracle).enumerate() {
        for (point, (&actual, &ideal)) in points.iter().zip(actual.iter().zip(expected)) {
            let rounded_sub = f64::from(point.seed)
                * f64::from(point.exponent)
                * f64::from(point.base).powf(f64::from(point.exponent - 1.0));
            let distance = ulp_distance(actual, ideal as f32, SignedZeroRule::Ignore);

            let smooth = point.seed.is_finite()
                && point.seed != 0.0
                && ideal.is_finite()
                && (ideal as f32).is_finite()
                && ideal != 0.0;
            if smooth && !distance.is_some_and(|distance| distance <= 2) {
                smooth_fail += 1;
            }

            if !smooth {
                classes += 1;
            }

            writeln!(file,
                "{label} scalar={} offset={offset} derivative={derivative} x={:08x} e={:08x} g={:08x} actual={:08x} ideal_f64={ideal:e} ideal_rounded={:08x} ideal_ulp={distance:?} separately_rounded_f32_subtraction_diagnostic={:08x} smooth={smooth}",
                attribute.is_some(), point.base.to_bits(), point.exponent.to_bits(),
                point.seed.to_bits(), actual.to_bits(), (ideal as f32).to_bits(),
                (rounded_sub as f32).to_bits()).unwrap();
        }
    }
    (smooth_fail, classes)
}

fn probe(worker: &mut IsolatedWorker, label: &str, file: &mut impl Write) -> (usize, usize) {
    let points = directed_points();
    let mut total = (0, 0);
    for chunk in points.chunks(17) {
        let lanes: Vec<Point> = chunk.iter().copied().cycle().take(17).collect();
        for offset in [false, true] {
            let got = observe(worker, (&lanes, None, offset));
            let oracle = references(&lanes, None);
            let counts = record(file, (label, None, offset), (&lanes, &got, &oracle));
            total.0 += counts.0;
            total.1 += counts.1;
        }
    }

    let mut attributes: Vec<u32> = points
        .iter()
        .map(|point| point.exponent.to_bits())
        .collect();
    attributes.sort_unstable();
    attributes.dedup();

    for bits in attributes {
        let matching: Vec<Point> = points
            .iter()
            .filter(|point| point.exponent.to_bits() == bits)
            .copied()
            .collect();
        let lanes: Vec<Point> = matching.into_iter().cycle().take(17).collect();
        for offset in [false, true] {
            let attr = Some(f32::from_bits(bits));
            let got = observe(worker, (&lanes, attr, offset));
            let oracle = references(&lanes, attr);
            let counts = record(file, (label, attr, offset), (&lanes, &got, &oracle));
            total.0 += counts.0;
            total.1 += counts.1;
        }
    }

    let classes: Vec<Point> = class_points().into_iter().cycle().take(17).collect();
    for attribute in [None, Some(-149.0)] {
        for offset in [false, true] {
            let got = observe(worker, (&classes, attribute, offset));
            let oracle = references(&classes, attribute);
            let counts = record(file, (label, attribute, offset), (&classes, &got, &oracle));
            total.0 += counts.0;
            total.1 += counts.1;
        }
    }

    total
}

#[test]
#[ignore = "requires historical Pow worker snapshots in target/validation-focused-pow-remainder"]
fn directed_vjp_old_current_native_observations() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/validation-focused-pow-remainder");
    let destination = root.join("pow/pow-vjp-directed-worker-observations.txt");
    let mut file = std::fs::File::create(destination).unwrap();
    for (label, directory, role) in [
        (
            "old-pow1.6-scalar1.11",
            root.join("remainder/alignment-after-binaries"),
            WorkerRole::Candidate,
        ),
        (
            "current-pow1.8-scalar1.13",
            root.join("pow/f64-product-staged-binaries"),
            WorkerRole::Candidate,
        ),
        (
            "native-reference",
            root.join("pow/f64-product-staged-binaries"),
            WorkerRole::Reference,
        ),
    ] {
        let filename = if role == WorkerRole::Candidate {
            "train-station-candidate"
        } else {
            "train-station-reference"
        };
        let config =
            WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap();
        let mut worker =
            IsolatedWorker::spawn(&directory.join(filename).canonicalize().unwrap(), config)
                .unwrap();
        worker.handshake(role).unwrap();
        let counts = probe(&mut worker, label, &mut file);
        writeln!(std::io::stderr(), "directed {label}: mathematical_smooth_failures={} separate_class_observations={} (diagnostic only, not acceptance)", counts.0, counts.1).unwrap();
        worker.shutdown().unwrap();
    }
}

fn contract_points() -> Vec<Point> {
    let mut points = Vec::new();
    let center = 0.15f32.to_bits();
    for bits in [center - 1, center, center + 1] {
        for seed in [1.0, 0.25, -0.25, 2.0, -2.0, 4.0, -4.0] {
            points.push(Point {
                base: f32::from_bits(1),
                exponent: f32::from_bits(bits),
                seed,
            });
        }
    }

    for exponent in [-149.0f32, -150.0, -160.0, -277.0] {
        for bits in [
            exponent.to_bits() - 1,
            exponent.to_bits(),
            exponent.to_bits() + 1,
        ] {
            for seed in [
                f32::MAX,
                -f32::MAX,
                f32::from_bits(0x7180_0000),
                -f32::from_bits(0x7180_0000),
            ] {
                points.push(Point {
                    base: 2.0,
                    exponent: f32::from_bits(bits),
                    seed,
                });
            }
        }
    }

    for center in [0x4b80_0000u32, 0x4c00_0000] {
        for bits in [center - 1, center, center + 1] {
            for base in [-1.0, 1.0] {
                for seed in [1.0, 0.25, -0.25, 2.0, -2.0] {
                    points.push(Point {
                        base,
                        exponent: f32::from_bits(bits),
                        seed,
                    });
                }
            }
        }
    }

    for seed in [0.25, -0.25] {
        points.push(Point {
            base: -2.0,
            exponent: f32::from_bits(0x4b80_0000),
            seed,
        });
    }

    assert_eq!(points.len(), 131);
    points
}

fn contract_probe(worker: &mut IsolatedWorker, label: &str, file: &mut impl Write) {
    let points = contract_points();
    for chunk in points.chunks(17) {
        let lanes: Vec<Point> = chunk.iter().copied().cycle().take(17).collect();
        for offset in [false, true] {
            let got = observe(worker, (&lanes, None, offset));
            let oracle = references(&lanes, None);
            record(file, (label, None, offset), (&lanes, &got, &oracle));
        }
    }

    let mut attributes: Vec<u32> = points
        .iter()
        .map(|point| point.exponent.to_bits())
        .collect();
    attributes.sort_unstable();
    attributes.dedup();

    for bits in attributes {
        let matching: Vec<Point> = points
            .iter()
            .filter(|point| point.exponent.to_bits() == bits)
            .copied()
            .collect();
        let lanes: Vec<Point> = matching.into_iter().cycle().take(17).collect();
        for offset in [false, true] {
            let attribute = Some(f32::from_bits(bits));
            let got = observe(worker, (&lanes, attribute, offset));
            let oracle = references(&lanes, attribute);
            record(file, (label, attribute, offset), (&lanes, &got, &oracle));
        }
    }
}

#[test]
#[ignore = "requires historical Pow worker snapshots in target/validation-focused-pow-remainder"]
fn directed_vjp_contract_conflict_observations() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/validation-focused-pow-remainder");
    let mut file =
        std::fs::File::create(root.join("pow/pow-vjp-contract-worker-observations.txt")).unwrap();
    for (label, directory, role) in [
        (
            "old-pow1.6-scalar1.11",
            root.join("remainder/alignment-after-binaries"),
            WorkerRole::Candidate,
        ),
        (
            "current-pow1.8-scalar1.13",
            root.join("pow/f64-product-staged-binaries"),
            WorkerRole::Candidate,
        ),
        (
            "native-reference-shim733",
            root.join("pow/f64-product-staged-binaries"),
            WorkerRole::Reference,
        ),
    ] {
        let filename = if role == WorkerRole::Candidate {
            "train-station-candidate"
        } else {
            "train-station-reference"
        };
        let config =
            WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap();
        let mut worker =
            IsolatedWorker::spawn(&directory.join(filename).canonicalize().unwrap(), config)
                .unwrap();
        worker.handshake(role).unwrap();
        contract_probe(&mut worker, label, &mut file);
        file.flush().unwrap();
        writeln!(
            std::io::stderr(),
            "contract probe collected {label}; diagnostic only, no policy or math changes"
        )
        .unwrap();
        worker.shutdown().unwrap();
    }
}
