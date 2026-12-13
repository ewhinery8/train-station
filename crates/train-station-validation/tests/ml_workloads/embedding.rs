//! Independent one-hot, repeated table-gradient counts and four-update momentum recurrence.
use std::collections::HashMap;

use train_station_validation::ml_workload::{
    EmbeddingFault, EmbeddingSpec, Group, Workload, WorkloadSpec,
};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [
        ("embedding_lookup_counts", false, false),
        ("embedding_product_counts", true, false),
        ("embedding_lookup_padding", false, true),
        ("embedding_product_padding", true, true),
    ]
    .into_iter()
    .map(|(name, one_hot_product, masked)| {
        network_row(
            name,
            Workload::Embedding(EmbeddingSpec {
                one_hot_product,
                masked,
                fault: EmbeddingFault::None,
            }),
        )
    })
    .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let Workload::Embedding(body) = spec.workload else {
        unreachable!()
    };

    let mut values = vec![
        Values::F32((0..15).map(|index| (index as f32 - 7.0) * 0.125).collect()),
        Values::F32(vec![2.0, -3.0]),
    ];

    for step in 0..spec.steps {
        let labels = if step % 2 == 0 {
            vec![0, 1, 1, 3, 0, 3]
        } else {
            vec![0, 3, 3, 1, 0, 1]
        };

        let mask = if step == 1 {
            vec![0; 6]
        } else if step == 3 {
            vec![1; 6]
        } else {
            labels.iter().map(|label| u8::from(*label != 0)).collect()
        };

        let seed = if body.masked {
            (0..18)
                .map(|index| ((index + step) as f32 % 7.0 - 3.0) * 0.25)
                .collect()
        } else {
            vec![1.0; 18]
        };

        values.extend([Values::I64(labels), Values::Bool(mask), Values::F32(seed)]);
    }

    Data {
        shapes: spec
            .input_specs()
            .into_iter()
            .map(|input| input.shape)
            .collect(),
        values,
    }
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Embedding(body) = spec.workload else {
        unreachable!()
    };
    let Values::F32(initial) = &data.values[0] else {
        unreachable!()
    };

    let mut table: Vec<_> = initial.iter().map(|value| f64::from(*value)).collect();
    let mut velocity = [0.0; 15];
    let mut pack = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let Values::I64(labels) = &data.values[2 + 3 * step] else {
            unreachable!()
        };
        let Values::Bool(mask) = &data.values[3 + 3 * step] else {
            unreachable!()
        };
        let Values::F32(seed) = &data.values[4 + 3 * step] else {
            unreachable!()
        };

        let mut one_hot = [0.0; 30];
        let mut lookup = Vec::with_capacity(18);
        let mut output = Vec::with_capacity(18);
        let mut gradient = [0.0; 15];
        let mut loss = 0.0;

        for (position, label) in labels.iter().enumerate() {
            let row = *label as usize;
            one_hot[position * 5 + row] = 1.0;
            let scale = if !body.masked || mask[position] != 0 {
                1.0
            } else {
                0.0
            };
            for column in 0..3 {
                let value = table[3 * row + column];
                let slope = scale * f64::from(seed[3 * position + column]);
                lookup.push(value);
                output.push(value * scale);
                loss += value * slope;
                gradient[3 * row + column] += slope;
            }
        }

        pack.extend([loss, 1.0, 0.0]);
        pack.extend(gradient);
        pack.extend([0.0; 2]);
        pack.extend(one_hot);
        pack.extend(&lookup);
        pack.extend(lookup);
        pack.extend(output);

        for index in 0..15 {
            velocity[index] = 0.5 * velocity[index] + gradient[index];
            table[index] -= 0.03125 * velocity[index];
        }

        pack.extend(&table);
        pack.extend([2.0, -3.0]);
        pack.extend(velocity);
        pack.extend([0.0; 2]);
    }

    assert_eq!(pack.len(), spec.pack_len());
    pack
}

pub(super) fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    packs: &HashMap<&'static str, Vec<f32>>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared {
        let Workload::Embedding(body) = item.row.spec.workload else {
            continue;
        };

        let expected = independent(&item.row.spec, &item.data);
        let verdict = judge(
            &item.layout,
            Packs {
                candidate: &packs[item.row.name],
                reference: &item.reference,
                shadow: &expected,
            },
            A_PRIORI_C,
        );

        // Dyadic inputs, integer counts and four short dyadic updates are exactly representable.
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        if verdict.candidate_failures() != 0
            || verdict.reference_failures() != 0
            || packs[item.row.name] != exact
            || item.reference != exact
        {
            failures.push(format!(
                "{} independent exact trajectory failed",
                item.row.name
            ));
        }

        println!(
            "independent {} cells={} exact counts/one-hot/trajectory candidate={} native={}",
            item.row.name,
            verdict.cells.len(),
            packs[item.row.name] == exact,
            item.reference == exact
        );

        for fault in [
            EmbeddingFault::OmitMask,
            EmbeddingFault::NormalizeFrequency,
            EmbeddingFault::ShiftOneHot,
        ] {
            if fault == EmbeddingFault::OmitMask && !body.masked {
                continue;
            }

            let mut spec = item.row.spec.clone();
            let Workload::Embedding(body) = &mut spec.workload else {
                unreachable!()
            };
            body.fault = fault;

            let changed = values32(
                execute(
                    &mut harness.reference,
                    "embedding_fault",
                    (&spec, &item.data),
                ),
                spec.pack_len(),
            );

            let ratios = named_ratios(
                (&item.layout, &packs[item.row.name]),
                (&spec.layout(), &changed),
                (&expected, A_PRIORI_C),
            );

            let group = if fault == EmbeddingFault::ShiftOneHot {
                Group::Flags
            } else {
                Group::Gradient
            };

            let worst = ratios
                .iter()
                .filter(|((_, actual), _)| *actual == group)
                .map(|(_, value)| *value)
                .fold(0.0, f64::max);

            println!(
                "embedding plant {} {fault:?} worst={worst:.1} B",
                item.row.name
            );

            if worst <= 1.0 {
                failures.push(format!("{} {fault:?} escaped", item.row.name));
            }
        }
    }

    failures
}

#[test]
fn independent_embedding_checker_rejects_counts_mask_one_hot_and_state_faults() {
    for row in rows() {
        let data = data(&row.spec);
        assert!(matches!(&data.values[2], Values::I64(labels) if labels == &[0, 1, 1, 3, 0, 3]));
        assert_eq!(data.inputs()[2].dtype, "i64");
        assert_eq!(
            data.inputs()[2].bytes,
            [0i64, 1, 1, 3, 0, 3]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>()
        );

        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        let layout = row.spec.layout();
        let mut offset = 0;
        for segment in &layout {
            let mut bad = exact.clone();
            bad[offset] += 8.0;
            assert!(
                judge(
                    &layout,
                    Packs {
                        candidate: &bad,
                        reference: &exact,
                        shadow: &expected
                    },
                    A_PRIORI_C
                )
                .candidate_failures()
                    > 0
            );

            if segment.step == 0
                && segment.group == Group::Gradient
                && segment.name == "table"
                && matches!(row.spec.workload, Workload::Embedding(body) if !body.masked)
            {
                assert_eq!(
                    &exact[offset..offset + 15],
                    &[
                        2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0
                    ]
                );
            }

            offset += segment.len;
        }
    }
}
