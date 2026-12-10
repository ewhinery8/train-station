//! Two unequal microbatches weighted `rows / total` must equal one concatenated batch, which
//! the unweighted mean of means would not.
use std::collections::HashMap;

use train_station_validation::ml_workload::Workload;

use super::budget::named_ratios;
use super::rows::Kind;
use super::{Harness, Prepared, execute, values32};

pub fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    state: (&HashMap<Kind, f64>, &HashMap<&'static str, Vec<f32>>),
) -> Vec<String> {
    let (factors, packs) = state;
    let Some(base) = prepared
        .iter()
        .find(|item| item.row.name == "mlp_accumulate_unequal")
    else {
        return Vec::new();
    };
    let Workload::Mlp(mlp) = &base.row.spec.workload else {
        unreachable!()
    };
    let mut full = base.row.spec.clone();
    let Workload::Mlp(full_mlp) = &mut full.workload else {
        unreachable!()
    };
    full_mlp.batches = vec![mlp.batches.iter().sum()];
    let parameters = mlp.parameter_shapes().len();
    let per_step = 2 * mlp.batches.len();
    let merged = base.data.concatenated(parameters, (per_step, full.steps));
    let length = full.pack_len();
    let reference = values32(
        execute(&mut harness.reference, "mlp_full_batch", (&full, &merged)),
        length,
    );
    let ratios = named_ratios(
        (&base.layout, &packs["mlp_accumulate_unequal"]),
        (&full.layout(), &reference),
        (&base.shadow, factors[&Kind::Mlp]),
    );
    let worst = ratios.values().copied().fold(0.0, f64::max);
    println!(
        "accumulation == full batch: {} cells, worst {worst:.3} B (limit 2)",
        ratios.len()
    );
    if worst > 2.0 {
        vec![format!(
            "accumulation differs from the full batch by {worst:.3} B"
        )]
    } else {
        Vec::new()
    }
}
