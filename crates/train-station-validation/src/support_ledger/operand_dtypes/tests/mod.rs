use crate::contract::{
    LayerNormValidation, RmsNormValidation, ScatterAddValidation, ScatterValidation,
    ValidationOperation,
};
use crate::support_ledger::OperationFact;
use crate::{Fixture, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

use super::{
    CatalogFacts, CheckKind, LedgerRow, Mode, NormalizationWords, OPERATIONS, ObligationKind,
    Operands, ReferenceNote, Requirement, SeedCase, require_coverage_with, requirements,
};

fn fixture(dtypes: &[&str], leaves: &[bool], counts: [usize; 3]) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (slot, (&dtype, &tracked)) in dtypes.iter().zip(leaves).enumerate() {
        let name = format!("operand_{slot}");
        let count = counts[slot];
        let width = crate::fixture::width_of_name(dtype);
        let bytes = if dtype == "i32" && slot == 1 {
            (0..count)
                .flat_map(|index| (index as i32).to_le_bytes())
                .collect()
        } else {
            vec![0; count * width]
        };
        bases.push(StorageBase::typed(&name, dtype, (vec![count], bytes)));
        tensors.push(crate::FixtureTensor::new(
            &name,
            TensorLayout {
                shape: vec![count],
                byte_strides: vec![width as isize],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: tracked.then(|| format!("{name}_leaf")),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    // Operand order comes from the logical tensor list.
    bases.reverse();
    Fixture::new(bases, tensors)
}

fn sample(need: Requirement) -> (LedgerRow, SeedCase) {
    let operation = need.operation;
    let (contract, path) = match operation {
        "layer_norm" => (LayerNormValidation::contract(), "layer_norm_cpu"),
        "rms_norm" => (RmsNormValidation::contract(), "rms_norm_cpu"),
        "scatter" => (ScatterValidation::contract(), "scatter_cpu"),
        "scatter_add" => (ScatterAddValidation::contract(), "scatter_add_cpu"),
        _ => unreachable!("test operation"),
    };
    let (dtypes, flags): (&[&str], _) = match need.operands {
        Operands::Weight => (&[need.dtype, "f32"], 1),
        Operands::Bias => (&[need.dtype, "f32"], 2),
        Operands::WeightAndBias => (&[need.dtype, "f32", "f32"], 3),
        Operands::Scatter => (&[need.dtype, "i32", need.dtype], 0),
    };
    let attributes = if need.operands == Operands::Scatter {
        0i64.to_le_bytes().to_vec()
    } else {
        NormalizationWords([1, flags, 1e-5f64.to_bits()]).encode()
    };
    let gradient = need.mode == Mode::Vjp;
    let leaves = dtypes
        .iter()
        .map(|&dtype| gradient && dtype != "i32")
        .collect::<Vec<_>>();
    let (order, checks): (_, &'static [CheckKind]) = if gradient {
        (1, &[CheckKind::Vjp])
    } else {
        (0, &[CheckKind::ForwardValues])
    };
    let scenario = format!("mixed_{:?}_{}", need.operands, need.dtype);
    let row = LedgerRow::new_typed(
        (operation, order, path, &scenario, need.dtype),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, checks),
    );
    let case = SeedCase {
        case_id: format!("{operation}-{scenario}-{order}"),
        family: operation.into(),
        path: path.into(),
        contract,
        fixture: fixture(dtypes, &leaves, [3; 3]),
        attributes,
        scenario,
        obligation_ids: vec![row.id().into()],
        derivative_order: order,
        expected_error: false,
        expected_error_kind: None,
        seed: gradient.then(|| vec![1.0, -2.0, 3.0]),
        seed_wide: None,
        force_path: None,
        checks: checks.to_vec(),
        equivalence: "direct",
        gap: false,
    };

    (row, case)
}

fn matches(need: Requirement, row: &LedgerRow, case: &SeedCase) -> bool {
    need.matches(case, || std::slice::from_ref(row))
}

fn catalog() -> Vec<OperationFact> {
    OPERATIONS
        .iter()
        .map(|operation| OperationFact {
            name: (*operation).into(),
            version: "1.0.0".into(),
            derivative_rule: true,
            derivative_edges: true,
            dtypes: None,
            devices: None,
            kernels: 1,
        })
        .collect()
}

#[test]
fn native_domains_require_56_positive_witnesses() {
    for (operation, forward, vjp) in [
        ("layer_norm", 6, 4),
        ("rms_norm", 2, 2),
        ("scatter", 15, 6),
        ("scatter_add", 15, 6),
    ] {
        let required: Vec<_> = requirements(operation).collect();
        assert_eq!(
            required
                .iter()
                .filter(|need| need.mode == Mode::Forward)
                .count(),
            forward
        );
        assert_eq!(
            required
                .iter()
                .filter(|need| need.mode == Mode::Vjp)
                .count(),
            vjp
        );

        for need in required {
            assert!(!matches!(need.dtype, "i128" | "u128"));
            assert!(need.operands != Operands::Bias || need.mode == Mode::Forward);
        }
    }
}

#[test]
fn absence_blocks_even_without_catalog_declarations_or_ledger_rows() {
    let facts = CatalogFacts::new(Vec::new(), Vec::new(), Vec::new());
    let error = require_coverage_with(
        || panic!("no candidate witnesses"),
        &facts,
        |_| panic!("unregistered operation"),
    )
    .unwrap_err();
    for operation in OPERATIONS {
        assert!(
            error
                .message()
                .contains(&format!("{operation} cpu: operation is not registered"))
        );
    }

    let facts = CatalogFacts::new(catalog(), Vec::new(), Vec::new());
    let error = require_coverage_with(
        || panic!("no candidate witnesses"),
        &facts,
        |_| Ok(Vec::new()),
    )
    .unwrap_err();
    assert_eq!(error.message().lines().count(), 57);
    assert!(
        error
            .message()
            .contains("layer_norm cpu vjp (input=f16, weight=f32, bias=absent)")
    );
    assert!(
        error
            .message()
            .contains("scatter_add cpu forward (target=u64, index=i32, source=u64)")
    );
}

#[test]
fn genuine_fixtures_satisfy_the_gate_and_missing_derivative_registration_blocks() {
    let (rows, cases): (Vec<_>, Vec<_>) = OPERATIONS
        .iter()
        .flat_map(|operation| requirements(operation).map(sample))
        .unzip();
    let generate = |operation: &str| {
        Ok(cases
            .iter()
            .filter(|case| case.family == operation)
            .cloned()
            .collect())
    };

    let facts = CatalogFacts::new(catalog(), Vec::new(), Vec::new());
    require_coverage_with(|| &rows, &facts, generate).unwrap();

    for (has_rule, has_edges) in [(false, false), (true, false)] {
        let mut operations = catalog();
        let scatter = operations
            .iter_mut()
            .find(|fact| fact.name == "scatter")
            .unwrap();
        scatter.derivative_rule = has_rule;
        scatter.derivative_edges = has_edges;
        let facts = CatalogFacts::new(operations, Vec::new(), Vec::new());

        let error = require_coverage_with(|| &rows, &facts, generate).unwrap_err();
        assert_eq!(error.message().lines().count(), 7);
        assert!(error.message().contains("scatter cpu vjp (target=c128, index=i32, source=c128): candidate has no derivative registration or edges"));
    }

    let one_missing = &rows[1..];
    let error = require_coverage_with(|| one_missing, &facts, generate).unwrap_err();
    assert_eq!(error.message().lines().count(), 2);
    assert!(
        error
            .message()
            .contains("layer_norm cpu forward (input=f16, weight=f32, bias=absent)")
    );
}

#[test]
fn normalization_requires_the_affine_kind_dtype_and_gradient_demand() {
    let operation = "layer_norm";
    let need = Requirement {
        operation,
        dtype: "bf16",
        operands: Operands::Weight,
        mode: Mode::Vjp,
    };
    let (row, case) = sample(need);
    assert!(matches(need, &row, &case));

    let mut bias_only = case.clone();
    bias_only.attributes = NormalizationWords([1, 2, 1e-5f64.to_bits()]).encode();
    assert!(!matches(need, &row, &bias_only));

    let mut same_dtype_weight = case.clone();
    same_dtype_weight.fixture = fixture(&["bf16", "bf16"], &[true, true], [3; 3]);
    assert!(!matches(need, &row, &same_dtype_weight));

    let mut detached_alias = case.clone();
    let mut tensors = detached_alias.fixture.tensors().to_vec();
    let weight = &tensors[1];
    tensors[1] = crate::FixtureTensor::new(
        weight.name(),
        TensorLayout {
            shape: weight.shape().to_vec(),
            byte_strides: weight.byte_strides().to_vec(),
            byte_offset: weight.byte_offset(),
        },
        TensorIdentity {
            base_id: weight.base_id().into(),
            leaf_id: weight.leaf_id().map(str::to_string),
            view_recipe: ViewRecipe::DetachAlias,
        },
    );
    detached_alias.fixture = Fixture::new(detached_alias.fixture.bases().to_vec(), tensors);
    assert!(!matches(need, &row, &detached_alias));

    let mut detached_weight = case;
    detached_weight.fixture = fixture(&["bf16", "f32"], &[true, false], [3; 3]);
    assert!(!matches(need, &row, &detached_weight));
}

#[test]
fn scatter_requires_i32_indices_equal_value_types_and_a_matching_check() {
    let operation = "scatter_add";
    let need = Requirement {
        operation,
        dtype: "c64",
        operands: Operands::Scatter,
        mode: Mode::Vjp,
    };
    let (row, case) = sample(need);
    assert!(matches(need, &row, &case));

    for (dtypes, counts) in [
        (["c64", "i64", "c64"], [3; 3]),
        (["c64", "i32", "c128"], [3; 3]),
        (["c64", "i32", "c64"], [3, 0, 0]),
        (["c64", "i32", "c64"], [3, 2, 3]),
    ] {
        let mut wrong = case.clone();
        wrong.fixture = fixture(&dtypes, &[true, false, true], counts);
        assert!(!matches(need, &row, &wrong));
    }

    let mut forward_only = case.clone();
    forward_only.derivative_order = 0;
    assert!(!matches(need, &row, &forward_only));

    let mut unchecked = case.clone();
    unchecked.checks = vec![CheckKind::ForwardValues];
    assert!(!matches(need, &row, &unchecked));

    let mut unowned = case.clone();
    unowned.obligation_ids[0].push_str("/different-id");
    assert!(!matches(need, &row, &unowned));

    let mut no_output = case.clone();
    no_output.fixture = no_output.fixture.with_output_ordinals(Vec::new());
    assert!(!matches(need, &row, &no_output));

    let gap = LedgerRow::new_typed(
        (operation, 1, row.path(), row.scenario(), row.dtype()),
        ObligationKind::ReferenceGap,
        (ReferenceNote::Unavailable, row.checks()),
    );
    assert_eq!(gap.id(), row.id());
    assert!(!matches(need, &gap, &case));

    let mut refused = case;
    refused.expected_error = true;
    assert!(!matches(need, &row, &refused));
}
