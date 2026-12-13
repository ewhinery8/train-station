//! Small typed update trajectories shared by correctness and all-role protocol smoke tests.

use train_station::runtime::CpuThreading;
use train_station_examples::layers::pooling::AverageDivisor;

use super::super::{ElementType, KlReduction, LossReduction, MaskKind, NormInput, RegressionLoss};
use crate::contract::GraphWords;
use crate::worker::stages::{Stage, StageSet};
use crate::worker::{CaseRequest, ProtocolLimits, RunKind, TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(crate) fn smoke_requests() -> Vec<CaseRequest> {
    let specs = [
        crate::ml_workload::tests::class_loss_for_scopes(),
        crate::ml_workload::tests::cnn(AverageDivisor::ExcludePad),
        crate::ml_workload::tests::norm(NormInput::Flat { features: 2 }, false),
        crate::ml_workload::tests::transformer(MaskKind::Explicit, false, true),
        crate::ml_workload::tests::regression_tests::spec(
            RegressionLoss::Huber,
            LossReduction::None,
        ),
        crate::ml_workload::tests::bce_tests::spec(LossReduction::None),
        crate::ml_workload::tests::kl_tests::spec(KlReduction::None),
        crate::ml_workload::tests::embedding_tests::embedding_spec(true),
        crate::ml_workload::tests::group_norm_tests::spec(2, 2),
        crate::ml_workload::tests::rnn_tests::spec(true),
        crate::ml_workload::tests::gru_tests::spec(true),
        crate::ml_workload::tests::lstm_tests::spec(true),
    ];
    specs
        .into_iter()
        .enumerate()
        .map(|(kind, spec)| {
            let mut bases = Vec::new();
            let mut tensors = Vec::new();

            for (ordinal, input) in spec.input_specs().into_iter().enumerate() {
                let id = format!("workload-{kind}-{ordinal}");
                let count = input.shape.iter().product::<usize>();

                let (dtype, width, bytes) = match input.element {
                    ElementType::F32 => (
                        "f32",
                        4isize,
                        (0..count)
                            .flat_map(|index| {
                                (0.125 + ((index + ordinal) % 5) as f32 * 0.0625).to_le_bytes()
                            })
                            .collect(),
                    ),
                    ElementType::I64 => (
                        "i64",
                        8isize,
                        (0..count)
                            .flat_map(|index| (index as i64 % 3).to_le_bytes())
                            .collect(),
                    ),
                    ElementType::Bool => (
                        "bool",
                        1isize,
                        (0..count).map(|index| u8::from(index % 3 != 2)).collect(),
                    ),
                };

                let mut strides = vec![width; input.shape.len()];
                for axis in (1..strides.len()).rev() {
                    strides[axis - 1] = strides[axis] * input.shape[axis] as isize;
                }

                bases.push(StorageBase::typed(&id, dtype, (input.shape.clone(), bytes)));
                tensors.push(FixtureTensor::new(
                    &id,
                    TensorLayout {
                        shape: input.shape,
                        byte_strides: strides,
                        byte_offset: 0,
                    },
                    TensorIdentity {
                        base_id: id.clone(),
                        leaf_id: None,
                        view_recipe: ViewRecipe::Identity,
                    },
                ));
            }

            let attributes = super::super::words_to_bytes(&spec.to_words().unwrap());
            let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1).with_tracking(0);

            let stages = StageSet::new(
                CpuThreading::CallerOnly,
                vec![Stage::new(
                    attributes.clone(),
                    Fixture::new(bases, tensors),
                    None,
                )],
            );

            CaseRequest::new(
                format!("prepared-workload-kind{}", kind + 2),
                ("graph_probe", "1.0.0"),
                (
                    attributes,
                    stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
                ),
            )
            .with_timing(ticket)
            .with_run_kind(RunKind::DispatchProof)
        })
        .collect()
}

#[test]
fn prepared_non_mlp_workloads_reset_complete_and_match_ordinary_trajectories() {
    for request in smoke_requests() {
        let stages = StageSet::decode(
            request.fixture(),
            request.timing().unwrap(),
            ProtocolLimits::DEFAULT,
        )
        .unwrap();

        let stage = &stages.stages()[0];
        let inputs = stage.inputs().import().unwrap();
        let words = GraphWords::decode(stage.attributes()).unwrap();
        let expected = super::super::apply(&words, &inputs)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        let mut prepared = super::super::PreparedWorkload::new(&inputs, &words).unwrap();
        assert!(prepared.observe().is_err());
        prepared.invoke(false).unwrap();
        assert!(prepared.observe().is_err());
        assert!(prepared.invoke(false).is_err());

        for _ in 0..2 {
            prepared.reset().unwrap();
            prepared.invoke(true).unwrap();
            assert_eq!(
                prepared.observe().unwrap().to_vec::<f32>().unwrap(),
                expected,
                "{}",
                request.case_id()
            );
        }

        let repeated_inputs = stage.inputs().import().unwrap();
        for (original, repeated) in inputs.iter().zip(repeated_inputs) {
            if original.dtype().identity() == train_station::F32_DTYPE.identity() {
                assert_eq!(
                    original.to_vec::<f32>().unwrap(),
                    repeated.to_vec::<f32>().unwrap()
                );
            }
        }
    }
}
