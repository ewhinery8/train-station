use super::evaluate;
use crate::contract::CrossEntropyWords;
use crate::correctness::dtype_half::encode;
use crate::correctness::oracle::WideOperand;

#[test]
fn smoothing_count_boundary_enclosure_keeps_native_loss_vjp_and_fault_rejection() {
    for (brain, rows, seed, loss, gradients) in [
        (true, 257, -0.5, 0x3f32u16, [0x3a60u16, 0xba61]),
        (false, 2049, -2.0078125, 0x3990u16, [0x0f07u16, 0x8f06]),
    ] {
        let operands = [
            WideOperand {
                shape: vec![rows, 2],
                values: vec![0.0; rows * 2],
                wide: false,
            },
            WideOperand {
                shape: vec![rows],
                values: vec![0.0; rows],
                wide: false,
            },
        ];
        let attributes = CrossEntropyWords([1, (-100i64) as u64, 0.125f64.to_bits()]).encode();
        let evaluation = evaluate(&operands, (&attributes, Some(&[seed])), brain).unwrap();
        let mut bytes: Vec<_> = (0..rows)
            .flat_map(|_| gradients.into_iter().flat_map(u16::to_le_bytes))
            .collect();

        assert!(evaluation.accepts_half(&loss.to_le_bytes(), None, brain));
        assert!(evaluation.accepts_half(&bytes, Some(0), brain));
        assert!(!evaluation.accepts_half(&encode(100.0, brain).to_le_bytes(), None, brain));

        bytes[..2].copy_from_slice(&encode(100.0, brain).to_le_bytes());
        assert!(!evaluation.accepts_half(&bytes, Some(0), brain));
    }
}
