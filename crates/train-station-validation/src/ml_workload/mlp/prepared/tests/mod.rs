use super::Prepared;
use crate::contract::GraphWords;
use crate::ml_workload::tests::{inputs, mlp_for_scopes};
use crate::ml_workload::{Scope, Workload, pack_scope, words_to_bytes};

#[test]
fn prepared_mlp_resets_every_scope_and_keeps_input_bytes() {
    let mut spec = mlp_for_scopes(vec![2, 3]);
    let Workload::Mlp(mlp) = &mut spec.workload else {
        unreachable!()
    };
    mlp.skip_zero_grad = false;
    mlp.zero_gate = true;
    let inputs = inputs(&spec);
    let before: Vec<_> = inputs
        .iter()
        .map(|input| input.to_vec::<f32>().unwrap())
        .collect();
    for scope in [Scope::Update, Scope::Forward, Scope::ForwardBackward] {
        let words =
            GraphWords::decode(&words_to_bytes(&spec.to_scoped_words(scope).unwrap())).unwrap();
        let expected = pack_scope(&spec, scope, &inputs).unwrap();
        let mut prepared = Prepared::new(&inputs, &words).unwrap();
        assert!(prepared.observe().is_err());
        prepared.invoke(false).unwrap();
        assert!(prepared.observe().is_err());
        for _ in 0..2 {
            prepared.reset().unwrap();
            prepared.invoke(true).unwrap();
            assert_eq!(
                prepared.observe().unwrap().to_vec::<f32>().unwrap(),
                expected
            );
        }
    }
    for (input, expected) in inputs.iter().zip(before) {
        assert_eq!(input.to_vec::<f32>().unwrap(), expected);
    }
}
