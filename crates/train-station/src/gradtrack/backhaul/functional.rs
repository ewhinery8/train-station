//! Functional mode of the existing reverse pass: invocation-local results, no slot writes.
use std::collections::{HashMap, HashSet, VecDeque};

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::backhaul::{AirBrake, Backhaul, check_leaf, ptr_key};
use crate::gradtrack::graph::{TrackParent, TrackRef};
use crate::gradtrack::sparse::Contribution;
use crate::gradtrack::{
    GradientOptions, HigherOrderVjp, InputGradient, RequestedInputs, RequestedVjp, SavedOrigin,
};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Identity {
    Leaf(u64, u64),
    Node(usize, usize),
}

fn identity(track: &TrackRef) -> Identity {
    match track {
        TrackRef::Leaf { slot, generation } => Identity::Leaf(slot.leaf_id().raw(), *generation),
        TrackRef::Node { node, ordinal } => Identity::Node(ptr_key(&**node), *ordinal),
    }
}

fn parent_identity(edge: &crate::gradtrack::graph::Coupler) -> Identity {
    match edge.parent() {
        TrackParent::Leaf(slot) => Identity::Leaf(slot.leaf_id().raw(), edge.generation()),
        TrackParent::Node { node, ordinal } => Identity::Node(ptr_key(&**node), *ordinal),
    }
}

pub(super) struct Functional {
    create_graph: bool,
    needed: HashSet<Identity>,
    results: HashMap<Identity, Option<Tensor>>,
}

pub(crate) fn gradients(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    options: GradientOptions,
) -> Result<Vec<Option<Tensor>>, TensorError> {
    let Some(output) = outputs.first() else {
        return Err(TensorError::gradient(
            "gradients requires at least one output",
        ));
    };
    let runtime = Runtime::clone(output.value().runtime());

    runtime.enter(|| {
        let _brake = AirBrake::engage(&runtime)?;
        let _mode = if options.create_graph {
            crate::enable_grad()
        } else {
            crate::no_grad()
        };

        validate_owners(&runtime, outputs, inputs)?;
        if runtime.catalog().gradient_support() == crate::GradientSupport::None {
            return Err(TensorError::gradient(
                "restricted catalog does not support gradients",
            ));
        }

        let seeds = seeds(outputs, &options)?;
        let roots: Vec<_> = outputs
            .iter()
            .map(|output| {
                output
                    .track()
                    .ok_or_else(|| TensorError::gradient("functional output is untracked"))
            })
            .collect::<Result<_, _>>()?;

        let mut pass = Backhaul::discover(&roots, true, true)?;
        pass.functional = Some(Box::new(Functional::new(
            &pass,
            inputs,
            options.create_graph,
        )));

        // Every boundary has been checked before any output or seed is evaluated.
        for ((output, seed), track) in outputs.iter().zip(seeds).zip(roots) {
            output.eval()?;
            seed.eval()?;
            pass.deposit(track, seed)?;
        }

        pass.apply()?;
        for work in pass.leaves.values() {
            check_leaf(&work.slot, work.generation)?;
        }

        let mut state = pass.functional.take().expect("functional pass");
        for work in pass.leaves.values_mut() {
            let key = Identity::Leaf(work.slot.leaf_id().raw(), work.generation);
            if let Some(result) = state.results.get_mut(&key) {
                *result = work.cotangent.settle().cloned();
            }
        }

        inputs
            .iter()
            .map(|input| {
                let result = input
                    .track()
                    .and_then(|track| state.results.get(&identity(track)))
                    .cloned()
                    .flatten();

                if let Some(tensor) = &result {
                    if tensor.shape() != input.shape()
                        || tensor.dtype().identity() != input.dtype().identity()
                        || tensor.device().id() != input.device().id()
                    {
                        return Err(TensorError::gradient(
                            "functional result does not match requested input",
                        ));
                    }
                    tensor.eval()?;
                }

                Ok(if options.create_graph {
                    result
                } else {
                    result.map(|tensor| tensor.detach())
                })
            })
            .collect()
    })
}

fn validate_owners(
    runtime: &Runtime,
    outputs: &[&Tensor],
    inputs: &[&Tensor],
) -> Result<(), TensorError> {
    for tensor in outputs.iter().chain(inputs) {
        if !runtime.same_owner(tensor.value().runtime()) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "functional gradients require one owner",
            ));
        }
        if let Some(TrackRef::Leaf { slot, generation }) = tensor.track() {
            check_leaf(slot, *generation)?;
        }
    }

    Ok(())
}

fn seeds(outputs: &[&Tensor], options: &GradientOptions) -> Result<Vec<Tensor>, TensorError> {
    if let Some(seeds) = &options.seeds {
        if seeds.len() != outputs.len() {
            return Err(TensorError::gradient("one seed per output is required"));
        }
        outputs
            .iter()
            .zip(seeds)
            .map(|(output, seed)| {
                super::start::prepare_seed(output, Some(seed))?;
                Ok(if options.create_graph {
                    seed.clone()
                } else {
                    seed.detach()
                })
            })
            .collect()
    } else {
        if outputs.len() != 1 {
            return Err(TensorError::gradient(
                "multiple outputs require explicit seeds",
            ));
        }
        Ok(vec![super::start::prepare_seed(outputs[0], None)?])
    }
}

impl Functional {
    fn new(pass: &Backhaul, inputs: &[&Tensor], create_graph: bool) -> Self {
        let results: HashMap<_, _> = inputs
            .iter()
            .filter_map(|input| input.track().map(|track| (identity(track), None)))
            .collect();

        let mut children: HashMap<Identity, Vec<usize>> = HashMap::new();
        for (key, work) in &pass.nodes {
            for edge in work.node.edges() {
                let children = children.entry(parent_identity(edge)).or_default();
                children.push(key);
            }
        }

        let mut needed = HashSet::new();
        let mut expanded = HashSet::new();
        let mut queue: VecDeque<_> = results.keys().copied().collect();
        while let Some(key) = queue.pop_front() {
            if needed.insert(key)
                && let Some(next) = children.get(&key)
            {
                for &child in next {
                    if expanded.insert(child) {
                        queue.extend(
                            (0..pass.nodes[&child].node.output_arity())
                                .map(|ordinal| Identity::Node(child, ordinal)),
                        );
                    }
                }
            }
        }

        Self {
            create_graph,
            needed,
            results,
        }
    }
}

impl Backhaul {
    #[inline(never)]
    pub(super) fn apply_functional(&mut self, key: usize) -> Result<(), TensorError> {
        let state = self.functional.as_mut().expect("functional mode");
        let work = self.nodes.get_mut(&key).expect("discovered node");
        let node = std::rc::Rc::clone(&work.node);

        let active = work
            .outputs
            .as_ref()
            .iter()
            .any(|pending| !matches!(pending, super::Pending::Empty));

        let cotangents: crate::consist::Consist<Tensor> = work
            .outputs
            .as_mut()
            .iter_mut()
            .enumerate()
            .filter_map(|(ordinal, pending)| {
                let tensor = std::mem::take(pending).into_tensor();
                if let Some(result) = state.results.get_mut(&Identity::Node(key, ordinal)) {
                    *result = tensor.clone();
                }
                match tensor {
                    Some(tensor) => Some(Ok(tensor)),
                    None if active && node.output_arity() > 1 => Some(node.zero_cotangent(ordinal)),
                    None => None,
                }
            })
            .collect::<Result<_, TensorError>>()?;

        let ordinals: crate::consist::Consist<usize> = node
            .edges()
            .iter()
            .filter(|edge| state.needed.contains(&parent_identity(edge)))
            .map(|edge| edge.input_ordinal())
            .collect();

        if active
            && !ordinals.is_empty()
            && !state.create_graph
            && let Some(item) = node.item_save()
            && item.parent.numel() != 0
        {
            // Item nodes have one output and one input. Keep its seed sparse until the
            // destination consumes it; requested item results were captured above.
            // Empty items retain the total VJP's validation, and higher-order requests
            // retain the differentiable scatter and its inverse edge.
            let seed = &cotangents.as_ref()[0];
            if seed.device().identity() != crate::CPU_DEVICE {
                return Err(TensorError::device(
                    "view scatter gradient requires a CPU kernel",
                ));
            }

            seed.eval()?;
            return self.accumulate(
                (node.edges()[0].parent(), None),
                Contribution::Item(&item, seed),
            );
        }

        let mut parts = if active && !ordinals.is_empty() {
            functional_vjp(
                &node,
                cotangents.as_ref(),
                (state.create_graph, ordinals.as_ref()),
            )?
            .into_iter()
            .peekable()
        } else {
            Vec::new().into_iter().peekable()
        };

        // Count every recorded edge, including pruned contributions, exactly once.
        for edge in node.edges() {
            let part = if parts
                .peek()
                .is_some_and(|part| part.input_ordinal == edge.input_ordinal())
            {
                parts.next().map(|part| part.gradient)
            } else {
                None
            };

            if let Some(part) = &part {
                part.eval()?;
            }

            match edge.parent() {
                TrackParent::Leaf(slot) => {
                    if let Some(part) = &part {
                        self.leaves
                            .get_mut(&slot.leaf_id().raw())
                            .expect("discovered leaf")
                            .cotangent
                            .add(Contribution::Dense(part))?;
                    }
                }
                TrackParent::Node {
                    node: parent,
                    ordinal,
                } => {
                    let parent_key = ptr_key(&**parent);
                    let parent = self.nodes.get_mut(&parent_key).expect("discovered parent");
                    if let Some(part) = &part {
                        parent.outputs.as_mut()[*ordinal].add(Contribution::Dense(part))?;
                    }
                    parent.remaining -= 1;
                    if parent.remaining == 0 {
                        self.ready.push(parent_key);
                    }
                }
            }
        }

        Ok(())
    }
}

fn validate_parts(
    parts: &[InputGradient],
    ordinals: &[usize],
    request: &RequestedVjp<'_>,
) -> Result<(), TensorError> {
    if parts.len() != ordinals.len() {
        return Err(TensorError::gradient(
            "functional VJP contribution count mismatch",
        ));
    }

    for (part, &ordinal) in parts.iter().zip(ordinals) {
        if part.input_ordinal != ordinal {
            return Err(TensorError::gradient("functional VJP ordinal mismatch"));
        }
        let saved = request
            .saved(SavedOrigin::input(ordinal))
            .ok_or_else(|| TensorError::gradient("original input metadata is missing"))?;
        saved.validate_contribution(&part.gradient, &request.cotangents()[0])?;
    }

    Ok(())
}

fn functional_vjp(
    node: &std::rc::Rc<crate::gradtrack::graph::TrackNode>,
    cotangents: &[Tensor],
    (create_graph, ordinals): (bool, &[usize]),
) -> Result<Vec<InputGradient>, TensorError> {
    let saved = node.pick_up(true)?;
    let demand = RequestedInputs::from_ordinals(ordinals);
    let request = RequestedVjp::new(demand, saved.values(), cotangents);

    let parts = if create_graph {
        let higher = node.differentiation().higher.ok_or_else(|| {
            TensorError::gradient("operation does not support higher-order gradients")
        })?;
        higher(saved.attributes.as_any(), HigherOrderVjp { node, request })?
    } else if let Some(vjp) = node.differentiation().requested_vjp {
        vjp(saved.attributes.as_any(), request)?
    } else {
        let gradients = node.vjp(&saved, cotangents)?;
        if gradients.len() != node.input_arity() {
            return Err(TensorError::gradient("functional VJP arity mismatch"));
        }

        let mut cursor = 0;
        for edge in node.edges() {
            let part = &gradients[edge.input_ordinal()];
            let expected = super::saved_input(saved.values(), &mut cursor, edge.input_ordinal())
                .ok_or_else(|| TensorError::gradient("original input metadata is missing"))?;
            expected.validate_contribution(part, &cotangents[0])?;
            // Legacy callbacks retain their full recorded-edge evaluation semantics.
            part.eval()?;
        }

        let mut requested = ordinals.iter().copied().peekable();
        gradients
            .into_iter()
            .enumerate()
            .filter_map(|(input_ordinal, gradient)| {
                if requested.peek() == Some(&input_ordinal) {
                    requested.next();
                    Some(InputGradient {
                        input_ordinal,
                        gradient,
                    })
                } else {
                    None
                }
            })
            .collect()
    };

    validate_parts(&parts, ordinals, &request)?;

    Ok(parts)
}
