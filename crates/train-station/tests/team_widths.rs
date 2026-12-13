//! CPU results do not depend on the team: every kernel family returns, under each worker
//! limit the host offers, the bits one worker returns. The shapes are large enough that the
//! families whose teams grow with the work run teams wider than four when the limit leaves
//! room for one.
use train_station::runtime::CpuExecutionOptions;
use train_station::{
    AttentionOptions, BuiltinCpuProvider, ConvOptions, ConvPadding, ReduceOptions, Runtime, Tensor,
    default_runtime,
};

fn runtime(workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// Deterministic values in `[-1, 1)`.
fn tensor(shape: &[usize], seed: u64) -> Tensor {
    let count: usize = shape.iter().product();
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let values = (0..count).map(move |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 / (1u64 << 52) as f64 - 1.0) as f32
    });
    Tensor::from_iter(values, shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    let values = tensor.to_vec::<f32>().unwrap();
    values.iter().map(|value| value.to_bits()).collect()
}

/// The bits of `output` and of the gradient of its sum at every leaf.
fn with_gradients(output: &Tensor, leaves: &[&Tensor]) -> Vec<Vec<u32>> {
    let mut found = vec![bits(output)];
    output.sum().unwrap().backward().unwrap();
    for leaf in leaves {
        found.push(bits(&leaf.grad().expect("every leaf receives a gradient")));
    }
    found
}

fn leaf(shape: &[usize], seed: u64) -> Tensor {
    tensor(shape, seed).requires_grad(true).unwrap()
}

/// One family's name, the bits of its outputs and gradients, and the widest team that ran.
type Family = (&'static str, Vec<Vec<u32>>, u32);

/// The families traced on one runtime.
struct Traced<'runtime> {
    runtime: &'runtime Runtime,
    found: Vec<Family>,
}

impl Traced<'_> {
    /// Runs `body` and keeps its bits with the widest team it ran.
    fn run(&mut self, name: &'static str, body: impl FnOnce() -> Vec<Vec<u32>>) {
        self.runtime.clear_selected_paths();
        let mut body = Some(body);
        let mut parts = Vec::new();
        self.runtime.with_dispatch_trace(4096, || {
            if let Some(body) = body.take() {
                parts = body();
            }
        });

        let widest = self
            .runtime
            .selected_paths()
            .iter()
            .map(|path| path.parameters().workers())
            .max()
            .unwrap_or(1);
        self.found.push((name, parts, widest));
    }

    /// The families whose teams grow past four with the work.
    fn wide(&mut self) {
        self.run("add", || {
            let (x, y) = (leaf(&[2048, 3072], 1), leaf(&[2048, 3072], 2));
            with_gradients(&x.add(&y).unwrap(), &[&x, &y])
        });
        self.run("tanh", || {
            let x = leaf(&[8, 96, 8195], 3);
            with_gradients(&x.tanh().unwrap(), &[&x])
        });
        self.run("fused chain", || {
            let (x, y) = (tensor(&[6 << 20], 4), tensor(&[6 << 20], 5));
            let chain = x.mul(&y).unwrap().add(&x).unwrap().relu().unwrap();
            vec![bits(&chain)]
        });
        self.run("softmax", || {
            let rows = leaf(&[2048, 3073], 6);
            with_gradients(&rows.softmax(-1).unwrap(), &[&rows])
        });
        self.run("log_softmax", || {
            let rows = leaf(&[24, 16, 128, 128], 7);
            with_gradients(&rows.log_softmax(-1).unwrap(), &[&rows])
        });
        self.run("attention", || {
            let (queries, keys) = (leaf(&[8, 8, 96, 64], 17), leaf(&[8, 8, 96, 64], 18));
            let values = leaf(&[8, 8, 96, 64], 19);
            let causal = AttentionOptions::new().with_causal(true);
            let attention = queries
                .scaled_dot_product_attention_with(&keys, &values, None, causal)
                .unwrap();
            with_gradients(&attention, &[&queries, &keys, &values])
        });
        self.run("matmul", || {
            let (left, right) = (leaf(&[771, 515], 8), leaf(&[515, 773], 9));
            with_gradients(&left.matmul(&right).unwrap(), &[&left, &right])
        });
        self.run("batched matmul", || {
            let (left, right) = (leaf(&[24, 67, 259], 10), leaf(&[259, 131], 11));
            with_gradients(&left.matmul(&right).unwrap(), &[&left, &right])
        });
        self.run("matrix-vector", || {
            let (left, right) = (leaf(&[4099, 2051], 12), leaf(&[2051], 13));
            with_gradients(&left.matmul(&right).unwrap(), &[&left, &right])
        });
        self.run("linear", || {
            let (x, w) = (leaf(&[16, 96, 515], 14), leaf(&[259, 515], 15));
            let bias = leaf(&[259], 16);
            with_gradients(&x.linear(&w, Some(&bias)).unwrap(), &[&x, &w, &bias])
        });
    }

    /// The families that keep teams of at most four.
    fn narrow(&mut self) {
        self.run("sum", || {
            let rows = leaf(&[4096, 513], 20);
            let last = ReduceOptions::new([-1isize], false);
            let sums = rows.sum_dims(&last).unwrap();
            let mut parts = vec![bits(&rows.sum().unwrap())];
            parts.extend(with_gradients(&sums, &[&rows]));
            parts
        });
        self.run("one-term matmul", || {
            let (left, right) = (leaf(&[2051, 1], 21), leaf(&[1, 2053], 22));
            with_gradients(&left.matmul(&right).unwrap(), &[&left, &right])
        });
        self.run("conv2d", || {
            let (x, w) = (leaf(&[8, 32, 28, 28], 23), leaf(&[48, 32, 3, 3], 24));
            let bias = leaf(&[48], 25);
            let padded = ConvOptions::new().with_padding(ConvPadding::Zeros([1, 1]));
            with_gradients(
                &x.conv2d(&w, Some(&bias), padded).unwrap(),
                &[&x, &w, &bias],
            )
        });
    }
}

/// Every family's outputs and gradients under a client limit of `workers`: the families
/// of [`Traced::wide`], then those of [`Traced::narrow`].
fn families(workers: u32) -> Vec<Family> {
    let runtime = runtime(workers);
    runtime.enter(|| {
        let mut traced = Traced {
            runtime: &runtime,
            found: Vec::new(),
        };
        traced.wide();
        traced.narrow();
        traced.found
    })
}

/// Families whose teams grow past four with the work: the first of [`families`].
const WIDE: usize = 10;

#[test]
fn every_team_width_returns_the_bits_of_one_worker() {
    let capacity = default_runtime().unwrap().cpu_executor().worker_capacity() as u32;
    let serial = families(1);
    let mut limits = vec![2, 4, 6, 8, 12, 16, 24, 32, capacity];
    limits.retain(|&workers| workers <= capacity);
    limits.sort_unstable();
    limits.dedup();

    for workers in limits {
        let team = families(workers);
        for (index, ((name, expected, _), (_, found, widest))) in
            serial.iter().zip(&team).enumerate()
        {
            assert!(
                *widest <= workers,
                "{name}: a team of {widest} under a limit of {workers}"
            );
            // A team above four leaves a quarter of the limit free.
            if index < WIDE && workers - workers / 4 >= 8 {
                assert!(
                    *widest > 4,
                    "{name}: a team of {widest} under a limit of {workers}"
                );
            }

            assert_eq!(expected.len(), found.len(), "{name}");
            for (part, (expected, found)) in expected.iter().zip(found).enumerate() {
                assert!(
                    expected == found,
                    "{name}: part {part} differs between one worker and a limit of {workers}"
                );
            }
        }
    }
}
