//! You know PyTorch and want to see what changes here. Each step prints a PyTorch idiom, then
//! the working Train Station code and its result: creation and dtypes, views and copy-on-write,
//! explicit random keys, in-place versus out-of-place, GradTrack, plain-struct models,
//! deferred execution and fusion, threads and devices, saving and loading.
//! Guide: `docs/getting-started.md#coming-from-pytorch`.
use std::fs;
use std::path::Path;
use std::thread;

use train_station::ops::Add;
use train_station::plan::{CompileOptions, Dimension, Fusion};
use train_station::runtime::CPU_DEVICE;
use train_station::{
    Distribution, F32_DTYPE, F64_DTYPE, GeneratorState, Tensor, Transfer, default_runtime, no_grad,
};
use train_station_examples::artifact::{Manifest, load_model, save_model};
use train_station_examples::data::bits;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

fn step_1_creation(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 1: creation and dtypes");

    say!(report, "torch: torch.tensor([1., 2., 3.]).double()");
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?.cast(&F64_DTYPE)?;
    say!(
        report,
        "ours:  from_slice(&[..]).cast(&F64_DTYPE) -> {:?} {}",
        x.shape(),
        x.dtype().name()
    );
    Ok(())
}

fn step_2_views(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 2: views and copy-on-write");

    say!(
        report,
        "torch: y = x.view(3, 2); y.add_(100)   # x changes too"
    );
    let x = Tensor::from_iter((1..=6).map(|value| value as f32), &[2, 3])?;
    let mut y = x.reshape(&[3, 2])?;
    y.add_scalar_(100.0f32)?;
    say!(
        report,
        "ours:  y.add_scalar_(100.0) -> y[0] {}, x[0] {}",
        y.to_vec::<f32>()?[0],
        x.to_vec::<f32>()?[0]
    );
    ensure(
        x.to_vec::<f32>()?[0] == 1.0,
        "a view mutation never changes its base",
    )
}

fn step_3_random(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 3: explicit random keys instead of a global seed"
    );

    say!(report, "torch: torch.manual_seed(0); torch.randn(2, 3)");
    let key = GeneratorState::new(0).with_counter(0);
    let standard = Distribution::normal(0.0, 1.0);
    let first = Tensor::normal(&[2, 3], key, standard)?;
    let again = Tensor::normal(&[2, 3], key, standard)?;
    say!(
        report,
        "ours:  Tensor::normal(shape, key, distribution), same key -> same values: {}",
        first.to_vec::<f32>()? == again.to_vec::<f32>()?
    );
    Ok(())
}

fn step_4_in_place(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 4: foo versus foo_, and Result versus panic");

    let (left, mut right) = (
        Tensor::from_slice(&[1.0f32, 2.0])?,
        Tensor::from_slice(&[10.0f32, 20.0])?,
    );
    say!(report, "torch: c = a + b;  b.add_(a)");
    let sum = &left + &right;
    right.add_(&left)?;
    say!(
        report,
        "ours:  &a + &b -> {:?}; b.add_(&a)? -> {:?}",
        sum.to_vec::<f32>()?,
        right.to_vec::<f32>()?
    );

    say!(report, "torch: a + torch.ones(3)  # raises RuntimeError");
    let error = left.add(&Tensor::ones(&[3])?).err();
    let error = error.ok_or_else(|| ExampleError::Check("shapes differ".into()))?;
    say!(
        report,
        "ours:  a.add(&ones)? -> Err({:?}); the `+` operator panics with the same message",
        error.kind()
    );
    Ok(())
}

fn step_5_gradients(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 5: GradTrack");

    say!(
        report,
        "torch: w = torch.tensor([1., 2.], requires_grad=True); (w * w).sum().backward(); w.grad"
    );
    let w = Tensor::from_slice(&[1.0f32, 2.0])?.requires_grad(true)?;
    w.square()?.sum()?.backward()?;
    say!(
        report,
        "ours:  requires_grad(true) ... backward(); w.grad() -> {:?}",
        w.grad()
            .map(|gradient| gradient.to_vec::<f32>())
            .transpose()?
    );

    say!(
        report,
        "torch: with torch.no_grad(): y = w * 2;  z = w.detach()"
    );
    let (inside, detached) = {
        let _guard = no_grad();
        (
            w.mul_scalar(2.0f32)?.tracks_grad(),
            w.detach().tracks_grad(),
        )
    };
    say!(
        report,
        "ours:  let _guard = no_grad(); tracked {inside}; detach() tracked {detached}"
    );
    Ok(())
}

fn step_6_models(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 6: layers, losses and optimizers are application code"
    );

    say!(
        report,
        "torch: model = nn.Linear(2, 1); opt = torch.optim.SGD(model.parameters(), lr=0.1); F.mse_loss(model(x), y).backward(); opt.step()"
    );
    let mut builder = Builder::new(Initializer::random(1));
    let shape = LinearShape {
        input: 2,
        output: 1,
        bias: true,
    };
    let model = Linear::new(&mut builder, "model", shape)?;
    let mut parameters = builder.finish();
    let settings = SgdSettings {
        learning_rate: 0.1,
        momentum: 0.0,
        nesterov: false,
    };
    let mut optimizer = Sgd::new(settings, parameters.parameters())?;

    let (inputs, targets) = (
        Tensor::from_slice(&[1.0f32, 2.0, 3.0, 1.0])?.reshape(&[2, 2])?,
        Tensor::from_slice(&[1.0f32, 2.0])?.reshape(&[2, 1])?,
    );
    let mut losses = Vec::new();
    for _ in 0..3 {
        let loss = mse_loss(&model.forward(&parameters, &inputs)?, &targets)?;
        loss.backward()?;
        let gradients = parameters.gradients();
        optimizer.step(parameters.parameters_mut(), &gradients)?;
        parameters.zero_gradients()?;
        losses.push(loss.item::<f32>()?);
    }

    say!(
        report,
        "ours:  Linear + mse_loss + Sgd::step -> losses {losses:.4?}"
    );
    ensure(losses[2] < losses[0], "the loss decreases")
}

fn step_7_deferred(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 7: deferred execution and fusion");

    say!(
        report,
        "torch: y = (x.exp() + 1).sum()   # runs op by op, eagerly"
    );
    let x = Tensor::from_slice(&[0.0f32, 1.0])?;
    let y = x.exp()?.add_scalar(1.0f32)?;
    y.eval()?;
    say!(
        report,
        "ours:  x.exp()?.add_scalar(1.0)? builds a graph; eval() or item()/to_vec() realizes it -> {:?}",
        y.to_vec::<f32>()?
    );

    say!(report, "torch: torch.compile(f)");
    let runtime = default_runtime()?;
    let mut builder = Fusion::builder(&runtime);
    let plane = [Dimension::Runtime(0), Dimension::Fixed(2)];
    let left = builder.input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &plane)?;
    let right = builder.input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &plane)?;
    let sum = builder.operation_single(Add, &[left, right])?;
    let executable = runtime.compile(&builder.finish(&[sum])?, CompileOptions::new())?;

    let batch = Tensor::ones(&[3, 2])?;
    let output = executable.apply(&[&batch, &batch])?;
    say!(
        report,
        "ours:  Fusion::builder + runtime.compile + executable.apply -> {:?}",
        output[0].shape()
    );
    Ok(())
}

fn step_8_threads_and_devices(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 8: threads and devices");

    say!(
        report,
        "torch: tensor.share_memory_()  # tensors cross threads freely"
    );
    let worker = thread::spawn(|| -> Result<Transfer, String> {
        let tensor = Tensor::from_slice(&[7.0f32, 8.0]).map_err(|error| error.to_string())?;
        tensor.transfer().map_err(|error| error.to_string())
    });
    let packet = worker
        .join()
        .map_err(|_| ExampleError::Check("worker panicked".into()))?;
    let received = packet.map_err(ExampleError::Check)?.receive()?;
    say!(
        report,
        "ours:  Tensor is !Send; tensor.transfer() -> Transfer -> receive() -> {:?}",
        received.to_vec::<f32>()?
    );

    say!(report, "torch: x.to('cuda')");
    let runtime = default_runtime()?;
    let cpu = runtime.catalog().devices()[0];
    say!(
        report,
        "ours:  x.to_device(&device); registered devices: {}",
        runtime.catalog().devices().len()
    );
    ensure(
        received.to_device(&cpu)?.device().id() == received.device().id(),
        "the CPU stays the CPU",
    )?;

    Ok(())
}

fn step_9_saving(report: &mut Report, directory: &Path) -> Result<(), ExampleError> {
    say!(report, "step 9: saving and loading");

    say!(report, "torch: torch.save(x, path); torch.load(path)");
    let x = Tensor::from_slice(&[7.0f32, 8.0])?;
    let tensor_path = directory.join("x.safetensors");
    x.save(&tensor_path)?;
    let reloaded = Tensor::load(&tensor_path)?;
    say!(
        report,
        "ours:  x.save(path) / Tensor::load(path) -> {:?}",
        reloaded.to_vec::<f32>()?
    );
    ensure(
        reloaded.to_vec::<f32>()? == [7.0, 8.0],
        "the reload is exact",
    )?;

    say!(
        report,
        "torch: torch.save(model.state_dict(), path); model.load_state_dict(torch.load(path))"
    );
    let build = |init| -> Result<_, ExampleError> {
        let mut builder = Builder::new(init);
        let shape = LinearShape {
            input: 2,
            output: 1,
            bias: true,
        };
        Linear::new(&mut builder, "model", shape)?;
        Ok(builder.finish())
    };
    let (trained, mut fresh) = (build(Initializer::random(1))?, build(Initializer::Blank)?);
    let (path, manifest) = (directory.join("state.tsb"), Manifest::new("from_pytorch"));
    save_model(&path, &manifest, (&trained, &[]))?;
    load_model(&path, &manifest, (&mut fresh, &[]))?;
    say!(
        report,
        "ours:  save_model(&path, &manifest, (&parameters, &[])) / load_model(..., (&mut parameters, &[])) -> {:?}",
        fresh.names()
    );
    ensure(
        bits(&fresh.parameters()[0])? == bits(&trained.parameters()[0])?,
        "the reloaded parameters are exact",
    )
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    fs::create_dir_all(&arguments.output)?;
    let mut report = Report::new();

    step_1_creation(&mut report)?;
    step_2_views(&mut report)?;
    step_3_random(&mut report)?;
    step_4_in_place(&mut report)?;
    step_5_gradients(&mut report)?;
    step_6_models(&mut report)?;
    step_7_deferred(&mut report)?;
    step_8_threads_and_devices(&mut report)?;
    step_9_saving(&mut report, &arguments.output)?;

    say!(report, "artifacts: summary.txt x.safetensors state.tsb");
    report.finish(&arguments.output)
}
