"""PyTorch twin of the `models` example: build models and run one forward and one backward pass.

A model is a hand-written `nn.Module` of three layers (step 1), then an MLP, a CNN, a GRU and a
one-block Transformer, each with a generated task and one cross-entropy backward pass.

Rust program: crates/train-station-examples/src/bin/models_and_training/models.rs
Guide:        docs/tutorials/models_and_training/models.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/models_and_training/models.py
              [--output DIR]   (default: <temp>/train-station-examples/models/pytorch)

The random streams differ (Train Station's counter-based generator vs torch.Generator), so the
generated values and the printed loss differ; every shape, layer size, parameter count and the
final checks are the same.

Train Station vs PyTorch in this example:
  * Train Station has no `Module`: layers hold `Param` handles and `forward(&store, x)` takes the
    `Parameters` store. In PyTorch `nn.Module` registers its parameters, buffers and children.
  * Train Station layers are initialized with the recipe below through a `Builder`; PyTorch layers
    initialize themselves (kaiming-uniform), so `initialize` re-draws them with the same recipe
    (weights N(0, 1/fan_in), zero biases, embeddings N(0, 0.1), GRU weights N(0, 1/hidden)).
  * `nn.MultiheadAttention` fuses the query, key and value projections into one `in_proj_weight`
    `[3*64, 64]`: the same 51136 elements as the Rust Transformer but 16 parameter tensors, not 20.
  * `nn.BatchNorm2d` keeps a third buffer, `num_batches_tracked`: 3 buffers, Rust has 2.
  * Train/inference behavior is state on the module (`model.train()` / `model.eval()`), not a
    `Mode` argument; batch norm and dropout read it.
  * Train Station tensors are deferred until observed (`item`, `to_vec`, `eval`); torch is eager.
"""

import argparse
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

VOCABULARY, REPEAT_CONTEXT, REPEAT_PERIOD = 8, 8, 3
FIRST_SCORED = REPEAT_PERIOD - 1
SCORED = REPEAT_CONTEXT - FIRST_SCORED


class Report:
    """Prints each line once and keeps it for `summary.txt`."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def finish(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self.lines) + "\n")


def ensure(condition: bool, statement: str) -> None:
    """Raises SystemExit (exit code 1) unless `condition` holds."""
    if not condition:
        raise SystemExit(f"check failed: {statement}")


def stream(seed: int) -> torch.Generator:
    """A seeded generator for one generated task (the Rust program's `Stream::new(seed)`)."""
    return torch.Generator().manual_seed(seed)


def initialize(model: nn.Module) -> None:
    """Re-draws every weight with the Train Station recipe from the global torch seed."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear | nn.Conv2d):
                fan_in = module.weight[0].numel()
                module.weight.normal_(0.0, fan_in**-0.5)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.GRUCell):
                for weight in (module.weight_ih, module.weight_hh):
                    weight.normal_(0.0, module.hidden_size**-0.5)
                module.bias_ih.zero_()
                module.bias_hh.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(0.0, 0.1)
            elif isinstance(module, nn.MultiheadAttention):
                module.in_proj_weight.normal_(0.0, module.embed_dim**-0.5)
                module.in_proj_bias.zero_()


class ThreeLayers(nn.Module):
    """`[batch, 4] -> [batch, 3]`: an input layer, a hidden layer and an output layer."""

    def __init__(self) -> None:
        super().__init__()
        self.input_layer = nn.Linear(4, 64)
        self.hidden_layer = nn.Linear(64, 64)
        self.output_layer = nn.Linear(64, 3)

    def forward(self, x: Tensor) -> Tensor:
        first = F.gelu(self.input_layer(x), approximate="tanh")
        second = F.gelu(self.hidden_layer(first), approximate="tanh")
        return self.output_layer(second)


def mlp() -> nn.Module:
    """Two hidden layers of 64 units: `2 -> 64 -> 64 -> 2` with tanh between layers."""
    return nn.Sequential(
        nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2)
    )


class Cnn(nn.Module):
    """`[B,8,8,1]` channels-last images -> conv3x3 -> batch norm -> relu -> max pool -> `[B,3]`."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3)  # valid padding: [B, 16, 6, 6]
        self.norm = nn.BatchNorm2d(16)  # epsilon 1e-5, momentum 0.1, as in Train Station
        self.head = nn.Linear(16 * 3 * 3, 3)

    def forward(self, images: Tensor) -> Tensor:
        hidden = self.norm(self.conv(images.permute(0, 3, 1, 2))).relu()  # permute: a view
        return self.head(F.max_pool2d(hidden, 2).flatten(1))  # [B,16,3,3] -> [B,144] -> [B,3]


class Gru(nn.Module):
    """One GRU cell applied at every step of an ordinary loop, then a linear head."""

    def __init__(self) -> None:
        super().__init__()
        self.cell = nn.GRUCell(2, 64)  # gate order (reset, update, new), as in Train Station
        self.head = nn.Linear(64, 2)

    def forward(self, sequence: Tensor) -> Tensor:
        state = sequence.new_zeros(sequence.shape[0], 64)
        for step in range(sequence.shape[1]):
            state = self.cell(sequence[:, step], state)  # [B, 2] view -> [B, 64]
        return self.head(state)


class Transformer(nn.Module):
    """Embeddings, pre-norm causal attention, residual feed-forward, final norm, tied head."""

    def __init__(self) -> None:
        super().__init__()
        self.tokens = nn.Embedding(VOCABULARY, 64)
        self.positions = nn.Embedding(REPEAT_CONTEXT, 64)
        self.attention_norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)  # 4 heads of 16
        self.feedforward_norm = nn.LayerNorm(64)
        self.feedforward = nn.Sequential(
            nn.Linear(64, 256), nn.GELU(approximate="tanh"), nn.Linear(256, 64)
        )
        self.final_norm = nn.LayerNorm(64)

    def forward(self, tokens: Tensor) -> Tensor:
        length = tokens.shape[1]
        embedded = self.tokens(tokens) + self.positions(torch.arange(length))  # [B,T,W] + [T,W]
        normalized = self.attention_norm(embedded)
        causal = torch.ones(length, length, dtype=torch.bool).triu(1)  # True = not allowed
        attended, _ = self.attention(
            normalized, normalized, normalized, attn_mask=causal, need_weights=False
        )
        hidden = embedded + attended
        hidden = hidden + self.feedforward(self.feedforward_norm(hidden))
        return F.linear(self.final_norm(hidden), self.tokens.weight)  # tied output: [B, 8, 8]


def rings(g: torch.Generator, count: int) -> tuple[Tensor, Tensor]:
    """Normal points `[count, 2]`; class 1 when outside the unit circle."""
    points = torch.randn(count, 2, generator=g)
    return points, (points.square().sum(1) > 1.0).long()


def bars(g: torch.Generator, count: int, noise: float = 0.3) -> tuple[Tensor, Tensor]:
    """Noisy 8x8 channels-last images `[count, 8, 8, 1]`: horizontal, vertical or diagonal line."""
    kind, row, column = (torch.randint(0, 3, (count,), generator=g).view(count, 1, 1, 1),) + tuple(
        torch.randint(0, 8, (count, 1, 1, 1), generator=g) for _ in range(2)
    )
    shift = torch.randint(-2, 3, (count, 1, 1, 1), generator=g)  # diagonal row - column = shift
    axis = torch.arange(8)
    height, width = axis.view(1, 8, 1, 1), axis.view(1, 1, 8, 1)
    lines = ((kind == 0) & (height == row)) | ((kind == 1) & (width == column))
    lines = lines | ((kind == 2) & (height - width == shift))
    return lines.float() + noise * torch.randn(count, 8, 8, 1, generator=g), kind.flatten()


def signals(g: torch.Generator, count: int, steps: int = 16) -> tuple[Tensor, Tensor]:
    """Delayed recall: only step 0 of channel 0 holds the label (+-1); channel 1 is noise 0.5."""
    labels = torch.randint(0, 2, (count,), generator=g)
    signal = torch.zeros(count, steps, 1)
    signal[:, 0, 0] = 2.0 * labels.float() - 1.0
    noise = 0.5 * torch.randn(count, steps, 1, generator=g)
    return torch.cat([signal, noise], dim=2), labels


def repeats(g: torch.Generator, count: int) -> tuple[Tensor, Tensor]:
    """A random block of 3 tokens repeated 3 times: 8 inputs, labels for the 6 scored positions."""
    sequence = torch.randint(0, VOCABULARY, (count, REPEAT_PERIOD), generator=g).repeat(1, 3)
    return sequence[:, :REPEAT_CONTEXT], sequence[:, 1 : REPEAT_CONTEXT + 1][:, FIRST_SCORED:]


def step_1_a_model_is_a_module(report: Report) -> None:
    report.say("step 1: a model is a struct of layers (input, hidden, output) plus forward")
    torch.manual_seed(1)
    model = ThreeLayers()
    initialize(model)
    for name, tensor in model.named_parameters():
        report.say(f"  parameter {name:<14} {list(tensor.shape)}")
    inputs = torch.randn(5, 4, generator=stream(2))
    output = model(inputs)
    report.say(f"forward {list(inputs.shape)} -> {list(output.shape)}")
    ensure(list(output.shape) == [5, 3], "the model maps 4 features to 3 outputs")


def run_model(
    report: Report, name: str, flow: str, model: nn.Module, samples: tuple[Tensor, Tensor]
) -> None:
    """One forward and one backward pass of `model` on four generated samples."""
    report.say(f"{name}: {flow}")
    inputs, labels = samples
    logits = model(inputs)
    if isinstance(model, Transformer):  # score the last 6 positions: [B, 8, V] -> [B*6, V]
        logits = logits[:, FIRST_SCORED:].reshape(-1, VOCABULARY)
    targets = labels.reshape(-1)
    report.say(
        f"  inputs {list(inputs.shape)} -> logits {list(logits.shape)}; labels {list(targets.shape)}"
    )

    loss = F.cross_entropy(logits, targets)
    loss.backward()
    parameters = list(model.parameters())  # shared (tied) parameters are listed once
    reached = sum(p.grad is not None for p in parameters)
    elements = sum(p.numel() for p in parameters)
    buffers = len(list(model.buffers()))
    report.say(
        f"  loss {loss.item():.4f}; {reached} of {len(parameters)} parameter tensors got a gradient "
        f"({elements} elements), {buffers} buffers"
    )
    model.zero_grad()
    ensure(reached == len(parameters), "every parameter feeds the loss")


def build(model: nn.Module) -> nn.Module:
    """Seeds the global generator (the Rust program's initializer seed is 10) and initializes."""
    torch.manual_seed(10)
    initialize(model)
    return model


def main() -> None:
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "models" / "pytorch"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    arguments = parser.parse_args()
    report = Report()

    step_1_a_model_is_a_module(report)

    report.say("step 2: Mlp (linear layers and an activation)")
    flow = "[B,2] -> 64 -> 64 -> [B,2] tanh MLP"
    run_model(report, "mlp", flow, build(mlp()), rings(stream(11), 4))

    report.say("step 3: Cnn (convolution, batch norm with running state, pooling)")
    flow = "[B,8,8,1] -> conv3x3 [B,16,6,6] -> batch norm -> relu -> max pool [B,16,3,3] -> [B,144] -> [B,3]"
    run_model(report, "cnn", flow, build(Cnn()), bars(stream(11), 4))

    report.say("step 4: Gru (one cell, one loop, shared parameters)")
    flow = "[B,16,2] -> GRU cell per step [B,64] -> head [B,2]"
    run_model(report, "gru", flow, build(Gru()), signals(stream(11), 4))

    report.say("step 5: Transformer (embeddings, causal attention, residual layers)")
    flow = "tokens [B,8] -> [B,8,64] -> attention -> feed-forward -> tied head [B,8,8] -> scored rows [B*6,8]"
    run_model(report, "transformer", flow, build(Transformer()), repeats(stream(11), 4))

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
