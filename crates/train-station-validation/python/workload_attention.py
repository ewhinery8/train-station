"""Explicit eager masked attention, tied embedding and Adam trajectories."""

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

from workload_packet import Workload

if TYPE_CHECKING:
    import torch


def transformer(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch, words = run.torch, run.words
    if len(words) != 15:
        raise ValueError("invalid transformer word count")
    vocabulary, width, heads, hidden, batch, queries, keys, mask_kind, tied_output, table_fault = (
        words[:10]
    )
    rate, beta1, beta2, epsilon, decay = (run.real(index) for index in range(10, 15))
    amsgrad, gated = bool(run.flags & 1), bool(run.flags & 512)
    explicit_mask = mask_kind == 1
    parameter_count, per_step = 18 if gated else 17, 4 if explicit_mask else 2
    run.validate(15, 1 | 256 | 512 | 1024 | 2048, parameter_count + run.steps * per_step)
    if (
        not all((vocabulary, width, heads, hidden, batch, queries, keys))
        or mask_kind > 2
        or width % heads
        or not explicit_mask
        and queries != keys
        or tied_output > 1
        or table_fault > 2
        or table_fault
        and not tied_output
        or run.optimizer == 1
        and decay != 0
    ):
        raise ValueError("invalid transformer settings")
    parameters = run.parameters(parameter_count)
    table, head_width = parameters[0], width // heads
    optimizer_type = torch.optim.Adam if run.optimizer == 1 else torch.optim.AdamW
    optimizer = optimizer_type(
        parameters,
        lr=rate,
        betas=(beta1, beta2),
        eps=epsilon,
        weight_decay=decay,
        amsgrad=amsgrad,
        foreach=False,
        fused=False,
    )

    def norm(input, gain):
        return torch.nn.functional.layer_norm(
            input, (width,), parameters[gain], parameters[gain + 1], eps=1e-5
        )

    def project(input, weight):
        return torch.nn.functional.linear(input, parameters[weight], parameters[weight + 1])

    def split(input, length):
        return input.view(batch, length, heads, head_width).transpose(1, 2)

    yield parameters
    for step in range(run.steps):
        cursor = parameter_count + step * per_step
        ids = run.inputs[cursor]
        target = run.inputs[cursor + per_step - 1].to(run.dtype)
        lookup_table = table.detach() if table_fault == 2 else table
        embedded = torch.nn.functional.embedding(ids, lookup_table)
        normalized = norm(embedded, 1)
        if explicit_mask:
            context = norm(torch.nn.functional.embedding(run.inputs[cursor + 1], lookup_table), 1)
            allowed = run.inputs[cursor + 2]
        else:
            context = normalized
            positions = torch.arange(queries, dtype=torch.int64)
            allowed = positions.unsqueeze(1) >= positions.unsqueeze(0)
        if run.flags & 256:
            allowed = allowed.logical_not()
        query, key, value = (
            split(project(normalized, 3), queries),
            split(project(context, 5), keys),
            split(project(context, 7), keys),
        )
        scores = (query @ key.transpose(-2, -1)) * (
            1.0 if run.flags & 2048 else 1.0 / math.sqrt(head_width)
        )
        probabilities = (
            scores.softmax(-1) * allowed.to(run.dtype)
            if run.flags & 1024
            else scores.masked_fill(allowed.logical_not(), -math.inf).softmax(-1)
        )
        merged = (probabilities @ value).transpose(1, 2).reshape(batch, queries, width)
        attended = project(merged, 9)
        residual = embedded + attended
        feed = project(
            torch.nn.functional.gelu(project(norm(residual, 11), 13), approximate="tanh"), 15
        )
        block = residual + feed
        projection_table = table.detach() if table_fault == 1 else table
        output = torch.nn.functional.linear(block, projection_table) if tied_output else block
        loss = torch.nn.functional.mse_loss(output, target)
        if gated:
            loss = loss + parameters[-1].sum() * (1.0 if step < 2 else 0.0)
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(output, attended)
        if tied_output:
            run.put(block, embedded)
        optimizer.step()
        run.put(*parameters)
        states = [optimizer.state[parameter] for parameter in parameters]
        for field in ("exp_avg", "exp_avg_sq") + (("max_exp_avg_sq",) if amsgrad else ()):
            for parameter, state in zip(parameters, states, strict=True):
                run.put(state[field] if field in state else torch.zeros_like(parameter))
        for state in states:
            count = state["step"].item() if "step" in state else 0
            run.put(torch.full((1,), float(count), dtype=run.dtype))
        optimizer.zero_grad(set_to_none=True)
    yield run.finish()
