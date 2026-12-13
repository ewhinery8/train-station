"""Four-step RNN/GRU/LSTM trajectories, midpoint cuts and momentum updates."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

from workload_packet import Workload

if TYPE_CHECKING:
    import torch


def recurrent(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch, kind = run.torch, run.kind
    lstm, gru = kind == 13, kind == 12
    parameter_count = 4 if gru else 3
    per_step = 8 if lstm else 6
    run.validate(3 if lstm or gru else 2, 0, parameter_count + per_step * run.steps)
    truncated, fault = run.words[:2]
    native_cell = bool(run.words[2]) if lstm or gru else False
    if (
        truncated > 1
        or fault > (5 if lstm else 3 if gru else 2)
        or (lstm or gru)
        and run.words[2] > 1
        or native_cell
        and fault
    ):
        raise ValueError("invalid recurrent settings")
    shapes = (
        ((6, 2), (6, 2), (6,), (6,))
        if gru
        else ((8, 2), (8, 2), (8,))
        if lstm
        else ((2, 2), (2, 2), (2,))
    )
    for index, value in enumerate(run.inputs):
        if value.dtype != torch.float32 or tuple(value.shape) != (
            shapes[index] if index < parameter_count else (2, 2)
        ):
            raise ValueError("recurrent input metadata")
    parameters = run.parameters(parameter_count)
    cell = None
    if native_cell:
        cell = (torch.nn.LSTMCell(2, 2) if lstm else torch.nn.GRUCell(2, 2)).to(run.dtype)
        parameters = [cell.weight_ih, cell.weight_hh, cell.bias_ih]
        if gru:
            parameters.append(cell.bias_hh)
        with torch.no_grad():
            for parameter, value in zip(parameters, run.inputs[:parameter_count], strict=True):
                parameter.copy_(value.to(run.dtype))
            if lstm:
                cell.bias_hh.zero_()
                cell.bias_hh.requires_grad_(False)
    optimizer = run.sgd(parameters, 0.03125)
    yield parameters
    for step in range(run.steps):
        cursor = parameter_count + per_step * step
        sequence = [run.leaf(index) for index in range(cursor, cursor + (6 if lstm else 5))]
        hidden, memory = sequence[0], sequence[1] if lstm else None
        states = []
        for time in range(4):
            if time == 2 and (fault == 2 or truncated and fault != 1):
                if fault != 5:
                    hidden = hidden.detach()
                if lstm and fault != 4:
                    memory = memory.detach()
            input = sequence[time + (2 if lstm else 1)]
            if native_cell:
                result = cell(input, (hidden, memory) if lstm else hidden)
                if lstm:
                    hidden, memory = result
                else:
                    hidden = result
            elif lstm:
                gates = (
                    torch.nn.functional.linear(input, parameters[0], parameters[2])
                    + torch.nn.functional.linear(hidden, parameters[1])
                ).chunk(4, 1)
                input_gate = gates[1 if fault == 3 else 0].sigmoid()
                forget_gate = gates[0 if fault == 3 else 1].sigmoid()
                memory = forget_gate * memory + input_gate * gates[2].tanh()
                hidden = gates[3].sigmoid() * memory.tanh()
            elif gru:
                from_input = torch.nn.functional.linear(input, parameters[0], parameters[2]).chunk(
                    3, 1
                )
                from_hidden = torch.nn.functional.linear(
                    hidden, parameters[1], parameters[3]
                ).chunk(3, 1)
                reset = (from_input[0] + from_hidden[0]).sigmoid()
                update = (from_input[1] + from_hidden[1]).sigmoid()
                recurrent_value = (
                    torch.nn.functional.linear(
                        reset * hidden, parameters[1][4:6], parameters[3][4:6]
                    )
                    if fault == 3
                    else reset * from_hidden[2]
                )
                candidate = (from_input[2] + recurrent_value).tanh()
                hidden = (1.0 - update) * candidate + update * hidden
            else:
                hidden = (
                    torch.nn.functional.linear(input, parameters[0], parameters[2])
                    + torch.nn.functional.linear(hidden, parameters[1])
                ).tanh()
            states.append(hidden)
            if lstm:
                states.append(memory)
        loss = (hidden * run.inputs[cursor + (6 if lstm else 5)].to(run.dtype)).sum()
        if lstm:
            loss = loss + (memory * run.inputs[cursor + 7].to(run.dtype)).sum()
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(*states)
        run.gradients(sequence)
        run.sgd_step(parameters, optimizer)
    yield run.finish()
