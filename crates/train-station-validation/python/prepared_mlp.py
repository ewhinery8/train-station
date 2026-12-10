"""Prepared MLP parameters, optimizer state and immutable batches for staged reuse."""

import struct
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

SCOPE_FORWARD = 4194304
SCOPE_BACKWARD = 8388608


class PreparedMlp:
    def __init__(self, words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType):
        if len(words) < 18 or words[:2] != (19, 15) or words[2] not in (1, 14):
            raise ValueError("unknown MLP workload ABI/kind")
        _, _, kind, steps, precision, optimizer_kind, flags = words[:7]
        input_width, hidden_width, output_width, activation, first_rows, second_rows = words[7:13]
        rate, beta1, beta2, epsilon, decay = struct.unpack("<5f", struct.pack("<5I", *words[13:18]))
        scope = flags & (SCOPE_FORWARD | SCOPE_BACKWARD)
        options = flags & ~(SCOPE_FORWARD | SCOPE_BACKWARD)
        if (
            steps < 3
            or precision > 1
            or optimizer_kind not in (2, 3, 4)
            or scope == SCOPE_FORWARD | SCOPE_BACKWARD
            or options & ~(1 | 4 | 8 | 512 | 524288)
            or activation > 1
            or not all((input_width, hidden_width, output_width))
            or scope
            and options & 4
        ):
            raise ValueError("malformed MLP configuration")
        if kind == 14:
            if (
                first_rows
                or second_rows
                or len(words) != 18 + steps
                or any(rows == 0 for rows in words[18:])
            ):
                raise ValueError("scheduled MLP requires one positive batch per update")
            schedule = tuple((rows,) for rows in words[18:])
        else:
            if len(words) != 18 or first_rows == 0:
                raise ValueError("MLP requires repeated positive microbatches")
            batches = (first_rows, second_rows) if second_rows else (first_rows,)
            schedule = (batches,) * steps
        dtype = torch.float64 if precision else torch.float32
        parameter_count = 4 + bool(options & 8) + bool(options & 512)
        if len(inputs) != parameter_count + sum(2 * len(batch) for batch in schedule):
            raise ValueError("MLP input count mismatch")
        parameters = [
            value.detach().to(dtype).clone().requires_grad_(True)
            for value in inputs[:parameter_count]
        ]
        amsgrad = bool(options & 1)
        if optimizer_kind == 2:
            if options & 524288:
                raise ValueError("AdamW does not support Adagrad clock offset")
            optimizer = torch.optim.AdamW(
                parameters,
                lr=rate,
                betas=(beta1, beta2),
                eps=epsilon,
                weight_decay=decay,
                amsgrad=amsgrad,
                foreach=False,
                fused=False,
            )
        elif optimizer_kind == 3:
            if options & 524288:
                raise ValueError("RMSProp does not support Adagrad clock offset")
            optimizer = torch.optim.RMSprop(
                parameters,
                lr=rate,
                alpha=beta1,
                momentum=beta2,
                eps=epsilon,
                weight_decay=decay,
                centered=amsgrad,
                foreach=False,
            )
        else:
            if amsgrad:
                raise ValueError("Adagrad does not support AMSGrad")
            optimizer = torch.optim.Adagrad(
                parameters,
                lr=rate,
                lr_decay=beta1,
                initial_accumulator_value=beta2,
                eps=epsilon,
                weight_decay=decay,
                foreach=False,
                fused=False,
            )
        self._torch, self._dtype = torch, dtype
        self._scope, self._options = scope, options
        self._optimizer_kind, self._beta2 = optimizer_kind, beta2
        self._activation, self._amsgrad = activation, amsgrad
        self._parameters, self._optimizer = parameters, optimizer
        self._initial = [value.detach().to(dtype) for value in inputs[:parameter_count]]
        self._schedule = []
        cursor = parameter_count
        for batches in schedule:
            stage = []
            for rows in batches:
                input = inputs[cursor].detach().to(dtype)
                target = inputs[cursor + 1].detach().to(dtype)
                if input.shape[0] != rows or target.shape[0] != rows:
                    raise ValueError("MLP batch rows mismatch")
                cursor += 2
                stage.append((rows / sum(batches), input, target))
            self._schedule.append(stage)
        self._pieces = None
        self.reset()

    def reset(self) -> None:
        with self._torch.no_grad():
            for parameter, initial in zip(self._parameters, self._initial, strict=True):
                parameter.copy_(initial)
                parameter.grad = None
                for name, value in self._optimizer.state[parameter].items():
                    value.fill_(
                        1
                        if name == "step" and self._options & 524288
                        else self._beta2
                        if name == "sum"
                        else 0
                    )
        self._pieces = None

    def invoke(self, capture: bool) -> None:
        torch, dtype = self._torch, self._dtype
        parameters, optimizer = self._parameters, self._optimizer
        pieces = [] if capture else None

        def put(value: "torch.Tensor") -> None:
            if capture:
                pieces.append(value.detach().clone().reshape(-1).to(dtype))

        with torch.enable_grad():
            for step, batches in enumerate(self._schedule):
                loss = torch.zeros((), dtype=dtype) if capture else None
                outputs, input_gradients = [], []
                for batch_index, (weight, batch, target) in enumerate(batches):
                    input = batch.detach().requires_grad_(True)
                    hidden = torch.nn.functional.linear(input, parameters[0], parameters[1])
                    hidden = (
                        torch.nn.functional.gelu(hidden, approximate="tanh")
                        if self._activation
                        else torch.relu(hidden)
                    )
                    output = torch.nn.functional.linear(hidden, parameters[2], parameters[3])
                    scaled = torch.nn.functional.mse_loss(output, target) * weight
                    if self._options & 512 and batch_index == 0:
                        scaled = scaled + parameters[-1].sum() * (1.0 if step < 2 else 0.0)
                    if self._scope != SCOPE_FORWARD:
                        scaled.backward()
                    if capture:
                        loss = loss + scaled.detach()
                        outputs.append(output.detach().reshape(-1))
                        if self._scope != SCOPE_FORWARD:
                            input_gradients.append(input.grad)
                    del scaled, output, hidden, input
                if capture:
                    put(loss)
                if self._scope == SCOPE_FORWARD:
                    if capture:
                        put(torch.cat(outputs))
                    continue
                if capture:
                    for parameter in parameters:
                        put(torch.full((1,), float(parameter.grad is not None), dtype=dtype))
                    for parameter in parameters:
                        put(
                            torch.zeros_like(parameter)
                            if parameter.grad is None
                            else parameter.grad
                        )
                    put(torch.cat(outputs))
                    for gradient in input_gradients:
                        put(gradient)
                if self._scope == SCOPE_BACKWARD:
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()
                if capture:
                    for parameter in parameters:
                        put(parameter)
                    self._put_state(put)
                if not (self._options & 4 and step == 1):
                    optimizer.zero_grad(set_to_none=True)
        self._pieces = pieces

    def _put_state(self, put) -> None:
        torch, dtype = self._torch, self._dtype
        groups = [[], [], [], []]
        for parameter in self._parameters:
            state = self._optimizer.state[parameter]
            if self._optimizer_kind == 2:
                fields = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq" if self._amsgrad else None)
            elif self._optimizer_kind == 3:
                fields = (
                    "square_avg",
                    "grad_avg" if self._amsgrad else None,
                    "momentum_buffer" if self._beta2 > 0 else None,
                )
            else:
                fields = ("sum",)
            for group, field in zip(groups, fields):
                if field is not None:
                    group.append(state[field] if field in state else torch.zeros_like(parameter))
            count = state["step"].item() if "step" in state else 0
            groups[3].append(torch.full((1,), float(count), dtype=dtype))
        for group in groups:
            for value in group:
                put(value)

    def observe(self) -> "torch.Tensor":
        if self._pieces is None:
            raise ValueError("MLP invocation did not retain observation snapshots")
        return self._torch.cat(self._pieces)
