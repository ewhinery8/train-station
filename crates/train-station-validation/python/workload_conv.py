"""Convolution, pooling and normalization trajectories through public Python APIs."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

from workload_packet import Workload

if TYPE_CHECKING:
    import torch


def convolution(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch, words = run.torch, run.words
    run.validate(32, 2 | 8192 | 16384 | 32768 | 65536 | 131072 | 262144, 6 + 2 * run.steps)
    batch, channels, height, width = words[:4]
    conv1, max_pool = words[4:10], words[10:13]
    conv2, avg_pool = words[13:19], words[19:22]
    exclude, outputs = words[22:24]
    rate, momentum = run.real(24), run.real(25)
    dilation, max_ceil, avg_ceil, has_override, override_low, override_high = words[26:32]
    override = override_low | override_high << 32
    if override & (1 << 63):
        override -= 1 << 64
    dropped = run.flags & (32768 | 65536 | 131072 | 262144)
    if (
        not all((batch, channels, height, width, outputs, dilation))
        or any(value > 1 for value in (max_ceil, avg_ceil, has_override))
        or bool(override) != bool(has_override)
        or dropped.bit_count() > 1
    ):
        raise ValueError("invalid CNN settings")
    max_ceil = bool(max_ceil and not run.flags & 32768)
    avg_ceil = bool(avg_ceil and not run.flags & 131072)
    dilation = 1 if run.flags & 65536 else dilation
    override = None if run.flags & 262144 or not has_override else override
    parameters = run.parameters(6)
    optimizer = run.sgd(parameters, rate, momentum)

    def convolve(input, offset, options):
        _, kernel, stride, padding, kernel_dilation, groups = options
        return torch.nn.functional.conv2d(
            input,
            parameters[offset],
            parameters[offset + 1],
            stride=stride,
            padding=padding,
            dilation=kernel_dilation,
            groups=groups,
        )

    yield parameters
    for step in range(run.steps):
        cursor = 6 + 2 * step
        input = run.leaf(cursor)
        hidden = convolve(input, 0, conv1).tanh()
        pool_size, stride, border = max_pool
        if run.flags & 16384:
            hidden = torch.nn.functional.pad(hidden, (border, border, border, border), value=0)
            border = 0
        pooled = torch.nn.functional.max_pool2d(
            hidden, pool_size, stride, border, dilation, max_ceil
        )
        second = torch.nn.functional.gelu(convolve(pooled, 2, conv2), approximate="tanh")
        if run.flags & 8192:
            second = second + pooled
        averaged = torch.nn.functional.avg_pool2d(
            second,
            *avg_pool,
            ceil_mode=avg_ceil,
            count_include_pad=exclude != 1,
            divisor_override=override,
        )
        features = averaged.mean(dim=(2, 3))
        output = torch.nn.functional.linear(features, parameters[4], parameters[5])
        loss = torch.nn.functional.mse_loss(output, run.inputs[cursor + 1].to(run.dtype))
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(output, pooled, averaged, features, input.grad)
        run.sgd_step(parameters, optimizer)
    yield run.finish()


def normalization(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch, words = run.torch, run.words
    if len(words) != 13:
        raise ValueError("invalid normalization word count")
    batch, channels, features, height, width, out_width, eval_rows = words[:7]
    momentum, rate = run.real(7), run.real(8)
    learning_rate, sgd_momentum = run.real(11), run.real(12)
    spatial, rms = bool(height), bool(run.flags & 4096)
    parameter_count = (6 if spatial else 8) - rms
    entries, per_step = parameter_count + 2, 3 if rate > 0 else 2
    run.validate(13, 2 | 64 | 128 | 4096, entries + run.steps * per_step + 1)
    if (
        batch < 2
        or not channels
        or not out_width
        or eval_rows < 2
        or not (width if spatial else features)
    ):
        raise ValueError("invalid normalization dimensions")
    parameters = run.parameters(parameter_count)
    running_mean = run.inputs[parameter_count].to(run.dtype).detach().clone()
    running_var = run.inputs[parameter_count + 1].to(run.dtype).detach().clone()
    optimizer = run.sgd(parameters, learning_rate, sgd_momentum)
    first = 0 if spatial else 2

    def front(input):
        return input if spatial else torch.nn.functional.linear(input, parameters[0], parameters[1])

    def normalize(input, training):
        if training and run.flags & 64:
            old_variance, scratch = running_var.clone(), running_var.clone()
            result = torch.nn.functional.batch_norm(
                input,
                running_mean,
                scratch,
                parameters[first],
                parameters[first + 1],
                True,
                momentum,
                1e-5,
            )
            axes = tuple(axis for axis in range(input.ndim) if axis != 1)
            running_var.copy_(
                old_variance * (1 - momentum)
                + input.detach().var(dim=axes, correction=0) * momentum
            )
            return result
        return torch.nn.functional.batch_norm(
            input,
            running_mean,
            running_var,
            parameters[first],
            parameters[first + 1],
            training,
            momentum,
            1e-5,
        )

    def finish(activated):
        if spatial:
            activated = activated.mean(dim=(2, 3))
        projected = torch.nn.functional.linear(
            activated, parameters[first + 2], parameters[first + 3]
        )
        if rms:
            return torch.nn.functional.rms_norm(
                projected, (out_width,), parameters[first + 4], eps=1.1920928955078125e-7
            )
        return torch.nn.functional.layer_norm(
            projected, (out_width,), parameters[first + 4], parameters[first + 5], eps=1e-5
        )

    yield parameters
    for step in range(run.steps):
        cursor = entries + step * per_step
        input = run.leaf(cursor)
        normalized = normalize(front(input), True)
        activated = torch.nn.functional.gelu(normalized, approximate="tanh")
        if rate > 0:
            activated = activated * run.inputs[cursor + 2].to(run.dtype)
        output = finish(activated)
        loss = torch.nn.functional.mse_loss(output, run.inputs[cursor + 1].to(run.dtype))
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(output, normalized, input.grad)
        run.sgd_step(parameters, optimizer)
        run.put(running_mean, running_var)
    with torch.no_grad():
        evaluated = torch.nn.functional.gelu(
            normalize(front(run.inputs[-1].to(run.dtype)), bool(run.flags & 128)),
            approximate="tanh",
        )
        run.put(finish(evaluated), running_mean, running_var)
    yield run.finish()
