"""Public eager loss, lookup and GroupNorm workload compositions."""

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

from workload_packet import Workload

if TYPE_CHECKING:
    import torch


def class_loss(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch, words = run.torch, run.words
    if len(words) != 6:
        raise ValueError("malformed class-loss words")
    batch, classes, ignore_bits = words[:3]
    smoothing, rate, momentum = (run.real(index) for index in range(3, 6))
    weighted = bool(run.flags & 16)
    first_label = 2 if weighted else 1
    run.validate(6, 2 | 16 | 32, first_label + run.steps)
    if not batch or not classes:
        raise ValueError("class loss has an empty axis")
    ignore = ignore_bits - (1 << 32) if ignore_bits & (1 << 31) else ignore_bits
    ignore = ignore if run.flags & 32 else -100
    parameters = run.parameters(1)
    logits = parameters[0]
    weight = run.inputs[1].to(run.dtype) if weighted else None
    optimizer = run.sgd(parameters, rate, momentum)
    yield parameters
    for step in range(run.steps):
        labels = run.inputs[first_label + step]
        loss = torch.nn.functional.cross_entropy(
            logits,
            labels,
            weight,
            ignore_index=ignore,
            label_smoothing=smoothing,
        )
        per_sample = torch.nn.functional.cross_entropy(
            logits.detach(),
            labels,
            weight,
            reduction="none",
            ignore_index=ignore,
            label_smoothing=smoothing,
        )
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(per_sample)
        run.sgd_step(parameters, optimizer)
    yield run.finish()


def losses(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch, words = run.torch, run.words
    regression = run.kind == 6
    parameter_count = 3 if regression else 2
    expected_words = 6 if regression else 2 if run.kind == 7 else 3
    allowed_flags = 1048576 if regression else 2097152 if run.kind == 7 else 0
    run.validate(expected_words, allowed_flags, parameter_count + run.steps * 3)
    if regression:
        loss_kind, reduction = words[:2]
        threshold, l1, l2, rate = (run.real(index) for index in range(2, 6))
        if (
            loss_kind > 4
            or reduction > 2
            or threshold < 0
            or not math.isfinite(threshold)
            or loss_kind == 2
            and threshold == 0
            or min(l1, l2) < 0
            or not all(map(math.isfinite, (l1, l2)))
            or run.flags
            and (loss_kind != 3 or threshold != 0)
        ):
            raise ValueError("invalid regression settings")
    else:
        reduction, rate = words[0], run.real(1)
        if reduction > (3 if run.kind == 8 else 2) or run.kind == 8 and words[2] > 3:
            raise ValueError("invalid loss reduction/fault")
    if rate < 0 or not math.isfinite(rate):
        raise ValueError("invalid learning rate")
    parameters = run.parameters(parameter_count)
    optimizer = run.sgd(parameters, rate)
    yield parameters
    for step in range(run.steps):
        cursor = parameter_count + 3 * step
        input = run.leaf(cursor)
        target = run.inputs[cursor + 1].to(run.dtype) if regression else run.leaf(cursor + 1)
        prediction = parameters[0] + input
        if regression:
            if loss_kind == 0:
                terms = torch.nn.functional.mse_loss(prediction, target, reduction="none")
            elif loss_kind == 1 or loss_kind == 3 and threshold == 0 and not run.flags:
                terms = torch.nn.functional.l1_loss(prediction, target, reduction="none")
            elif loss_kind == 2:
                terms = torch.nn.functional.huber_loss(
                    prediction, target, reduction="none", delta=threshold
                )
            elif loss_kind == 3:
                if run.flags:
                    difference = prediction - target
                    terms = torch.where(difference > 0, difference, -difference)
                else:
                    terms = torch.nn.functional.smooth_l1_loss(
                        prediction, target, reduction="none", beta=threshold
                    )
            else:
                terms = 1 - torch.nn.functional.cosine_similarity(
                    prediction, target, dim=-1, eps=threshold
                )
        elif run.kind == 7:
            if run.flags:
                probability = prediction.sigmoid()
                terms = -(target * probability.log() + (1 - target) * (1 - probability).log())
            else:
                terms = torch.nn.functional.binary_cross_entropy_with_logits(
                    prediction, target, reduction="none"
                )
        else:
            fault = words[2]
            zero = target == 0
            if fault == 3:
                terms = torch.nn.functional.kl_div(prediction, target, reduction="none")
            elif fault == 1:
                terms = torch.where(zero, 0, target * (target.log() - prediction))
            else:
                safe_target = torch.where(zero, 1, target)
                if fault == 2:
                    terms = torch.where(zero, 0, target * (safe_target.log() - prediction))
                else:
                    safe_input = torch.where(zero, 0, prediction)
                    terms = torch.where(
                        zero,
                        0,
                        torch.nn.functional.kl_div(safe_input, safe_target, reduction="none"),
                    )
        reduced = (
            terms
            if reduction == 0
            else terms.sum()
            if reduction == 1
            else terms.mean()
            if reduction == 2
            else terms.sum() / terms.shape[0]
        )
        loss = (
            (reduced.reshape(-1) * run.inputs[cursor + 2].to(run.dtype)).sum()
            if reduction == 0
            else reduced
        )
        if regression:
            loss = loss + parameters[1].abs().sum() * l1 + parameters[1].square().sum() * l2
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(prediction, terms, reduced, input.grad)
        if not regression:
            run.put(target.grad)
        run.sgd_step(parameters, optimizer)
    yield run.finish()


def embedding(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch = run.torch
    run.validate(3, 0, 2 + 3 * run.steps)
    product, masked, fault = run.words
    if product > 1 or masked > 1 or fault > 3:
        raise ValueError("invalid embedding switches")
    if [(value.dtype, tuple(value.shape)) for value in run.inputs[:2]] != [
        (torch.float32, (5, 3)),
        (torch.float32, (2,)),
    ]:
        raise ValueError("embedding parameter metadata")
    parameters = run.parameters(2)
    optimizer = run.sgd(parameters, 0.03125)
    yield parameters
    for step in range(run.steps):
        cursor = 2 + 3 * step
        labels, mask, seed = run.inputs[cursor : cursor + 3]
        if [(value.dtype, tuple(value.shape)) for value in (labels, mask, seed)] != [
            (torch.int64, (2, 3)),
            (torch.bool, (2, 3, 1)),
            (torch.float32, (2, 3, 3)),
        ]:
            raise ValueError("embedding data metadata")
        indices = labels.reshape(-1)
        one_hot = torch.nn.functional.one_hot(
            (indices + 1).remainder(5) if fault == 3 else indices, 5
        ).to(run.dtype)
        lookup = (
            torch.nn.functional.embedding(labels, parameters[0], scale_grad_by_freq=True)
            if fault == 2
            else parameters[0].index_select(0, indices).reshape(2, 3, 3)
        )
        dense = (one_hot @ parameters[0]).reshape(2, 3, 3)
        selected = dense if product else lookup
        if fault == 2 and product:
            selected = lookup + (dense - lookup).detach()
        output = selected * mask.to(run.dtype) if masked and fault != 1 else selected
        loss = (output * seed.to(run.dtype)).sum()
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(one_hot, lookup, dense, output)
        run.sgd_step(parameters, optimizer)
    yield run.finish()


def group_norm(run: Workload) -> Iterator["list[torch.Tensor] | torch.Tensor | None"]:
    torch = run.torch
    run.validate(3, 0, 2 + 2 * run.steps)
    groups, spatial, fault = run.words
    if groups not in (1, 2, 4) or spatial not in (1, 2) or fault > 2:
        raise ValueError("invalid GroupNorm settings")
    if any(value.dtype != torch.float32 or tuple(value.shape) != (4,) for value in run.inputs[:2]):
        raise ValueError("GroupNorm parameter metadata")
    parameters = run.parameters(2)
    optimizer = run.sgd(parameters, 0.03125)
    actual_groups = (2 if groups == 1 else groups // 2) if fault == 1 else groups
    epsilon = 0.01 if fault == 2 else 9.999999747378752e-6
    yield parameters
    for step in range(run.steps):
        cursor = 2 + 2 * step
        if any(
            value.dtype != torch.float32 or tuple(value.shape) != (2, 4, spatial)
            for value in run.inputs[cursor : cursor + 2]
        ):
            raise ValueError("GroupNorm input metadata")
        input, seed = run.leaf(cursor), run.inputs[cursor + 1].to(run.dtype)
        output = torch.nn.functional.group_norm(input, actual_groups, *parameters, eps=epsilon)
        loss = (output * seed).sum()
        loss.backward()
        run.put(loss)
        run.gradients(parameters)
        run.put(output, input.grad)
        with torch.no_grad():
            grouped = input.reshape(2, actual_groups, -1)
            inverse = (grouped.var(dim=2, correction=0, keepdim=True) + epsilon).rsqrt()
            scale = inverse.expand_as(grouped).reshape_as(input) * parameters[0].reshape(1, 4, 1)
            mean = grouped.mean(dim=2, keepdim=True).expand_as(grouped).reshape_as(input)
            affine_input = scale * input
            affine_offset = parameters[1].reshape(1, 4, 1) - scale * mean
            run.put(
                scale * seed, affine_input, affine_offset, affine_input * seed, affine_offset * seed
            )
        run.sgd_step(parameters, optimizer)
    yield run.finish()
