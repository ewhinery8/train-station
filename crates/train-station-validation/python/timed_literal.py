"""Opt-in exact-fixture clocks with explicit prepare, completion and retirement."""

import os
import time
from dataclasses import replace
from types import ModuleType
from typing import TYPE_CHECKING

from operations import apply_operation
from protocol import OperationRequest
from recipes import apply_view, import_inputs, seed_tensor
from timed_wire import Timed, verify

if TYPE_CHECKING:
    import torch


def admit(request: OperationRequest, resolved_workers: int) -> int:
    ticket = request.ticket
    if ticket is None:
        raise ValueError("timed work requires an exact lifecycle ticket")
    if ticket.scope not in (2, 3, 4, 5, 6) or ticket.pattern != 0 or ticket.owners > 1:
        raise ValueError("exact typed timing admits one repeated owner in a non-process lifecycle")
    if ticket.mutant != 0 or ticket.iterations == 0 or resolved_workers <= 0:
        raise ValueError("invalid or faulted lifecycle request")
    if hasattr(os, "sched_getaffinity") and resolved_workers > len(os.sched_getaffinity(0)):
        raise ValueError("resolved reference budget exceeds available CPU allocation")
    actual_shapes = tuple(view.shape for view in request.inputs.views[:2])
    if actual_shapes != ticket.input_shapes[: len(actual_shapes)]:
        raise ValueError("timing shape ticket differs from exact fixture")
    expected = sum(
        1 << index for index, view in enumerate(request.inputs.views) if view.leaf_id is not None
    )
    backward = ticket.scope in (4, 5, 6)
    if backward != (request.run_kind == 1) or backward != (request.seed is not None):
        raise ValueError("timing lifecycle differs from explicit VJP/seed demand")
    if (
        ticket.tracking != expected
        or (backward and expected == 0)
        or (not backward and expected != 0)
    ):
        raise ValueError("fixture leaf demand differs from timing tracking mask")
    return min(ticket.workers or resolved_workers, resolved_workers)


class Prepared:
    """Imported leaves and seed remain live; each returned publication retires per call."""

    def __init__(self, request: OperationRequest, torch: ModuleType) -> None:
        self._request = replace(request, ticket=None)
        self._torch = torch
        self._scope = request.ticket.scope
        self._inputs, self._leaves, self._sources = import_inputs(request, torch)
        self._seed = None
        self._retained = None
        if self._scope in (4, 5, 6):
            outputs = self.forward()
            self._seed = seed_tensor(request, outputs[0], torch)
            if self._scope == 6:
                self._retained = outputs
        self.fence()

    def forward(self) -> tuple["torch.Tensor", ...]:
        for index, (source, view) in enumerate(zip(self._sources, self._request.inputs.views)):
            if view.recipe != "identity":
                self._inputs[index] = apply_view(source, view)
        outputs = apply_operation(
            (self._request.operation, self._request.attributes), self._inputs, self._torch
        )
        if any(index >= len(outputs) for index in self._request.inputs.output_ordinals):
            raise ValueError("requested output ordinal is unavailable")
        return tuple(outputs[index] for index in self._request.inputs.output_ordinals)

    def reset(self) -> None:
        for leaf in self._leaves:
            if leaf is not None:
                leaf.grad = None

    def prepare(self) -> tuple["torch.Tensor", ...] | None:
        self.reset()
        return self.forward() if self._scope == 5 else None

    def invoke(
        self, prepared: tuple["torch.Tensor", ...] | None = None
    ) -> tuple[tuple["torch.Tensor", ...], tuple["torch.Tensor | None", ...]]:
        outputs = (
            self._retained
            if self._retained is not None
            else prepared
            if prepared is not None
            else self.forward()
        )
        if self._scope in (4, 5, 6):
            if outputs[0].requires_grad:
                outputs[0].backward(self._seed, retain_graph=self._scope == 6, create_graph=False)
        self.fence()
        gradients = tuple(None if leaf is None else leaf.grad for leaf in self._leaves)
        return outputs, gradients

    def fence(self) -> None:
        if self._request.device != "cpu":
            self._torch.cuda.synchronize(0)

    def close(self) -> None:
        self._retained = None
        self.reset()
        self._inputs.clear()
        self._leaves.clear()
        self._sources.clear()
        self._seed = None


def selected_bytes(
    result: tuple[tuple["torch.Tensor", ...], tuple["torch.Tensor | None", ...]], scope: int
) -> int:
    outputs, gradients = result
    selected = gradients if scope in (5, 6) else outputs + gradients if scope == 4 else outputs
    return sum(tensor.numel() * tensor.element_size() for tensor in selected if tensor is not None)


def execute_literal(request: OperationRequest, torch: ModuleType, resolved_workers: int) -> Timed:
    workers = admit(request, resolved_workers)
    torch.set_num_threads(workers)
    if torch.get_num_threads() != workers or torch.get_num_interop_threads() != 1:
        raise ValueError("Python effective thread budget differs from timing lifecycle")
    ticket = request.ticket
    probe = Prepared(request, torch)
    ready = probe.prepare()
    result = probe.invoke(ready)
    output_bytes = selected_bytes(result, ticket.scope)
    del result, ready
    probe.close()
    del probe
    cold = ticket.scope == 2
    value = None if cold else Prepared(request, torch)
    total = 0
    for warmup, repeats in ((True, ticket.warmup), (False, ticket.iterations)):
        for _ in range(repeats):
            if cold:
                began = time.perf_counter_ns()
                value = Prepared(request, torch)
                ready = value.prepare()
            else:
                ready = value.prepare()
                began = time.perf_counter_ns()
            result = value.invoke(ready)
            value.reset()
            del result
            if cold:
                value.close()
                del value
            elapsed = time.perf_counter_ns() - began
            del ready
            if not warmup:
                total += elapsed
    if not cold:
        value.close()
    completed = Timed(total, output_bytes, ticket.iterations, workers, (total,))
    verify(request, completed, resolved_workers)
    return completed
