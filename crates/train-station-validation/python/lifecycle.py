"""Shared immutable-stage prepare/invoke/reset/capture/drop, with no clock access."""

import os
import struct
import threading
from dataclasses import replace
from types import ModuleType
from typing import TYPE_CHECKING

from adamw import PreparedAdamW
from construction import owning, owning_inputs, prepare_owning
from functional_item import PreparedFunctional
from operations import apply_operation
from practical import PreparedPractical
from prepared_mlp import PreparedMlp
from proof_wire import CODE_NAMES, Completed, Slot, validate
from protocol import OperationRequest, Stage
from recipes import apply_view, export_tensor, import_inputs
from wire import Operand
from workloads import PreparedWorkload

if TYPE_CHECKING:
    import torch

DTYPE_CODES = {name: code for code, name in CODE_NAMES.items()}


def prepared_literal(request: OperationRequest) -> OperationRequest:
    """The historical Package D fixture uses the current prepared workload owner."""
    ticket = request.ticket
    if (
        request.stages
        or request.operation != "graph_probe"
        or request.attributes[:4] != struct.pack("<I", 19)
        or ticket is None
        or ticket.mutant != 0
    ):
        return request
    if len(request.attributes) < 28 or len(request.attributes) % 4:
        raise ValueError("literal workload has malformed attribute words")
    words = struct.unpack("<" + "I" * (len(request.attributes) // 4), request.attributes)
    scope = words[6] & (4194304 | 8388608)
    if (
        words[:2] != (19, 15)
        or words[2] not in (1, 3, 5, 14)
        or words[3] != 4
        or words[4] != 0
        or ticket.scope != 3
        or ticket.pattern != 0
        or ticket.tracking != 0
        or ticket.owners > 1
        or request.run_kind not in (0, 3)
        or request.seed is not None
        or request.forced_path
        and not request.reference_control
        or scope == (4194304 | 8388608)
        or scope != 0
        and words[2] not in (1, 14)
    ):
        raise ValueError(
            "literal workload timing requires four F32 MLP/CNN/Transformer updates, "
            "repeated warm forward and no outer tracking, forced path or cotangent"
        )
    return replace(
        request,
        stages=(Stage(request.attributes, request.fixture, request.inputs, None),),
        helper_permission=2,
    )


def admit(request: OperationRequest, resolved_workers: int) -> int:
    from admission_recipes import validate_public_lifecycle

    validate_public_lifecycle(request, resolved_workers)
    ticket = request.ticket
    if request.run_kind not in (0, 1, 3) or ticket is None or not request.stages:
        raise ValueError("staged execution needs a complete immutable stage envelope")
    if ticket.scope == 1:
        raise ValueError("process_cold needs controller-owned fresh process and exit proof")
    if resolved_workers <= 0:
        raise ValueError("resolved reference budget must be positive")
    if hasattr(os, "sched_getaffinity") and resolved_workers > len(os.sched_getaffinity(0)):
        raise ValueError("resolved reference budget exceeds allowed CPU allocation")
    backward = ticket.scope in (4, 5, 6)
    for stage in request.stages:
        for index, view in enumerate(stage.inputs.views):
            if (view.leaf_id is not None) != (backward and bool(ticket.tracking & (1 << index))):
                raise ValueError("staged leaf identity differs from declared gradient tracking")
        if ticket.scope in (4, 5, 6) and stage.seed is None:
            raise ValueError("staged backward requires an explicit typed cotangent")
        if request.operation == "graph_probe" and len(stage.attributes) >= 4:
            opcode = struct.unpack("<I", stage.attributes[:4])[0]
            if opcode == 35:
                if (
                    len(stage.attributes) != 12
                    or struct.unpack("<III", stage.attributes)[1] != 1
                    or struct.unpack("<III", stage.attributes)[2] > 1
                    or ticket.scope != 3
                    or ticket.pattern != 0
                    or ticket.tracking != 0
                    or ticket.owners > 1
                    or ticket.mutant != 0
                    or not request.forced_path
                    or stage.seed is not None
                ):
                    raise ValueError(
                        "device transfer requires its explicit untracked warm-copy lifecycle"
                    )
            if opcode in (29, 30):
                probe_words = struct.unpack(
                    "<" + "I" * (len(stage.attributes) // 4), stage.attributes
                )
                if (
                    request.run_kind not in (0, 3)
                    or ticket.scope != 2
                    or request.run_kind == 3
                    and (ticket.iterations != 1 or ticket.warmup != 0)
                    or ticket.owners > 1
                    or ticket.tracking != 0
                    or request.forced_path
                    and not (opcode == 30 and request.reference_cache_control)
                    or len(probe_words) != (7 if opcode == 29 else 5)
                    or ticket.workers != probe_words[-1]
                    or ticket.pattern != 0
                    or request.helper_permission != 2
                ):
                    raise ValueError(
                        "memory and handoff probes require one cold, untimed lifecycle"
                    )
            if opcode in (19, 26, 27, 31, 32, 33, 34):
                if (
                    ticket.scope not in (2, 3)
                    or ticket.tracking != 0
                    or ticket.owners > 1
                    or ticket.mutant != 0
                    or ticket.pattern != 0
                    or request.forced_path
                    and not request.reference_control
                    or request.seed is not None
                    or stage.seed is not None
                ):
                    raise ValueError(
                        "prepared recipe requires one forward lifecycle without outer gradients"
                    )

    return (
        1
        if request.helper_permission == 1
        else min(ticket.workers or resolved_workers, resolved_workers)
    )


class Prepared:
    """One stage owns imported inputs, aligned leaves, cotangent and optional retained graph."""

    def __init__(self, request: OperationRequest, stage: Stage, torch: ModuleType) -> None:
        self._request = replace(
            request,
            attributes=stage.attributes,
            fixture=stage.fixture,
            inputs=stage.inputs,
            run_kind=0,
            ticket=None,
            stages=(),
            helper_permission=None,
        )
        self._torch = torch
        self._constructor = (
            prepare_owning(self._request)
            if self._request.operation == "graph_probe" and stage.attributes[:4] == b"\x1b\0\0\0"
            else None
        )
        self._inputs, self._leaves, self._sources = (
            owning_inputs(self._constructor, torch)
            if self._constructor is not None
            else import_inputs(self._request, torch)
        )
        self._seed = None
        if stage.seed is not None:
            seed_request = replace(self._request, inputs=stage.seed)
            self._seed = import_inputs(seed_request, torch)[0][0]
        self._scope = request.ticket.scope
        self._stateful = None
        if self._request.operation == "graph_probe" and len(stage.attributes) >= 4:
            words = struct.unpack("<" + "I" * (len(stage.attributes) // 4), stage.attributes)
            if words[0] == 26:
                self._stateful = PreparedAdamW(words, self._inputs, torch)
            elif words[0] == 19 and len(words) >= 3:
                self._stateful = (
                    PreparedMlp(words, self._inputs, torch)
                    if words[2] in (1, 14)
                    else PreparedWorkload(words, self._inputs, torch)
                )
            elif words[0] in (32, 33):
                self._stateful = PreparedPractical(words, self._inputs, torch)
            elif words[0] == 36:
                self._stateful = PreparedFunctional(words, self._inputs, torch)
            if self._stateful is not None and self._scope == 3:
                self._stateful.invoke(capture=False)
                self._stateful.reset()
        if self._request.device != "cpu":
            torch.cuda.synchronize(0)
        self._retained = self.forward() if self._scope == 6 else None

    def forward(self) -> tuple["torch.Tensor", ...]:
        if self._scope in (4, 5):
            for index, (source, view) in enumerate(zip(self._sources, self._request.inputs.views)):
                if view.recipe != "identity":
                    self._inputs[index] = apply_view(source, view)
        outputs = (
            (owning(self._constructor, self._torch),)
            if self._constructor is not None
            else apply_operation(
                (self._request.operation, self._request.attributes), self._inputs, self._torch
            )
        )
        if any(ordinal >= len(outputs) for ordinal in self._request.inputs.output_ordinals):
            raise ValueError("stage output ordinal is unavailable")
        return tuple(outputs[ordinal] for ordinal in self._request.inputs.output_ordinals)

    def reset(self) -> None:
        if self._stateful is not None:
            self._stateful.reset()
        for leaf in self._leaves:
            if leaf is not None:
                leaf.grad = None

    def prepare(self) -> tuple["torch.Tensor", ...] | None:
        self.reset()
        return self.forward() if self._scope == 5 else None

    def invoke(
        self, prepared: tuple["torch.Tensor", ...] | None = None, *, capture: bool = True
    ) -> tuple[tuple["torch.Tensor", ...], tuple["torch.Tensor | None", ...]]:
        if self._stateful is not None:
            self._stateful.invoke(capture=capture)
            if self._request.device != "cpu":
                self._torch.cuda.synchronize(0)
            return ((self._stateful.observe(),) if capture else ()), tuple(
                None for _ in self._leaves
            )
        outputs = (
            self._retained
            if self._scope == 6
            else prepared
            if prepared is not None
            else self.forward()
        )
        if self._scope in (4, 5, 6):
            if (
                self._seed is None
                or self._seed.shape != outputs[0].shape
                or self._seed.dtype != outputs[0].dtype
                or self._seed.device != outputs[0].device
            ):
                raise ValueError("typed stage cotangent differs from actual output metadata")
            if outputs[0].requires_grad:
                outputs[0].backward(self._seed, retain_graph=self._scope == 6, create_graph=False)
        if self._request.device != "cpu":
            self._torch.cuda.synchronize(0)
        gradients = tuple(None if leaf is None else leaf.grad for leaf in self._leaves)
        return outputs, gradients

    def capture(self, ordinal: int) -> tuple[list[Slot], list[Operand]]:
        prepared = self.prepare()
        outputs, gradients = self.invoke(prepared)
        slots, values = [], []
        for index, output in zip(self._request.inputs.output_ordinals, outputs):
            value, dtype = export_tensor(output, self._torch)
            slots.append(
                Slot(
                    ordinal,
                    0,
                    index,
                    DTYPE_CODES[dtype],
                    str(output.device),
                    value.shape,
                    len(values),
                )
            )
            values.append(value)
        for index, (input, gradient) in enumerate(zip(self._inputs, gradients)):
            if gradient is None:
                dtype = next(
                    name
                    for name in DTYPE_CODES
                    if getattr(self._torch, _TORCH_DTYPES[name]) == input.dtype
                )
                slots.append(
                    Slot(
                        ordinal,
                        1,
                        index,
                        DTYPE_CODES[dtype],
                        str(input.device),
                        tuple(input.shape),
                        None,
                    )
                )
            else:
                value, dtype = export_tensor(gradient, self._torch)
                slots.append(
                    Slot(
                        ordinal,
                        1,
                        index,
                        DTYPE_CODES[dtype],
                        str(gradient.device),
                        value.shape,
                        len(values),
                    )
                )
                values.append(value)
        return slots, values

    def close(self) -> None:
        self._retained = None
        self._stateful = None
        self.reset()
        self._inputs.clear()
        self._leaves.clear()
        self._sources.clear()
        self._seed = None
        self._constructor = None


_TORCH_DTYPES = {
    "f32": "float32",
    "f64": "float64",
    "f16": "float16",
    "bf16": "bfloat16",
    "c64": "complex64",
    "c128": "complex128",
    "bool": "bool",
    "i8": "int8",
    "u8": "uint8",
    "i16": "int16",
    "u16": "uint16",
    "i32": "int32",
    "u32": "uint32",
    "i64": "int64",
    "u64": "uint64",
}


def payload_bytes(
    tensors: tuple[tuple["torch.Tensor", ...], tuple["torch.Tensor | None", ...]],
    scope: int,
) -> int:
    outputs, gradients = tensors
    selected = gradients if scope in (5, 6) else outputs + gradients if scope == 4 else outputs
    return sum(tensor.numel() * tensor.element_size() for tensor in selected if tensor is not None)


def byte_slot(request: OperationRequest, role: int) -> bool:
    if request.ticket.scope in (2, 3):
        return role == 0
    if request.ticket.scope in (5, 6):
        return role == 1
    return True


def owner(request: OperationRequest, torch: ModuleType, start: threading.Barrier) -> int:
    ticket = request.ticket
    cold = ticket.scope == 2
    prepared = [] if cold else [Prepared(request, stage, torch) for stage in request.stages]
    start.wait()
    completed = 0
    for warmup, count in ((True, ticket.warmup), (False, ticket.iterations)):
        for value in prepared:
            value.reset()
        for index in range(count):
            ordinal = index % len(request.stages)
            value = Prepared(request, request.stages[ordinal], torch) if cold else prepared[ordinal]
            ready = value.prepare()
            result = value.invoke(ready)
            # Reading metadata follows actual completed execution; no duration is sampled.
            payload_bytes(result, ticket.scope)
            del result, ready
            value.reset()
            if cold:
                value.close()
                del value
            if not warmup:
                completed += 1
    for value in prepared:
        value.close()
    return completed


def execute(request: OperationRequest, torch: ModuleType, resolved_workers: int) -> Completed:
    workers = admit(request, resolved_workers)
    torch.set_num_threads(workers)
    if torch.get_num_threads() != workers or torch.get_num_interop_threads() != 1:
        raise ValueError("Python stage effective thread budget mismatch")
    ticket = request.ticket
    count = max(ticket.owners, 1)
    start = threading.Barrier(count)
    calls: list[int | None] = [None] * count
    errors = []

    def work(index: int) -> None:
        try:
            torch.set_num_threads(workers)
            if torch.get_num_threads() != workers:
                raise ValueError("Python owner thread budget was not applied")
            calls[index] = owner(request, torch, start)
        except BaseException as error:
            errors.append(error)
            start.abort()

    threads = [threading.Thread(target=work, args=(index,)) for index in range(count)]
    started = []
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
    except BaseException:
        start.abort()
        raise
    finally:
        for thread in started:
            thread.join()
    if errors:
        raise ValueError(f"Python lifecycle owner failed: {errors[0]}") from errors[0]
    slots, values, output_bytes = [], [], 0
    for ordinal, stage in enumerate(request.stages):
        value = Prepared(request, stage, torch)
        stage_slots, stage_values = value.capture(ordinal)
        if ordinal == 0:
            output_bytes += sum(
                len(stage_values[slot.payload].data)
                for slot in stage_slots
                if slot.payload is not None and byte_slot(request, slot.role)
            )
        offset = len(values)
        slots.extend(
            replace(slot, payload=None if slot.payload is None else slot.payload + offset)
            for slot in stage_slots
        )
        values.extend(stage_values)
        value.close()
        del value
    completed = Completed(
        ticket, tuple(calls), output_bytes, workers, 0, 132, tuple(slots), tuple(values)
    )
    validate(completed)
    return completed
