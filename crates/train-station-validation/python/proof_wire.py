"""Typed completion-slot wire for clock-disabled DispatchProof receipts."""

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from wire import (
    MAX_TENSORS,
    Operand,
    Reader,
    Ticket,
    blob,
    frame,
    read_tensor,
    read_ticket,
    take_frame,
    tensor_bytes,
    validate_tensor,
)

if TYPE_CHECKING:
    from protocol import OperationRequest

CODE_NAMES = {
    1: "f32",
    2: "bool",
    3: "i64",
    4: "f64",
    5: "i8",
    6: "u8",
    7: "i16",
    8: "u16",
    9: "i32",
    10: "u32",
    11: "u64",
    14: "f16",
    15: "bf16",
    16: "c64",
    17: "c128",
}


@dataclass(frozen=True)
class Slot:
    stage: int
    role: int
    ordinal: int
    dtype: int
    device: str
    shape: tuple[int, ...]
    payload: int | None


@dataclass(frozen=True)
class Completed:
    ticket: Ticket
    calls: tuple[int, ...]
    output_bytes: int
    workers: int
    admitted: int
    flags: int
    slots: tuple[Slot, ...]
    values: tuple[Operand, ...]


def validate(completed: Completed) -> None:
    ticket = completed.ticket
    if (
        ticket.scope == 1
        or len(completed.calls) != max(ticket.owners, 1)
        or any(count != ticket.iterations for count in completed.calls)
        or completed.workers == 0
        or completed.admitted > completed.workers
        or completed.flags & 132 != 132
        or completed.flags & (8 | 16)
        or completed.flags & ~(132 | 64)
        or ticket.scope == 3
        and completed.flags & 64
    ):
        raise ValueError("incomplete or mismatched lifecycle proof")
    if len(completed.slots) > MAX_TENSORS or len(completed.values) > MAX_TENSORS:
        raise ValueError("completion publication count limit")
    identities, payloads = set(), set()
    for slot in completed.slots:
        identity = (slot.stage, slot.role, slot.ordinal)
        if (
            identity in identities
            or slot.role not in (0, 1)
            or slot.dtype not in CODE_NAMES
            or slot.device not in ("cpu", "cuda:0")
        ):
            raise ValueError("invalid/duplicate completion publication identity")
        identities.add(identity)
        if slot.payload is None:
            if slot.role == 0:
                raise ValueError("completed output cannot be absent")
            continue
        if slot.payload in payloads or slot.payload >= len(completed.values):
            raise ValueError("invalid completion payload index")
        payloads.add(slot.payload)
        value = completed.values[slot.payload]
        if value.shape != slot.shape:
            raise ValueError("completion payload/slot shape mismatch")
        validate_tensor(value, CODE_NAMES[slot.dtype])
    if payloads != set(range(len(completed.values))):
        raise ValueError("completion slots do not bijectively own payloads")


def encode(case_id: str, completed: Completed) -> bytes:
    validate(completed)
    payload = blob(case_id.encode(), "H") + b"\4" + completed.ticket.raw
    payload += struct.pack("<I", len(completed.calls))
    payload += b"".join(struct.pack("<I", calls) for calls in completed.calls)
    payload += struct.pack(
        "<QIIBI",
        completed.output_bytes,
        completed.workers,
        completed.admitted,
        completed.flags,
        len(completed.slots),
    )
    for slot in completed.slots:
        payload += struct.pack("<IBII", slot.stage, slot.role, slot.ordinal, slot.dtype)
        payload += blob(slot.device.encode(), "H") + struct.pack("<I", len(slot.shape))
        payload += b"".join(struct.pack("<Q", extent) for extent in slot.shape)
        payload += b"\0" if slot.payload is None else b"\1" + struct.pack("<I", slot.payload)
    payload += struct.pack("<I", len(completed.values))
    payload += b"".join(tensor_bytes(value) for value in completed.values)
    return frame(3, payload + struct.pack("<I", 0))


def decode(encoded: bytes, case_id: str) -> Completed:
    stream = Reader(encoded)
    reader = Reader(take_frame(stream, 3))
    stream.finish()
    if reader.text("H") != case_id or reader.integer("B") != 4:
        raise ValueError("expected matching completed lifecycle reply")
    ticket = read_ticket(reader)
    calls = tuple(reader.integer("I") for _ in range(reader.count()))
    output_bytes, workers, admitted, flags = (
        reader.integer("Q"),
        reader.integer("I"),
        reader.integer("I"),
        reader.integer("B"),
    )
    slots = []
    for _ in range(reader.count()):
        stage, role, ordinal, dtype = (
            reader.integer("I"),
            reader.integer("B"),
            reader.integer("I"),
            reader.integer("I"),
        )
        device, shape = reader.text("H"), reader.shape()
        present = reader.integer("B")
        if present not in (0, 1):
            raise ValueError("unknown completion presence tag")
        slots.append(
            Slot(
                stage, role, ordinal, dtype, device, shape, reader.integer("I") if present else None
            )
        )
    values = tuple(read_tensor(reader) for _ in range(reader.count()))
    # Python does not manufacture a selected native kernel path.
    for _ in range(reader.count()):
        reader.text("H")
        reader.text("H")
        reader.text("H")
        if reader.integer("I") == 0:
            raise ValueError("invalid selected-path admission")
    reader.finish()
    completed = Completed(
        ticket, calls, output_bytes, workers, admitted, flags, tuple(slots), values
    )
    validate(completed)
    return completed


def verify_request(
    request: "OperationRequest", completed: Completed, resolved_workers: int
) -> None:
    validate(completed)
    if (
        request.run_kind != 3
        or request.ticket is None
        or completed.ticket.raw != request.ticket.raw
    ):
        raise ValueError("completion ticket differs from the canonical request")
    expected_workers = (
        1
        if request.helper_permission == 1
        else min(request.ticket.workers or resolved_workers, resolved_workers)
    )
    if completed.workers != expected_workers:
        raise ValueError("completion effective worker budget differs")
    expected = {
        (stage, 0, ordinal)
        for stage, source in enumerate(request.stages)
        for ordinal in source.inputs.output_ordinals
    }
    expected.update(
        (stage, 1, ordinal)
        for stage, source in enumerate(request.stages)
        for ordinal in range(len(source.inputs.views))
    )
    if {(slot.stage, slot.role, slot.ordinal) for slot in completed.slots} != expected:
        raise ValueError("completion stage/output/gradient coverage differs")
    for slot in completed.slots:
        if slot.device != request.device:
            raise ValueError("completion publication device differs")
        if slot.role == 1:
            source = request.stages[slot.stage].inputs
            view = source.views[slot.ordinal]
            base = next(base for base in source.bases if base.name == view.base_id)
            if CODE_NAMES[slot.dtype] != base.dtype:
                raise ValueError("completion gradient dtype differs from its input")
            if (
                request.ticket.scope in (4, 5, 6)
                and view.leaf_id is not None
                and request.operation in ("add", "mul", "add_f64", "mul_f64")
                and slot.payload is None
            ):
                raise ValueError("completion omitted a demanded Add/Mul gradient")
            expected_shape = view.shape if slot.payload is None else base.tensor.shape
            if slot.shape != expected_shape or (slot.payload is not None and view.leaf_id is None):
                raise ValueError("completion gradient identity/shape differs from its input")
    selected = (
        slot
        for slot in completed.slots
        if slot.payload is not None
        and slot.stage == 0
        and (
            slot.role == 0
            if request.ticket.scope in (2, 3)
            else slot.role == 1
            if request.ticket.scope in (5, 6)
            else True
        )
    )
    output_bytes = sum(len(completed.values[slot.payload].data) for slot in selected)
    if output_bytes != completed.output_bytes:
        raise ValueError("completion publication work bytes differ from its declared scope")
