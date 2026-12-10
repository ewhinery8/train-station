"""Native-compatible elapsed facts for explicitly requested staged measurements."""

import struct
from dataclasses import dataclass

from protocol import OperationRequest
from wire import Reader, blob, frame, take_frame


@dataclass(frozen=True)
class Timed:
    kernel_ns: int
    output_bytes: int
    iterations: int
    workers: int
    owner_walls: tuple[int, ...]


def verify(request: OperationRequest, value: Timed, budget: int) -> None:
    ticket = request.ticket
    if ticket is None:
        raise ValueError("timed receipt requires a canonical lifecycle ticket")
    workers = 1 if request.helper_permission == 1 else min(ticket.workers or budget, budget)
    if (
        request.run_kind not in (0, 1)
        or ticket is None
        or value.kernel_ns <= 0
        or value.output_bytes < 0
        or value.iterations != ticket.iterations
        or value.workers != workers
        or len(value.owner_walls) != max(ticket.owners, 1)
        or any(wall <= 0 for wall in value.owner_walls)
        or value.kernel_ns != value.owner_walls[0]
    ):
        raise ValueError("timed receipt differs from the canonical staged request")


def encode(case_id: str, value: Timed) -> bytes:
    payload = blob(case_id.encode(), "H") + b"\3"
    # Python does not invent native traffic, peak, ISA or selected-team observations.
    payload += struct.pack(
        "<6Q3I2BI",
        value.kernel_ns,
        0,
        0,
        0,
        0,
        value.output_bytes,
        value.iterations,
        value.workers,
        0,
        0,
        4,
        len(value.owner_walls),
    )
    payload += b"".join(struct.pack("<Q", wall) for wall in value.owner_walls)
    return frame(3, payload + struct.pack("<I", 0))


def decode(encoded: bytes, case_id: str) -> Timed:
    stream = Reader(encoded)
    reader = Reader(take_frame(stream, 3))
    stream.finish()
    if reader.text("H") != case_id or reader.integer("B") != 3:
        raise ValueError("expected a matching timed Python outcome")
    kernel_ns = reader.integer("Q")
    if any(reader.integer("Q") for _ in range(4)):
        raise ValueError("Python timed outcome invented native traffic observations")
    output_bytes, iterations, workers = (
        reader.integer("Q"),
        reader.integer("I"),
        reader.integer("I"),
    )
    if (reader.integer("I"), reader.integer("B"), reader.integer("B")) != (0, 0, 4):
        raise ValueError("Python timed outcome substituted native ISA/team/fence observations")
    walls = tuple(reader.integer("Q") for _ in range(reader.count()))
    if reader.count() != 0:
        raise ValueError("Python timed outcome cannot name a selected native path")
    reader.finish()
    return Timed(kernel_ns, output_bytes, iterations, workers, walls)
