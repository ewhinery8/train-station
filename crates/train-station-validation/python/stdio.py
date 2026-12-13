"""Real eager Reference-role stdio with independent engine provenance on graceful EOF."""

import argparse
import json
import os
import struct
import sys
from types import ModuleType
from typing import BinaryIO

from admission import parse as parse_admission
from admission import receipt as admission_receipt
from admission import validate as validate_admission
from lifecycle import execute as execute_lifecycle
from proof_wire import encode as encode_completed
from protocol import parse_request
from provenance import ENGINE_ID, digest, runtime_identity
from recipes import execute
from timed_lifecycle import execute as execute_timed
from timed_wire import encode as encode_timed
from wire import MAX_FRAME, Reader, blob, encode_checked, encode_output, frame, take_frame

SCHEMA = "train-station-python-stdio-v1"
TERMINAL = "graceful-eof-all-requests-completed-and-retired"


def read_exact(source: BinaryIO, count: int) -> bytes:
    parts = []
    while count:
        data = source.read(count)
        if not data:
            raise ValueError("truncated worker frame")
        parts.append(data)
        count -= len(data)
    return b"".join(parts)


def read_frame(source: BinaryIO, limit: int) -> bytes | None:
    first = source.read(1)
    if not first:
        return None
    prefix = first + read_exact(source, 3)
    count = struct.unpack("<I", prefix)[0]
    if count < 2 or count + 4 > limit:
        raise ValueError("worker frame exceeds negotiated limit")
    return prefix + read_exact(source, count)


def serve(arguments: argparse.Namespace, torch: ModuleType) -> None:
    budget = arguments.resolved_workers
    if budget <= 0 or hasattr(os, "sched_getaffinity") and budget > len(os.sched_getaffinity(0)):
        raise ValueError("resolved reference budget exceeds available CPU allocation")
    source, destination = sys.stdin.buffer, sys.stdout.buffer
    encoded = read_frame(source, 16 * 1024 * 1024)
    if encoded is None:
        raise ValueError("missing worker handshake")
    stream = Reader(encoded)
    handshake = Reader(take_frame(stream, 1))
    stream.finish()
    if handshake.take(6) != b"TSWP\1\2":
        raise ValueError("Python worker requires the Reference V1 handshake")
    limit = max(handshake.integer("I"), 16 * 1024 * 1024)
    handshake.finish()
    if limit > MAX_FRAME:
        raise ValueError("Python worker frame offer exceeds bounded transport")
    destination.write(frame(1, b"TSWP\1\2" + struct.pack("<I", limit)))
    destination.flush()
    torch.set_num_threads(budget)
    if torch.get_num_threads() != budget:
        raise ValueError("Python thread settings were not applied")
    requests, admissions, devices, outcome_kinds = [], [], set(), []
    while (encoded := read_frame(source, limit)) is not None:
        if encoded[5] == 5:
            admission = parse_admission(encoded)
            try:
                workers, _ = validate_admission(admission, torch, budget)
            except (ValueError, AttributeError, struct.error) as error:
                payload = blob(admission.header.case_id.encode(), "H") + bytes((1, 0))
                destination.write(frame(4, payload + blob(str(error).encode(), "H")))
                destination.flush()
                continue
            outcome = admission_receipt(admission, encoded, workers)
            destination.write(outcome)
            destination.flush()
            admissions.append(
                {
                    "case_id": admission.header.case_id,
                    "request_sha256": admission.request_sha256.hex(),
                    "fixture_sha256": admission.fixture_sha256.hex(),
                    "receipt_sha256": digest(outcome),
                    "effective_workers": workers,
                }
            )
            continue
        request = parse_request(encoded)
        if request.device != "cpu" and not torch.cuda.is_available():
            raise ValueError("requested Python CUDA device is unavailable")
        if request.run_kind in (0, 1) and request.ticket is not None:
            completed = execute_timed(request, torch, budget)
            outcome = encode_timed(request.case_id, completed)
            calls, workers = [completed.iterations] * len(completed.owner_walls), completed.workers
        elif request.run_kind == 3:
            completed = execute_lifecycle(request, torch, budget)
            outcome = encode_completed(request.case_id, completed)
            calls, workers = list(completed.calls), completed.workers
        else:
            torch.set_num_threads(budget)
            observed = execute(request, torch)
            outcome = (
                encode_output(request.case_id, observed["outputs"][0])
                if request.legacy
                else encode_checked(request.case_id, (observed["outputs"], observed["gradients"]))
            )
            calls, workers = [1], torch.get_num_threads()
        if len(outcome) > limit:
            raise ValueError("Python outcome exceeds negotiated frame offer")
        destination.write(outcome)
        destination.flush()
        devices.add(request.device)
        outcome_kinds.append(
            3
            if request.run_kind in (0, 1) and request.ticket is not None
            else 4
            if request.run_kind == 3
            else 2
        )
        requests.append(
            {
                "case_id": request.case_id,
                "request_sha256": digest(encoded),
                "fixture_sha256": digest(request.fixture),
                "outcome_sha256": digest(outcome),
                "run_kind": request.run_kind,
                "completed_calls": calls,
                "effective_workers": workers,
            }
        )
    executed = next(iter(devices)) if len(devices) == 1 else "mixed" if devices else "none"
    record = {
        "schema": SCHEMA,
        "engine_id": ENGINE_ID,
        "mode": "eager",
        "timing_eligible": any(outcome_kind == 3 for outcome_kind in outcome_kinds),
        "terminal": TERMINAL,
        "resolved_worker_budget": budget,
        **runtime_identity(torch, executed),
        "requests": requests,
        "admissions": admissions,
    }
    with arguments.provenance.open("x", encoding="utf-8") as output:
        json.dump(record, output, sort_keys=True, allow_nan=False)
        output.write("\n")
