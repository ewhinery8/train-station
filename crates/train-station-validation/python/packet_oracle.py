"""AdamW packet structure plus the existing F32 policy and an independent F64 trajectory."""

import math
import struct
import sys
from array import array
from collections.abc import Iterator
from dataclasses import dataclass

from protocol import OperationRequest
from wire import Operand

POLICY = "w05-f32-strict-state-exact-structure-gradients-independent-f64@1"
RTOL = 1.3e-6
ATOL = 1e-5
SHAPES = ((64, 64), (64,), (8, 64))


def applicable(request: OperationRequest) -> bool:
    return (
        request.operation == "graph_probe"
        and request.semantic_version == "1.0.0"
        and len(request.attributes) == 16
        and struct.unpack("<4I", request.attributes)[:3] == (26, 1, 1)
    )


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def float_bits(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


def input_words(request: OperationRequest) -> tuple[int, tuple[tuple[int, ...], ...]]:
    _, _, _, control = struct.unpack("<4I", request.attributes)
    if control > 3 or len(request.inputs.views) != 60:
        raise ValueError("AdamW fixture control or input count differs")
    bases = {base.name: base for base in request.inputs.bases}
    inputs = []
    for ordinal, view in enumerate(request.inputs.views):
        shape = SHAPES[ordinal % 3]
        base = bases[view.base_id]
        strides = (shape[1] * 4, 4) if len(shape) == 2 else (4,)
        if base.dtype != "f32" or view.shape != shape or view.offset or view.strides != strides:
            raise ValueError("AdamW fixture shape/dtype/layout differs")
        count = math.prod(shape)
        raw = base.tensor.data[: count * 4]
        if len(raw) != count * 4:
            raise ValueError("AdamW fixture storage is truncated")
        words = tuple(word[0] for word in struct.iter_unpack("<I", raw))
        if any(not math.isfinite(float_bits(word)) for word in words):
            raise ValueError("AdamW finite F32 policy rejects a nonfinite input")
        if ordinal >= 12 and ordinal % 12 == 10 and control & 2 and any(words):
            raise ValueError("AdamW present-zero fixture must contain positive zero")
        inputs.append(words)
    return control, tuple(inputs)


@dataclass(frozen=True)
class Field:
    update: int
    parameter: int
    name: str
    words: memoryview


def fields(output: Operand, control: int) -> Iterator[Field]:
    if len(output.shape) != 1 or len(output.data) != output.shape[0] * 8:
        raise ValueError("AdamW packet must be one complete I64 vector")
    packet = array("q")
    packet.frombytes(output.data)
    if sys.byteorder != "little":
        packet.byteswap()
    if packet[:5] != array("q", (1, 1, control, 4, 12)):
        raise ValueError("AdamW packet lifecycle header differs")
    at = 5
    for update in range(4):
        for parameter in range(12):
            present = not (control & 1 and parameter == 11)
            markers = array("q", (update + 1 if present else 0, int(present)))
            if packet[at : at + 2] != markers:
                raise ValueError(
                    f"AdamW clock/presence differs: update={update}, parameter={parameter}"
                )
            at += 2
            names = (
                ("parameter", "gradient", "first", "second")
                if present
                else ("parameter", "first", "second")
            )
            shape = SHAPES[parameter % 3]
            count = math.prod(shape)
            header = array("q", (len(shape), *shape, count))
            for name in names:
                if packet[at : at + len(header)] != header:
                    raise ValueError(f"AdamW tensor metadata differs at word {at}")
                at += len(header)
                words = memoryview(packet)[at : at + count]
                if len(words) != count or any(word < 0 or word > 0xFFFFFFFF for word in words):
                    raise ValueError(f"AdamW truncated/noncanonical F32 words at {at}")
                at += count
                yield Field(update, parameter, name, words)
    if at != len(packet):
        raise ValueError("AdamW packet has trailing words")


def error_ratio(actual: float, expected: float) -> float:
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError("AdamW f32-strict rejects nonfinite state")
    if actual == expected == 0 and math.copysign(1, actual) != math.copysign(1, expected):
        raise ValueError("AdamW f32-strict rejects changed signed zero")
    ratio = abs(actual - expected) / (ATOL + RTOL * abs(expected))
    if ratio > 1:
        raise ValueError(f"AdamW f32-strict state error exceeds budget: {actual} vs {expected}")
    return ratio


def independent_states(
    inputs: tuple[tuple[int, ...], ...], control: int
) -> Iterator[tuple[int, int, str, list[float]]]:
    parameters = [[float_bits(word) for word in values] for values in inputs[:12]]
    first = [[0.0] * len(value) for value in parameters]
    second = [[0.0] * len(value) for value in parameters]
    # Coefficients are the frozen binary32 interface. The entire state trajectory
    # below uses scalar binary64 arithmetic, without importing Torch or worker code.
    learning_rate, beta1, beta2, decay_rate = map(f32, (0.05, 0.9, 0.99, 0.2))
    complement1, complement2 = f32(1 - beta1), f32(1 - beta2)
    decay, epsilon = f32(1 - f32(learning_rate * decay_rate)), f32(1e-6)
    for update in range(4):
        correction = f32(math.sqrt(1 - beta2 ** (update + 1)))
        scale = f32(learning_rate / (1 - beta1 ** (update + 1)))
        for parameter in range(12):
            present = not (control & 1 and parameter == 11)
            if present:
                gradients = inputs[12 + 12 * update + parameter]
                for index, word in enumerate(gradients):
                    gradient = float_bits(word)
                    first[parameter][index] = (
                        beta1 * first[parameter][index] + complement1 * gradient
                    )
                    second[parameter][index] = (
                        beta2 * second[parameter][index] + complement2 * gradient * gradient
                    )
                    denominator = math.sqrt(second[parameter][index]) / correction + epsilon
                    parameters[parameter][index] = (
                        parameters[parameter][index] * decay
                        - first[parameter][index] / denominator * scale
                    )
            for name, state in (("parameter", parameters), ("first", first), ("second", second)):
                yield update, parameter, name, state[parameter]


def check(request: OperationRequest, outputs: tuple[Operand, ...]) -> dict[str, int | float | str]:
    control, inputs = input_words(request)
    trajectories = [list(fields(output, control)) for output in outputs]
    if len(trajectories) != 3:
        raise ValueError("AdamW needs three independently published trajectories")
    comparisons, differences, maximum_ratio = 0, 0, 0.0
    for ordinal in range(len(trajectories[0])):
        candidate, native, python = (trajectory[ordinal] for trajectory in trajectories)
        if candidate.name == "gradient":
            expected = inputs[12 + 12 * candidate.update + candidate.parameter]
            if any(tuple(field.words) != expected for field in (candidate, native, python)):
                raise ValueError("AdamW supplied gradient words differ from the immutable fixture")
            continue
        for actual in (candidate, python):
            for word, reference in zip(actual.words, native.words):
                maximum_ratio = max(
                    maximum_ratio, error_ratio(float_bits(word), float_bits(reference))
                )
                comparisons += 1
                differences += word != reference
    independent_values, independent_maximum = 0, 0.0
    states = [
        iter(field for field in trajectory if field.name != "gradient")
        for trajectory in trajectories
    ]
    for update, parameter, name, expected in independent_states(inputs, control):
        observed = [next(state) for state in states]
        for field in observed:
            if (field.update, field.parameter, field.name) != (update, parameter, name):
                raise ValueError("AdamW state publication order differs")
            for word, value in zip(field.words, expected):
                independent_maximum = max(
                    independent_maximum, error_ratio(float_bits(word), f32(value))
                )
                independent_values += 1
    return {
        "policy": POLICY,
        "compatibility_values": comparisons,
        "different_state_words": differences,
        "maximum_compatibility_budget_ratio": maximum_ratio,
        "independent_values": independent_values,
        "maximum_independent_budget_ratio": independent_maximum,
    }


def check_staged(
    request: OperationRequest, outcomes: tuple[bytes, bytes, bytes], resolved_workers: int
) -> list[dict[str, int | float | str]]:
    from dataclasses import replace

    from proof_wire import decode, verify_request

    if request.run_kind != 3 or not request.stages:
        raise ValueError("staged AdamW oracle requires immutable DispatchProof requests")
    completed = tuple(decode(outcome, request.case_id) for outcome in outcomes)
    for value in completed:
        verify_request(request, value, resolved_workers)
    identities = [
        tuple(
            (
                slot.stage,
                slot.role,
                slot.ordinal,
                slot.dtype,
                slot.device,
                slot.shape,
                slot.payload is not None,
            )
            for slot in value.slots
        )
        for value in completed
    ]
    if any(value != identities[0] for value in identities):
        raise ValueError("staged AdamW publication metadata/presence differs between roles")
    checked = []
    for ordinal, stage in enumerate(request.stages):
        ordinary = replace(
            request,
            attributes=stage.attributes,
            fixture=stage.fixture,
            inputs=stage.inputs,
            run_kind=0,
            ticket=None,
            stages=(),
            helper_permission=None,
        )
        if not applicable(ordinary):
            raise ValueError("staged AdamW oracle cannot certify a different numerical recipe")
        packets = []
        for value in completed:
            outputs = [slot for slot in value.slots if slot.stage == ordinal and slot.role == 0]
            gradients = [slot for slot in value.slots if slot.stage == ordinal and slot.role == 1]
            if (
                len(outputs) != 1
                or outputs[0].ordinal != 0
                or outputs[0].dtype != 3
                or outputs[0].payload is None
                or any(slot.payload is not None for slot in gradients)
            ):
                raise ValueError("staged AdamW needs one I64 packet and absent external gradients")
            packets.append(value.values[outputs[0].payload])
        checked.append(check(ordinary, tuple(packets)))
    return checked


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    from protocol import parse_request

    parser = argparse.ArgumentParser(
        description="Strict AdamW staged packet and independent trajectory proof"
    )
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    arguments = parser.parse_args()
    request = parse_request(arguments.request.read_bytes())
    outcomes = tuple(
        path.read_bytes() for path in (arguments.candidate, arguments.native, arguments.python)
    )
    print(
        json.dumps(
            check_staged(request, outcomes, arguments.workers), sort_keys=True, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
