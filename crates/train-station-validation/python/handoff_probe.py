"""Capacity-one owned-copy producer, trainer Sum, last drop, acknowledgement and join."""

import array
import math
import queue
import threading
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def handoff_lifecycle(
    words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    if (
        len(words) != 5
        or words[:2] != (30, 1)
        or len(inputs) != 1
        or words[2] not in (17, 9_625_000, 38_500_000)
        or words[3] not in (1, 2)
        or words[4] not in (1, 4)
        or inputs[0].dtype != torch.float32
        or tuple(inputs[0].shape) != (words[2],)
        or not inputs[0].is_contiguous()
        or inputs[0].device.type != "cpu"
    ):
        raise ValueError("handoff source, count or lifecycle control differs")
    count, repetitions = words[2:4]
    raw = array.array("f", inputs[0].tolist())
    expected = math.fsum(raw)
    scale = math.fsum(abs(value) for value in raw)
    batches = queue.Queue(maxsize=1)
    acknowledged = queue.Queue(maxsize=1)

    def producer() -> None:
        for _ in range(repetitions):
            try:
                source = array.array("f", raw)
                owned = torch.frombuffer(source, dtype=torch.float32).clone()
                source[0] = float("nan")
                del source
                released = threading.Event()
                batches.put((owned, released))
                del owned
                released.set()
            except BaseException as error:
                batches.put(error)
                return
            if not acknowledged.get():
                return

    worker = threading.Thread(target=producer)
    worker.start()
    packet = []
    try:
        for ordinal in range(repetitions):
            batch = batches.get()
            if isinstance(batch, BaseException):
                raise ValueError("handoff producer failed") from batch
            owned, released = batch
            del batch
            released.wait()
            output = owned.sum()
            value = output.item()
            if abs(value - expected) > 8.0 * 2.0**-23 * max(scale, 1.0):
                raise ValueError("handoff Sum differs from immutable host-byte oracle")
            del output, owned
            acknowledged.put(True)
            packet.extend((float(ordinal), float(count), value, 1.0))
    finally:
        # On a trainer failure the producer can only await the current batch's ack.
        if worker.is_alive():
            try:
                acknowledged.put_nowait(False)
            except queue.Full:
                pass
        worker.join()
    return torch.tensor(packet, dtype=torch.float64)
