"""Opt-in staged timing using the same prepare/invoke/reset/retire owners as proof."""

import threading
import time

from lifecycle import Prepared, byte_slot, prepared_literal
from lifecycle import admit as admit_staged
from timed_wire import Timed, verify


def admit(request, resolved_workers: int) -> int:
    request = prepared_literal(request)
    if request.stages:
        return admit_staged(request, resolved_workers)
    from timed_literal import admit as admit_literal

    return admit_literal(request, resolved_workers)


def execute(request, torch, resolved_workers: int) -> Timed:
    request = prepared_literal(request)
    if not request.stages:
        from timed_literal import execute_literal

        return execute_literal(request, torch, resolved_workers)
    workers = admit(request, resolved_workers)
    torch.set_num_threads(workers)
    if torch.get_num_threads() != workers or torch.get_num_interop_threads() != 1:
        raise ValueError("Python staged effective thread budget mismatch")
    ticket, stages = request.ticket, request.stages
    count = max(ticket.owners, 1)
    # This independent observation is outside every primary clock; it certifies byte metadata.
    probe = Prepared(request, stages[0], torch)
    slots, values = probe.capture(0)
    output_bytes = sum(
        len(values[slot.payload].data)
        for slot in slots
        if slot.payload is not None and byte_slot(request, slot.role)
    )
    probe.close()
    del probe, slots, values
    start = threading.Barrier(count)
    walls = [None] * count
    errors = []

    def owner(index: int) -> None:
        try:
            torch.set_num_threads(workers)
            if torch.get_num_threads() != workers:
                raise ValueError("Python owner effective thread budget mismatch")
            cold = ticket.scope == 2
            prepared = [] if cold else [Prepared(request, stage, torch) for stage in stages]
            start.wait()
            total = 0
            for warmup, repeats in ((True, ticket.warmup), (False, ticket.iterations)):
                for iteration in range(repeats):
                    ordinal = iteration % len(stages)
                    if cold:
                        began = time.perf_counter_ns()
                        value = Prepared(request, stages[ordinal], torch)
                        ready = value.prepare()
                    else:
                        value = prepared[ordinal]
                        ready = value.prepare()
                        began = time.perf_counter_ns()
                    result = value.invoke(ready, capture=False)
                    del result, ready
                    if cold:
                        value.close()
                        del value
                    elapsed = time.perf_counter_ns() - began
                    if not warmup:
                        total += elapsed
            for value in prepared:
                value.close()
            walls[index] = total
        except BaseException as error:
            errors.append(error)
            start.abort()

    threads = [threading.Thread(target=owner, args=(index,)) for index in range(count)]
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
        raise ValueError(f"Python timed owner failed: {errors[0]}") from errors[0]
    value = Timed(walls[0], output_bytes, ticket.iterations, workers, tuple(walls))
    verify(request, value, resolved_workers)
    return value
