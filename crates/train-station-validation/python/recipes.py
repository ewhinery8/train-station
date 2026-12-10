"""Shared storage/leaf import and one completed untimed public Python invocation."""

import math
import struct
from types import ModuleType
from typing import TYPE_CHECKING

from construction import owning, owning_inputs, prepare_owning
from operations import apply_operation
from protocol import OperationRequest, TensorView
from wire import Operand, validate_tensor

if TYPE_CHECKING:
    import torch

DTYPES = {
    "bool": "bool",
    "i8": "int8",
    "u8": "uint8",
    "i16": "int16",
    "u16": "uint16",
    "i32": "int32",
    "u32": "uint32",
    "i64": "int64",
    "u64": "uint64",
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "f64": "float64",
    "c64": "complex64",
    "c128": "complex128",
}
SOURCE_FILES = (
    "wire.py",
    "recipes.py",
    "operations.py",
    "graph_probe.py",
    "practical.py",
    "memory_probe.py",
    "handoff_probe.py",
    "workloads.py",
    "prepared_mlp.py",
    "workload_packet.py",
    "workload_losses.py",
    "workload_recurrent.py",
    "workload_conv.py",
    "workload_attention.py",
    "iteration.py",
    "admission.py",
    "admission_recipes.py",
    "admission_graph.py",
    "functional_item.py",
    "historical_graph.py",
    "views.py",
    "construction.py",
    "adamw.py",
    "provenance.py",
    "lifecycle.py",
    "timed_lifecycle.py",
    "timed_literal.py",
    "timed_wire.py",
    "proof_wire.py",
    "stdio.py",
)
LIFECYCLE = "immutable-fixture-import;public-eager-call;explicit-vjp-if-requested;logical-export;final-drop@1"


def torch_dtype(torch: ModuleType, name: str) -> "torch.dtype":
    return getattr(torch, DTYPES[name])


def export_tensor(tensor: "torch.Tensor", torch: ModuleType) -> tuple[Operand, str]:
    dtype = next(
        name for name, attribute in DTYPES.items() if tensor.dtype == getattr(torch, attribute)
    )
    logical = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous().reshape(-1)
    raw = bytes(logical.view(torch.uint8).tolist())
    return Operand(tuple(tensor.shape), raw), dtype


def import_tensor(tensor: Operand, dtype: str, torch: ModuleType) -> "torch.Tensor":
    validate_tensor(tensor, dtype)
    if not tensor.data:
        return torch.empty(tensor.shape, dtype=torch_dtype(torch, dtype))
    return torch.frombuffer(bytearray(tensor.data), dtype=torch_dtype(torch, dtype)).reshape(
        tensor.shape
    )


def apply_view(base: "torch.Tensor", view: TensorView) -> "torch.Tensor":
    recipe, *arguments = view.recipe.split(":")
    if recipe == "identity" and not arguments:
        result = base
    elif recipe == "detach_alias" and not arguments:
        result = base.detach()
    elif recipe == "transpose" and len(arguments) == 2:
        result = base.transpose(*map(int, arguments))
    elif recipe == "permute" and len(arguments) == 1:
        dimensions = tuple(map(int, arguments[0].split(","))) if arguments[0] else ()
        result = base.permute(dimensions)
    elif recipe == "slice" and len(arguments) == 3:
        axis, start, end = map(int, arguments)
        if start < 0 or end < start or end > base.shape[axis]:
            raise ValueError("invalid slice view bounds")
        slices = [slice(None)] * base.ndim
        slices[axis] = slice(start, end)
        result = base[tuple(slices)]
    elif recipe == "unsqueeze" and len(arguments) == 1:
        result = base.unsqueeze(int(arguments[0]))
    elif recipe == "squeeze" and len(arguments) <= 1:
        result = base.squeeze(int(arguments[0])) if arguments else base.squeeze()
    elif recipe in ("expand", "reshape") and len(arguments) == 1:
        shape = tuple(map(int, arguments[0].split(","))) if arguments[0] else ()
        result = getattr(base, recipe)(shape)
    else:
        raise ValueError(f"unknown or malformed view recipe: {view.recipe}")
    actual = (
        tuple(result.shape),
        tuple(stride * result.element_size() for stride in result.stride()),
        result.storage_offset() * result.element_size(),
    )
    if actual != (view.shape, view.strides, view.offset):
        raise ValueError("public view recipe does not match the fixture layout")
    return result


def import_inputs(
    request: OperationRequest, torch: ModuleType
) -> tuple[list["torch.Tensor"], list["torch.Tensor | None"], list["torch.Tensor"]]:
    source_device = request.device
    if request.operation == "graph_probe" and request.attributes == struct.pack("<III", 35, 1, 0):
        source_device = "cpu"
    bases = {
        base.name: import_tensor(base.tensor, base.dtype, torch).to(source_device)
        for base in request.inputs.bases
    }
    leaves = {}
    base_leaves = {}
    for view in request.inputs.views:
        if view.recipe == "identity" and view.leaf_id is not None and view.leaf_id not in leaves:
            leaf = base_leaves.get(view.base_id)
            if leaf is None:
                leaf = bases[view.base_id].detach().requires_grad_(True)
            leaves[view.leaf_id] = leaf
            base_leaves[view.base_id] = leaf
    inputs, aligned_leaves, sources = [], [], []
    for view in request.inputs.views:
        source = bases[view.base_id]
        if view.recipe == "detach_alias":
            source = base_leaves.get(view.base_id, source)
        elif view.leaf_id is not None:
            if view.leaf_id not in leaves:
                leaf = base_leaves.get(view.base_id)
                if leaf is None:
                    leaf = source.detach().requires_grad_(True)
                leaves[view.leaf_id] = leaf
            source = leaves[view.leaf_id]
        elif view.recipe != "identity":
            source = base_leaves.get(view.base_id, source)
        inputs.append(apply_view(source, view))
        sources.append(source)
        aligned_leaves.append(leaves.get(view.leaf_id))
    return inputs, aligned_leaves, sources


def seed_tensor(
    request: OperationRequest, output: "torch.Tensor", torch: ModuleType
) -> "torch.Tensor":
    seed = request.seed
    if seed is None or seed.shape != tuple(output.shape):
        raise ValueError("VJP seed shape differs from output")
    elements = math.prod(seed.shape)
    output_dtype = next(
        name for name, attribute in DTYPES.items() if output.dtype == getattr(torch, attribute)
    )
    if output_dtype in ("c64", "c128") or elements == 0:
        dtype = output_dtype
    elif len(seed.data) == elements * 8:
        dtype = "f64"
    else:
        dtype = "f32"
    value = import_tensor(seed, dtype, torch)
    if output_dtype in ("f16", "bf16"):
        value = value.to(output.dtype)
    elif value.dtype != output.dtype:
        raise ValueError("VJP seed dtype differs from output")
    return value.to(request.device)


def execute(request: OperationRequest, torch: ModuleType) -> dict[str, object]:
    constructor = (
        prepare_owning(request)
        if request.operation == "graph_probe" and request.attributes[:4] == b"\x1b\0\0\0"
        else None
    )
    inputs, leaves, _sources = (
        owning_inputs(constructor, torch)
        if constructor is not None
        else import_inputs(request, torch)
    )
    if request.device != "cpu":
        torch.cuda.synchronize(0)
    outputs = (
        (owning(constructor, torch),)
        if constructor is not None
        else apply_operation((request.operation, request.attributes), inputs, torch)
    )
    if any(ordinal >= len(outputs) for ordinal in request.inputs.output_ordinals):
        raise ValueError("requested output ordinal is unavailable")
    selected = tuple(outputs[ordinal] for ordinal in request.inputs.output_ordinals)
    if request.output_shape is not None and tuple(selected[0].shape) != request.output_shape:
        raise ValueError("Python output shape mismatch")
    if request.output_dtype is not None and selected[0].dtype != torch_dtype(
        torch, request.output_dtype
    ):
        raise ValueError("Python output dtype mismatch")
    if any(output.device != torch.device(request.device) for output in selected):
        raise ValueError("Python output device mismatch")
    if request.run_kind == 1:
        seed = seed_tensor(request, selected[0], torch)
        if selected[0].requires_grad:
            selected[0].backward(seed, retain_graph=False, create_graph=False)
    if request.device != "cpu":
        torch.cuda.synchronize(0)
    encoded = tuple(export_tensor(output, torch) for output in selected)
    gradients = (
        tuple(
            None if leaf is None or leaf.grad is None else export_tensor(leaf.grad, torch)
            for leaf in leaves
        )
        if request.run_kind == 1
        else ()
    )
    return {
        "outputs": tuple(tensor for tensor, _ in encoded),
        "output_dtypes": tuple(dtype for _, dtype in encoded),
        "gradients": tuple(None if gradient is None else gradient[0] for gradient in gradients),
        "gradient_dtypes": tuple(
            None if gradient is None else gradient[1] for gradient in gradients
        ),
        "completed_elements": sum(math.prod(tensor.shape) for tensor, _ in encoded),
    }
