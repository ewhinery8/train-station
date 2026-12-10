"""Frozen graph-recipe metadata; no tensors, numerical calls or clocks."""

import hashlib
import struct
from functools import lru_cache

from admission import FixtureMetadata, TensorMetadata
from wire import DTYPE_WIDTHS

BITWORD_PATHS = (
    "Tensor.detach",
    "Tensor.cpu",
    "Tensor.contiguous",
    "Tensor.reshape",
    "Tensor.view",
    "Tensor.tolist",
)


@lru_cache(maxsize=1)
def _zero_parent_digest() -> bytes:
    return hashlib.sha256(bytes(512 * 512 * 4)).digest()


def public_paths(attributes: bytes) -> tuple[str, ...]:
    """Resolve the public numerical owners of an already validated graph recipe."""
    words = struct.unpack("<" + "I" * (len(attributes) // 4), attributes)
    opcode = words[0]
    if opcode in (6, 9, 24):
        return ("add", "mul")
    if opcode == 8:
        return ("square", "matmul", "add")
    if opcode == 19:
        return _workload_paths(words)
    if opcode == 25:
        paths = BITWORD_PATHS + ("tensor", "set_grad_enabled", "Tensor.select")
        geometry = {3: ("Tensor.transpose",), 4: ("Tensor.narrow",), 6: ("Tensor.expand",)}
        paths += geometry.get(words[3], ())
        return paths + {
            2: ("Tensor.item",),
            3: ("Tensor.square", "stack"),
            4: ("Tensor.requires_grad_", "Tensor.retain_grad", "Tensor.backward"),
        }.get(words[2], ())
    if opcode in (26, 32, 33, 36):
        return _stateful_paths(words)
    if opcode == 27:
        if words[2] in (0, 4):
            return ("empty",) if words[3] == 0 else ("frombuffer", "Tensor.clone")
        return (("zeros",), ("ones",), ("full",))[words[2] - 1]
    if opcode in (28, 31):
        return ("nn.functional.linear", "relu")
    if opcode == 29:
        paths = ("ones", "tensor", "Tensor.sum", "Tensor.double", "Tensor.item")
        return paths + {
            4: ("Tensor.backward",),
            5: ("matmul", "ones_like", "Tensor.transpose"),
            6: ("matmul", "ones_like", "Tensor.transpose"),
            8: ("autograd.grad",),
            9: ("autograd.grad",),
        }.get(words[2], ())
    if opcode == 30:
        return ("frombuffer", "Tensor.clone", "Tensor.sum", "Tensor.item", "tensor")
    if opcode == 34:
        return ("no_grad",) + {
            0: ("softmax",),
            1: ("nn.functional.layer_norm",),
            2: ("add",),
            3: ("tensor", "where"),
            4: ("add",),
        }[words[2]]
    if opcode == 35:
        return ("Tensor.to", "cuda.synchronize")
    raise ValueError("graph recipe has no public numerical owner")


def _stateful_paths(words: tuple[int, ...]) -> tuple[str, ...]:
    if words[0] == 26:
        paths = BITWORD_PATHS + (
            "tensor",
            "zeros_like",
            "no_grad",
            "Tensor.clone",
            "Tensor.copy_",
            "Tensor.zero_",
            "Tensor.mul_",
            "Tensor.sqrt",
            "Tensor.div",
            "Tensor.add",
        )
        return paths + (
            ("Tensor.lerp_", "Tensor.addcmul_", "Tensor.addcdiv_")
            if words[2] == 1
            else ("Tensor.add_", "Tensor.mul", "Tensor.square", "Tensor.sub_")
        )
    if words[0] == 32:
        paths = ("zeros_like", "no_grad", "cat", "Tensor.reshape")
        paths += ("add",) if words[2] == 0 else ("Tensor.clone",)
        return paths + (("sum",) if words[3] else ())
    if words[0] == 33:
        paths = (
            "no_grad",
            "cat",
            "Tensor.reshape",
            "Tensor.detach",
            "Tensor.clone",
            "Tensor.contiguous",
            "Tensor.add_",
        )
        return paths + {
            2: ("enable_grad", "square", "tensor", "Tensor.backward"),
            3: ("zeros", "Tensor.copy_"),
        }.get(words[2], ())
    return BITWORD_PATHS + (
        "Tensor.select",
        "Tensor.requires_grad_",
        "enable_grad",
        "full_like",
        "autograd.grad",
        "any",
        "tensor",
    )


def _workload_paths(words: tuple[int, ...]) -> tuple[str, ...]:
    kind, optimizer, flags = words[2], words[5], words[6]
    minimum = {
        1: 18,
        2: 13,
        3: 39,
        4: 20,
        5: 22,
        6: 13,
        7: 9,
        8: 10,
        9: 10,
        10: 10,
        11: 9,
        12: 10,
        13: 10,
        14: 18,
    }
    if len(words) < minimum[kind]:
        raise ValueError("workload numerical owner requires its family attributes")
    paths = (
        "enable_grad",
        "no_grad",
        "Tensor.backward",
        "Tensor.clone",
        "Tensor.detach",
        "Tensor.to",
        "Tensor.reshape",
        "full",
        "zeros_like",
        "cat",
    )
    if kind in (1, 14):
        return paths + (
            {2: "optim.AdamW", 3: "optim.RMSprop", 4: "optim.Adagrad"}.get(optimizer, ""),
            "nn.functional.linear",
            "nn.functional.mse_loss",
            "zeros",
            "nn.functional.gelu" if words[10] else "relu",
        )
    paths += (("optim.Adam" if optimizer == 1 else "optim.AdamW"),) if kind == 5 else ("optim.SGD",)
    if kind == 2:
        return paths + ("nn.functional.cross_entropy",)
    if kind == 3:
        return (
            paths
            + (
                "nn.functional.conv2d",
                "nn.functional.max_pool2d",
                "nn.functional.avg_pool2d",
                "nn.functional.gelu",
                "nn.functional.linear",
                "nn.functional.mse_loss",
            )
            + (("nn.functional.pad",) if flags & 16384 else ())
        )
    if kind == 4:
        return paths + (
            "nn.functional.batch_norm",
            "nn.functional.linear",
            "nn.functional.gelu",
            "nn.functional.mse_loss",
            "nn.functional.rms_norm" if flags & 4096 else "nn.functional.layer_norm",
        )
    if kind == 5:
        return (
            paths
            + (
                "nn.functional.layer_norm",
                "nn.functional.linear",
                "nn.functional.embedding",
                "nn.functional.gelu",
                "nn.functional.mse_loss",
                "Tensor.softmax",
                "Tensor.masked_fill",
                "Tensor.__matmul__",
            )
            + (("arange",) if words[14] != 1 else ())
        )
    return paths + _specialized_workload_paths(words)


def _specialized_workload_paths(words: tuple[int, ...]) -> tuple[str, ...]:
    kind, flags = words[2], words[6]
    if kind == 6:
        loss, threshold = words[7], struct.unpack("<f", struct.pack("<I", words[9]))[0]
        if loss > 4:
            raise ValueError("workload loss has no public numerical owner")
        if loss == 3 and threshold == 0 and not flags:
            path = "nn.functional.l1_loss"
        elif loss == 3 and flags:
            path = "where"
        else:
            path = (
                "nn.functional.mse_loss",
                "nn.functional.l1_loss",
                "nn.functional.huber_loss",
                "nn.functional.smooth_l1_loss",
                "nn.functional.cosine_similarity",
            )[loss]
        return (path,)
    if kind == 7:
        return (
            ("Tensor.sigmoid", "Tensor.log")
            if flags
            else ("nn.functional.binary_cross_entropy_with_logits",)
        )
    if kind == 8:
        fault = words[9]
        return (
            ("nn.functional.kl_div",)
            if fault == 3
            else (
                "where",
                "Tensor.log",
            )
            + (("nn.functional.kl_div",) if fault == 0 else ())
        )
    if kind == 9:
        return ("nn.functional.one_hot", "Tensor.index_select", "Tensor.__matmul__") + (
            ("nn.functional.embedding",) if words[9] == 2 else ()
        )
    if kind == 10:
        return ("nn.functional.group_norm",)
    if kind in (12, 13) and words[9]:
        return (("nn.GRUCell" if kind == 12 else "nn.LSTMCell"),)
    return ("nn.functional.linear", "Tensor.tanh") + (
        ("Tensor.sigmoid",) if kind in (12, 13) else ()
    )


def admit_graph(attributes: bytes, inputs: FixtureMetadata) -> None:
    from functional_item import validate_words

    if not attributes or len(attributes) % 4:
        raise ValueError("graph admission attributes must be whole words")
    words = struct.unpack("<" + "I" * (len(attributes) // 4), attributes)
    opcode, count = words[0], len(inputs.tensors)
    if opcode == 36:
        validate_words(words)
        if count != 1 or inputs.ordinals != (0,):
            raise ValueError("functional parent count differs")
        parent = inputs.tensors[0]
        if (
            parent.dtype,
            parent.shape,
            parent.strides,
            parent.offset,
            parent.leaf_id,
            parent.recipe,
        ) != ("f32", (512, 512), (2048, 4), 0, "", "identity"):
            raise ValueError("functional parent metadata differs")
        if parent.content_sha256 != _zero_parent_digest():
            raise ValueError("functional parent must contain positive zero bytes")
        return
    if opcode == 25:
        if len(words) != 5 or words[1] != 1 or words[2] > 4 or words[3] > 7:
            raise ValueError("iteration recipe words differ")
        mode, geometry, axis = words[2:]
        if geometry == 5:
            raise ValueError("reference-layout-gap: reverse has no equal-layout reference")
        from iteration import BASE_SHAPES

        if count != (2 if mode == 4 else 1) or inputs.tensors[0].shape != BASE_SHAPES[geometry]:
            raise ValueError("iteration input shape differs")
        valid = (
            axis == 2**32 - 1
            if mode == 2
            else (
                axis == 0
                if geometry == 0
                else axis <= 1
                if geometry in (1, 2, 3, 6)
                else axis == 2**32 - 1
                if geometry == 4
                else axis in (2**32 - 1, 16)
            )
        )
        if not valid or mode == 3 and geometry == 0:
            raise ValueError("iteration axis or empty bulk differs")
        return
    rules = {
        6: words in ((6, 0), (6, 2)) and count == 2,
        8: words == (8, 1, 1) and count == 2,
        9: words in ((9, 0, 1), (9, 0, 2))
        and count == 2
        or (len(words) == 3 and words[1] == 3 and 7 <= words[2] <= 11 and count == 3),
        19: len(words) >= 7 and words[1] == 15 and 1 <= words[2] <= 14,
        24: len(words) in (3, 4) and words[1] == 1 and words[2] in (1, 16, 64) and count == 1,
        26: len(words) == 4 and words[1] == 1 and words[2] <= 2 and words[3] <= 3 and count == 60,
        27: len(words) == 4 and words[1] == 1 and words[2] <= 4 and count <= 1,
        28: words == (28, 1) and count == 5,
        29: len(words) == 7 and words[1] == 1,
        30: len(words) == 5 and words[1] == 1,
        31: words == (31, 1),
        32: len(words) == 7 and words[1] == 1 and words[6] == 1 << 30 and count == 6,
        33: len(words) == 4 and words[1] == 1 and words[2] <= 3 and count == 2,
        34: len(words) == 3 and words[1] == 1 and words[2] <= 4,
        35: len(words) == 3 and words[1] == 1 and words[2] <= 1 and count == 1,
    }
    if opcode == 27:
        if not rules[27] or words[3] not in (0, 1, 16, 8192, 9625000, 38500000):
            raise ValueError("owning constructor mode/count/revision differs")
        if words[2] in (0, 4):
            if (
                count != 1
                or inputs.tensors[0].dtype != "f32"
                or inputs.tensors[0].shape != (words[3],)
                or not _packed(inputs.tensors[0])
            ):
                raise ValueError("owning import requires packed F32 source count")
        elif count:
            raise ValueError("owning fill takes no source tensors")
    if opcode in (31, 32, 33, 34):
        _practical(words, inputs)
    if not rules.get(opcode, False):
        raise ValueError("graph admission has no executable recipe/attribute revision")


def _packed(tensor: TensorMetadata) -> bool:
    stride = DTYPE_WIDTHS[tensor.dtype]
    for extent, actual in zip(reversed(tensor.shape), reversed(tensor.strides)):
        if extent > 1 and actual != stride:
            return False
        stride *= extent
    return True


def _practical(words: tuple[int, ...], inputs: FixtureMetadata) -> None:
    tensors = inputs.tensors
    if words[1] != 1 or any(tensor.dtype != "f32" or tensor.device != "cpu" for tensor in tensors):
        raise ValueError("practical recipe requires revision1 F32 CPU inputs")
    shapes = tuple(tensor.shape for tensor in tensors)
    if words[0] == 31:
        valid = (
            len(words) == 2
            and len(shapes) == 3
            and shapes[0] in ((1, 64), (256, 64))
            and shapes[1:] == ((64, 64), (64,))
        )
    elif words[0] == 32:
        valid = (
            len(words) == 7
            and words[2] <= 1
            and words[3] <= 1
            and words[4] in (16, 8192, 16777216)
            and words[5:] == (6, 1 << 30)
            and shapes == ((words[4],),) * 6
        )
    elif words[0] == 33:
        valid = (
            len(words) == 4
            and words[2] <= 3
            and words[3] in (16, 8192, 65536, 1048576)
            and shapes == ((words[3],),) * 2
        )
    else:
        mode = words[2] if len(words) == 3 else 99
        count = 3 if mode == 1 else 2 if mode in (3, 4) else 1
        valid = (
            mode <= 4
            and len(shapes) == count
            and shapes[0] in ((4, 7), (16,), (256, 1024))
            and (mode > 1 or len(shapes[0]) == 2)
        )
        if valid and mode == 1:
            valid = all(shape == shapes[0][1:] for shape in shapes[1:])
        if valid and mode >= 3:
            valid = all(
                left == right or left == 1 or right == 1
                for shape in shapes[1:]
                for left, right in zip(reversed(shapes[0]), reversed(shape))
            )
    if not valid:
        raise ValueError("practical recipe geometry/attributes differ")
