"""Actual Python/Torch process and source identities shared by both worker frontends."""

import hashlib
import platform
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType

from recipes import SOURCE_FILES

ENGINE_ID = "pytorch-python-eager"
TARGET_VERSION = "2.14.0+cu132"
SCHEMA = "train-station-python-correctness-v1"
_INITIALIZED = False


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_identity(path: Path) -> dict[str, str | int]:
    path = path.resolve(strict=True)
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": checksum.hexdigest()}


def require_version(actual: str, expected: str) -> None:
    if expected.split("+")[0] != "2.14.0" or actual != expected:
        raise ValueError(f"incompatible Python torch: expected {expected}, got {actual}")


def loaded_libraries() -> tuple[list[dict[str, str | int]], str]:
    libraries = []
    maps = Path("/proc/self/maps")
    if maps.is_file():
        paths = set()
        for line in maps.read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].startswith("/"):
                path = Path(fields[5])
                if path.name.startswith(("libtorch", "libc10")):
                    paths.add(path)
        libraries = [file_identity(path) for path in sorted(paths)]
        if not libraries:
            raise ValueError("no loaded torch libraries observed in the Python process")
    return libraries, "proc-self-maps" if maps.is_file() else "unavailable"


def initialize(expected_version: str) -> ModuleType:
    global _INITIALIZED
    # Third-party code stays inside an explicitly launched reference process.
    import torch

    require_version(str(torch.__version__), expected_version)
    if sys.byteorder != "little":
        raise ValueError("raw-byte import requires a little-endian Python host")
    if not _INITIALIZED:
        torch.set_num_interop_threads(1)
        _INITIALIZED = True
    torch.set_num_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError("Python thread settings were not applied")
    return torch


def runtime_identity(torch: ModuleType, executed_device: str) -> dict[str, object]:
    distribution = metadata.distribution("torch")
    record = next(
        (
            entry
            for entry in distribution.files or ()
            if entry.name == "RECORD" and entry.parent.name.endswith(".dist-info")
        ),
        None,
    )
    if record is None:
        raise ValueError("installed torch wheel RECORD is unavailable")
    revision = torch.version.git_version
    if not revision or len(revision) != 40:
        raise ValueError("torch build revision is unavailable")

    libraries, library_method = loaded_libraries()
    return {
        "python": {
            "executable": file_identity(Path(sys.executable)),
            "version": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "adapter": file_identity(Path(__file__).with_name("reference.py")),
        "recipe_sources": [file_identity(Path(__file__).with_name(name)) for name in SOURCE_FILES],
        "protocol": file_identity(Path(__file__).with_name("protocol.py")),
        "torch": {
            "version": str(torch.__version__),
            "source_revision": revision,
            "distribution_version": distribution.version,
            "installed_record": file_identity(Path(distribution.locate_file(record))),
            "module": file_identity(Path(torch.__file__)),
            "extension": file_identity(Path(torch._C.__file__)),
            "build_config": torch.__config__.show(),
            "loaded_libraries": libraries,
            "loaded_libraries_method": library_method,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "executed_device": executed_device,
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
        },
    }
