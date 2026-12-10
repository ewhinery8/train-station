"""The constructor's metadata view shares its one preloaded host allocation."""

import struct
import unittest
from types import ModuleType, SimpleNamespace

from construction import owning_inputs, prepare_owning


class OwningConstructionTests(unittest.TestCase):
    def test_import_and_builder_metadata_reuse_the_preloaded_host_source(self) -> None:
        for mode in (0, 4):
            with self.subTest(mode=mode):
                raw = struct.pack("<4I", 0x80000000, 0x7FC01234, 1, 0x3F800000) * 4
                request = SimpleNamespace(
                    attributes=struct.pack("<4I", 27, 1, mode, 16),
                    inputs=SimpleNamespace(
                        views=[
                            SimpleNamespace(
                                base_id="source",
                                shape=(16,),
                                recipe="identity",
                                strides=(4,),
                                offset=0,
                            )
                        ],
                        bases=[
                            SimpleNamespace(
                                name="source",
                                dtype="f32",
                                tensor=SimpleNamespace(shape=(16,), data=raw),
                            )
                        ],
                    ),
                )
                prepared = prepare_owning(request)
                imported = []
                metadata = object()
                torch = ModuleType("torch")
                torch.float32 = object()

                def frombuffer(source: bytearray, *, dtype: object) -> object:
                    self.assertIs(dtype, torch.float32)
                    imported.append(source)
                    return metadata

                torch.frombuffer = frombuffer
                inputs, leaves, sources = owning_inputs(prepared, torch)
                self.assertEqual(len(imported), 1)
                self.assertIs(imported[0], prepared[2])
                self.assertEqual(bytes(imported[0]), raw)
                self.assertIs(inputs[0], metadata)
                self.assertIs(sources[0], metadata)
                self.assertEqual(leaves, [None])

    def test_fill_controls_have_no_imported_source(self) -> None:
        for mode in (1, 2, 3):
            self.assertEqual(owning_inputs((mode, 16, None), ModuleType("torch")), ([], [], []))
