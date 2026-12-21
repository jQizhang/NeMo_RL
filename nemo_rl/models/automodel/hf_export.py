# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Online HF weight export for native AutoModel policy workers."""

from collections.abc import Iterator, Sequence
from itertools import zip_longest

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor


_WeightSpec = tuple[torch.Size, torch.dtype]
_SourceSpec = tuple[
    str, torch.Size, torch.dtype, str, tuple[tuple[int, ...], tuple] | None
]


def check_worker_agreement(results: Sequence[tuple], *, phase: str) -> None:
    """Packed broadcast omits names, so even an order-only mismatch is unsafe."""
    for rank, other in enumerate(results[1:], start=1):
        for index, (expected, actual) in enumerate(zip_longest(results[0], other)):
            if expected != actual:
                raise ValueError(
                    f"HF export {phase} mismatch on worker {rank} at {index}: "
                    f"expected {expected}, got {actual}"
                )


class HFRefit:
    """Cache the wire manifest only. Every refit must read live policy weights."""

    def __init__(self) -> None:
        self._expected: tuple[tuple[str, _WeightSpec], ...] | None = None

    @staticmethod
    def preflight(model: nn.Module, dtype: torch.dtype) -> tuple[_SourceSpec, ...]:
        # Only the experimental path requires the new AutoModel dependency.
        from nemo_automodel.components.checkpoint.hf_export import (
            inspect_hf_export_sources,
        )

        if dtype != torch.bfloat16:
            raise ValueError("Experimental HF refit requires bfloat16")
        layout, sources = inspect_hf_export_sources(model, dtype=dtype)
        if layout != "identity":
            raise ValueError(
                "Experimental vLLM refit currently supports native dense models only"
            )
        return tuple(
            (
                name,
                value.shape,
                value.dtype,
                value.device.type,
                (value.device_mesh.shape, value.placements)
                if isinstance(value, DTensor)
                else None,
            )
            for name, value in sources
        )

    @staticmethod
    def _weights(model: nn.Module, dtype: torch.dtype) -> Iterator[tuple[str, Tensor]]:
        from nemo_automodel.components.checkpoint.hf_export import export_hf_weights

        return export_hf_weights(model, dtype=dtype)

    def prepare(self, model: nn.Module, dtype: torch.dtype) -> dict[str, _WeightSpec]:
        self._expected = None
        info = {}
        for name, value in self._weights(model, dtype):
            info[name] = (value.shape, value.dtype)
            # Do not hold the last gathered tensor while materializing the next.
            del value
        self._expected = tuple(info.items())
        return info

    def weights(
        self, model: nn.Module, dtype: torch.dtype
    ) -> Iterator[tuple[str, Tensor]]:
        if self._expected is None:
            raise RuntimeError("Call prepare_refit_info before streaming HF weights")
        index = 0
        for name, tensor in self._weights(model, dtype):
            if index == len(self._expected):
                raise RuntimeError(
                    f"HF refit weight count mismatch at {index}: unexpected {name}"
                )
            spec = self._expected[index]
            actual = (name, (tensor.shape, tensor.dtype))
            if actual != spec:
                raise RuntimeError(
                    f"HF refit mismatch at {index}: expected {spec}, got {actual}"
                )
            yield name, tensor
            del tensor
            index += 1
        if index != len(self._expected):
            raise RuntimeError(
                f"HF refit weight count mismatch at {index}: missing {self._expected[index][0]}"
            )
