

from __future__ import annotations

from pathlib import Path

import torch

from .dataset_patch_v2_3_provider import PROVIDERS, ProviderAwarePatchRefinerDataset


class ConservativeProviderPatchDataset(ProviderAwarePatchRefinerDataset):


    def __init__(self, manifest: str | Path, image_size: int = 512, split: str | None = None, provider: str | None = None) -> None:
        super().__init__(manifest=manifest, image_size=image_size, split=split, provider=provider)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        item = super().__getitem__(idx)
        provider_name = str(item["provider_name"])
        provider_index = PROVIDERS.index(provider_name) if provider_name in PROVIDERS else 0
        item["provider_index"] = torch.tensor(provider_index, dtype=torch.long)
        return item
