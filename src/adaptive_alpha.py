from __future__ import annotations

from typing import Any

import torch
from torch import nn


ALPHA_VALUES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
TOP_K = 10


def input_dim_for_top_k(top_k: int) -> int:
    return int(top_k) * 2 + 4 + 4


class TopLogitAlphaPolicy(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_actions: int,
        depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        current_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, num_actions))
        self.network = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(states)


def resolve_device(device_name: str | None) -> torch.device:
    if device_name and device_name != "auto":
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def state_from_record(record: dict[str, Any], *, relative: bool, top_k: int) -> list[float]:
    fg_top = [float(value) for value in record["fg_topk_logits"][: int(top_k)]]
    bg_top = [float(value) for value in record["bg_topk_logits"][: int(top_k)]]
    fg_class = [float(value) for value in record["fg_logits"]]
    bg_class = [float(value) for value in record["bg_logits"]]
    matrix = record["top1_cross_logits_2x2"]
    cross = [
        float(matrix[0][0]),
        float(matrix[0][1]),
        float(matrix[1][0]),
        float(matrix[1][1]),
    ]
    if relative:
        fg_anchor = fg_top[0]
        bg_anchor = bg_top[0]
        fg_top = [value - fg_anchor for value in fg_top]
        bg_top = [value - bg_anchor for value in bg_top]
        fg_class = [value - fg_anchor for value in fg_class]
        bg_class = [value - bg_anchor for value in bg_class]
        cross = [
            cross[0] - fg_anchor,
            cross[1] - fg_anchor,
            cross[2] - bg_anchor,
            cross[3] - bg_anchor,
        ]
    return fg_top + bg_top + cross + fg_class + bg_class


def load_toplogit_policy(checkpoint_path: str, device_name: str | None = "auto"):
    device = resolve_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    top_k = int(config.get("top_k", TOP_K))
    input_dim = int(config.get("input_dim", input_dim_for_top_k(top_k)))
    expected_input_dim = input_dim_for_top_k(top_k)
    if input_dim != expected_input_dim:
        raise ValueError(f"Unsupported policy input_dim={input_dim}; expected {expected_input_dim}.")

    alpha_values = [float(value) for value in checkpoint.get("alpha_values", ALPHA_VALUES)]
    hidden_dim = int(config.get("hidden_dim", 128))
    depth = int(config.get("depth", 2))
    dropout = float(config.get("dropout", 0.0))
    relative_state = bool(config.get("relative_state", True))

    policy = TopLogitAlphaPolicy(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_actions=len(alpha_values),
        depth=depth,
        dropout=dropout,
    )
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.to(device)
    policy.eval()
    return {
        "policy": policy,
        "device": device,
        "top_k": top_k,
        "alpha_values": alpha_values,
        "relative_state": relative_state,
        "config": config,
    }
