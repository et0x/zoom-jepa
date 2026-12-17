"""Local pre-flight unit tests for Track W5 (`FourRoom Distractors`) QuasimetricLocalCostModel."""

from __future__ import annotations

import torch

from zoom_jepa.fourroom_runner import QuasimetricLocalCostModel
from zoom_jepa.models import QuasimetricStepDistance


def test_quasimetric_local_cost_model_differentiable_frozen() -> None:
    class _DummyL1(torch.nn.Module):
        level = 1

        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.eye(16), requires_grad=False)

        def encode(self, d: dict) -> dict:
            b = d["pixels"].shape[0]
            return {"embed_0": torch.ones(b, 1, 16)}

        def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
            # action_candidates: [B, S, H, 16]
            b, s, h, d = action_candidates.shape
            z0 = torch.zeros(b, s, 1, d)
            preds = torch.cat([z0, torch.cumsum(action_candidates @ self.w, dim=2)], dim=2)
            out = dict(info_dict)
            out["predicted_embed_0"] = preds
            return out

    l1 = _DummyL1().eval()
    qm = QuasimetricStepDistance(latent_dim=16, hidden_dim=32, n_blocks=1, rev_leak=0.05).eval()
    qm.requires_grad_(False)
    cm = QuasimetricLocalCostModel(l1, qm)

    for goal_shape in ((5, 7, 1, 16), (5, 1, 1, 16), (5, 1, 16), (5, 16)):
        actions = torch.randn(5, 7, 4, 16, requires_grad=True)
        info = {"goal_embed_0": torch.ones(*goal_shape), "cost_last_n": 2}
        costs = cm.get_cost(info, actions)
        assert costs.shape == (5, 7)
        assert costs.requires_grad
        costs.sum().backward()
        assert actions.grad is not None and float(actions.grad.abs().sum().item()) > 0.0
        for p in qm.parameters():
            assert p.grad is None

    # Also test bare Flat LeWM call without pre-computed goal_embed_0!
    actions_flat = torch.randn(5, 7, 4, 16, requires_grad=True)
    info_flat = {"goal": torch.zeros(5, 7, 1, 3, 8, 8), "action": torch.zeros(5, 7, 1, 2), "cost_last_n": 2}
    costs_flat = cm.get_cost(info_flat, actions_flat)
    assert costs_flat.shape == (5, 7) and costs_flat.requires_grad
    costs_flat.sum().backward()
    assert actions_flat.grad is not None and float(actions_flat.grad.abs().sum().item()) > 0.0
    for p in qm.parameters():
        assert p.grad is None
