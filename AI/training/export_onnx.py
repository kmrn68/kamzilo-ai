"""
Export trained checkpoints to ONNX for Unity Inference Engine.

    cd AI
    python -m training.export_onnx            # exports every models/*.pt

Each ONNX model has
    input   "obs"     float32 [1, 42]
    output  "logits"  float32 [1, 10]  policy logits (PPO) or Q-values (DQN)
    output  "value"   float32 [1, 1]   PPO: expected result in [-1, 1]; DQN: max Q
Unity masks illegal actions itself and takes the argmax (or samples).

The script checks the ONNX output against PyTorch with onnxruntime, and
copies the files to UnityGame/Assets/Resources/AI/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import numpy as np
import torch
import torch.nn as nn

from environment import game_rules as R

from .networks import ActorCritic, QNetwork


class DqnExport(nn.Module):
    def __init__(self, q: QNetwork):
        super().__init__()
        self.q = q

    def forward(self, obs):
        qv = self.q(obs)
        return qv, qv.max(dim=-1, keepdim=True).values


def export(ckpt_path: str, out_dir: str, unity_dir: str | None) -> str:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kind = ckpt["kind"]
    if kind == "ppo":
        net = ActorCritic()
        net.load_state_dict(ckpt["state_dict"])
        model = net
    else:
        q = QNetwork()
        q.load_state_dict(ckpt["state_dict"])
        model = DqnExport(q)
    model.eval()
    dummy = torch.zeros(1, R.OBS_DIM)
    path = os.path.join(out_dir, f"snake_ladder_{kind}.onnx")
    torch.onnx.export(model, (dummy,), path, input_names=["obs"], output_names=["logits", "value"],
                      opset_version=15, dynamo=False)

    # verify with onnxruntime on real game states
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    g = R.Game(rng=R.PyRng(123))
    g.advance()
    worst = 0.0
    while not g.done:
        obs = g.observe(g.current)[None, :]
        with torch.no_grad():
            ref = model(torch.from_numpy(obs))[0].numpy()
        got = sess.run(["logits"], {"obs": obs})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
        g.step(R.heuristic_policy(g, g.current))
        g.advance()
    print(f"{path}: max |torch - onnx| = {worst:.2e}")
    assert worst < 1e-4

    if unity_dir:
        os.makedirs(unity_dir, exist_ok=True)
        shutil.copy(path, unity_dir)
    return path


def write_board_config(out_dir: str) -> None:
    cfg = {"board_size": R.BOARD_SIZE, "ladders": R.LADDERS, "snakes": R.SNAKES,
           "card_cells": list(R.CARD_CELLS), "start_cards": list(R.START_CARDS),
           "max_cards_per_type": R.MAX_CARDS_PER_TYPE, "boost_steps": R.BOOST_STEPS,
           "trap_penalty": R.TRAP_PENALTY, "max_turns": R.MAX_TURNS,
           "obs_dim": R.OBS_DIM, "actions": list(R.ACTION_NAMES)}
    with open(os.path.join(out_dir, "board_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models")
    p.add_argument("--unity", default=os.path.join("..", "UnityGame", "Assets", "Resources", "AI"))
    a = p.parse_args()
    for ckpt in sorted(glob.glob(os.path.join(a.models, "*.pt"))):
        export(ckpt, a.models, a.unity)
    write_board_config(a.models)


if __name__ == "__main__":
    main()
