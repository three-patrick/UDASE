#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import os
import argparse


def load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu")

    # 兼容 .pt / .pt.tar
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def average_checkpoints(ckpt_paths, save_path, weights=None):

    assert len(ckpt_paths) > 0

    states = [load_state_dict(p) for p in ckpt_paths]

    # 权重（默认平均）
    if weights is None:
        weights = [1.0 / len(states)] * len(states)

    avg_state = {}

    for k in states[0].keys():

        vals = []
        for i, state in enumerate(states):
            if k not in state:
                continue
            v = state[k]

            # 只平均浮点
            if torch.is_floating_point(v):
                vals.append(v * weights[i])

        if len(vals) > 0:
            avg_state[k] = sum(vals)
        else:
            avg_state[k] = states[0][k]  # 非float直接用第一个

    torch.save(avg_state, save_path)

    print(f"✅ Averaged model saved to: {save_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="list of checkpoints")
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)

    args = parser.parse_args()

    average_checkpoints(
        ckpt_paths=args.checkpoints,
        save_path=args.output,
        weights=args.weights
    )