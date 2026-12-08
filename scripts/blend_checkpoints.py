"""Interpolate one SFT checkpoint with its RL descendant for evaluation."""

import argparse
import copy
import os

import torch

from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step, load_checkpoint, save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-tag", required=True)
    parser.add_argument("--rl-tag", required=True)
    parser.add_argument("--output-tag", required=True)
    parser.add_argument("--rl-weight", type=float, required=True)
    args = parser.parse_args()
    if not 0 <= args.rl_weight <= 1:
        parser.error("--rl-weight must be in [0, 1]")

    sft_dir = checkpoint_dir_of("sft", args.sft_tag)
    rl_dir = checkpoint_dir_of("rl", args.rl_tag)
    sft_step, rl_step = find_last_step(sft_dir), find_last_step(rl_dir)
    sft, _, sft_meta = load_checkpoint(sft_dir, sft_step, "cpu")
    rl, _, rl_meta = load_checkpoint(rl_dir, rl_step, "cpu")
    if sft_meta["model_config"] != rl_meta["model_config"] or sft.keys() != rl.keys():
        raise ValueError("SFT and RL checkpoints have different architectures")
    sft_stages = sft_meta["compute_ledger"]["stages"]
    rl_stages = rl_meta["compute_ledger"]["stages"]
    if rl_stages[:-1] != sft_stages or rl_stages[-1]["stage"] != "rl":
        raise ValueError("The RL checkpoint does not descend from this SFT checkpoint")

    merged = {}
    for name, before in sft.items():
        after = rl[name]
        if torch.is_floating_point(before):
            merged[name] = torch.lerp(before, after, args.rl_weight)
        else:
            if not torch.equal(before, after):
                raise ValueError(f"Non-floating tensor changed: {name}")
            merged[name] = before

    meta = copy.deepcopy(rl_meta)
    meta["weight_interpolation"] = {
        "sft": f"{args.sft_tag}:{sft_step}",
        "rl": f"{args.rl_tag}:{rl_step}",
        "rl_weight": args.rl_weight,
    }
    out = checkpoint_dir_of("rl", args.output_tag)
    if os.path.exists(out):
        raise FileExistsError(out)
    save_checkpoint(out, rl_step, merged, None, meta)


if __name__ == "__main__":
    main()
