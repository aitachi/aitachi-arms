"""Select a LoRA candidate, fit RL Token, and train an offline residual BC head."""
import argparse
import json
import subprocess
import sys

import numpy as np
import torch

from piper_openpi import BASE, experiment_config, read_sources
from rl_token import TokenAutoencoder
from rlt_agent import ResidualActor


def transform(values, stats):
    lo = torch.as_tensor(stats.q01, device=values.device, dtype=values.dtype)
    hi = torch.as_tensor(stats.q99, device=values.device, dtype=values.dtype)
    return 2 * (values - lo) / (hi - lo + 1e-6) - 1


def undo(values, stats):
    lo = torch.as_tensor(stats.q01, device=values.device, dtype=values.dtype)
    hi = torch.as_tensor(stats.q99, device=values.device, dtype=values.dtype)
    return (values + 1) / 2 * (hi - lo + 1e-6) + lo


def records(root, source, token, states, actions, device):
    states_ref, acts_ref, expert_target = [], [], []
    with np.load(root / f"{source}.npz") as data:
        for i in range(0, len(data["state"]), 4):
            sl = slice(i, i + 4)
            hidden = torch.as_tensor(data["embeddings"][sl], device=device, dtype=torch.float32)
            mask = torch.as_tensor(data["masks"][sl], device=device)
            proprio = torch.as_tensor(data["state"][sl], device=device)
            reference = torch.as_tensor(data["reference"][sl, :5], device=device, dtype=torch.float32)
            expert = torch.as_tensor(data["expert"][sl, :5], device=device)
            with torch.no_grad():
                value, _ = token.encode(hidden, mask)
            states_ref.append(torch.cat((value, transform(proprio, states)), dim=1))
            acts_ref.append(transform(reference, actions).flatten(1))
            expert_target.append(transform(expert, actions).flatten(1))
    return tuple(torch.cat(x) for x in (states_ref, acts_ref, expert_target))


def measure(candidate, expert, stats):
    diff = undo(candidate.view(-1, 5, 7), stats) - undo(expert.view(-1, 5, 7), stats)
    return {"normalized_mae": float((candidate - expert).abs().mean().cpu()),
            "joint_mae_rad": float(diff[:, :, :6].abs().mean().cpu()),
            "gripper_mae_m": float(diff[:, :, 6].abs().mean().cpu())}


def train_residual(cfg, root, holdout, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    snapshot = torch.load(root / "rl-token.pt", map_location=device, weights_only=True)
    token = TokenAutoencoder(snapshot["hidden"], snapshot["length"]).to(device)
    token.load_state_dict(snapshot["state_dict"])
    token.eval().requires_grad_(False)
    norm = cfg.data.create(cfg.assets_dirs, cfg.model).norm_stats
    groups = [records(root, source, token, norm["state"], norm["actions"], device)
              for source in read_sources() if source != holdout]
    x, ref, expert = (torch.cat(parts) for parts in zip(*groups, strict=True))
    x_valid, ref_valid, expert_valid = records(root, holdout, token, norm["state"], norm["actions"], device)
    actor = ResidualActor(x.shape[1], ref.shape[1], torch.full((ref.shape[1],), .15)).to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    epoch_loss = []
    for epoch in range(30):
        permutation = torch.randperm(len(x), device=device)
        batches = []
        for idx in permutation.split(16):
            estimate = actor(x[idx], ref[idx], dropout=True)
            loss = torch.nn.functional.smooth_l1_loss(estimate, expert[idx], beta=.1)
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            batches.append(float(loss.detach().cpu()))
        epoch_loss.append(float(np.mean(batches)))
    actor.eval()
    with torch.no_grad():
        candidate = actor(x_valid, ref_valid)
        displacement = (candidate - ref_valid).abs()
        result = {
            "holdout": holdout, "training_windows": len(x), "validation_windows": len(x_valid),
            "reference": measure(ref_valid, expert_valid, norm["actions"]),
            "offline_residual_bc": measure(candidate, expert_valid, norm["actions"]),
            "residual_saturation_fraction": float((displacement > .145).float().mean().cpu()),
            "loss_first": epoch_loss[0], "loss_final": epoch_loss[-1],
            "assessment": "open-loop action error on matched holdout samples; no online rollouts",
        }
    torch.save({"state_dict": actor.state_dict(), "input_dim": x.shape[1], "chunk_dim": ref.shape[1],
                "holdout": holdout, "chunk_steps": 5}, root / "offline-residual-bc.pt")
    (root / "offline-bc-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Offline residual BC:", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=199)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--candidate", action="append")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()
    holdout = read_sources()[-1]
    candidates = {}
    for run in args.candidate or ("original", "augmented"):
        cfg = experiment_config(run, holdout, max(args.step + 1, 3), args.seed)
        path = cfg.checkpoint_dir / "holdout-metrics.json"
        if path.exists():
            candidates[run] = json.loads(path.read_text())
    assert candidates, "No valid LoRA holdout metrics available"
    selected = min(candidates, key=lambda item: candidates[item]["normalized_mae"])
    selection = {"objective": "lowest normalized_mae on the source-group validation recording",
                 "selected": selected, "candidates": candidates, "checkpoint_number": args.step}
    selection_path = BASE / ("lora-extended-selection.json" if args.candidate else "lora-selection.json")
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    print("LoRA selection:", json.dumps(selection), flush=True)
    for stage in ("cache", "token"):
        subprocess.run([sys.executable, str(BASE / "rl_token.py"), "--run", selected, "--step", str(args.step),
                        "--stage", stage, "--seed", str(args.seed), "--holdout", holdout,
                        "--frames", str(args.frames), "--epochs", str(args.epochs)], check=True)
    cfg = experiment_config(selected, holdout, max(args.step + 1, 3), args.seed)
    train_residual(cfg, BASE / "rlt" / selected / str(args.step), holdout, args.seed)
    if not args.skip_base:
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, str(BASE / "piper_openpi.py"), "--run", "base", "--evaluate-base",
                        "--holdout", holdout, "--seed", str(args.seed)], check=True)


if __name__ == "__main__":
    main()
