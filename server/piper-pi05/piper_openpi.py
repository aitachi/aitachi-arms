import argparse
import dataclasses
import importlib.util
import json
import logging
import os
from pathlib import Path
import sqlite3

BASE = Path(__file__).resolve().parent
REPO = BASE.parent / "openpi05"
DATASET = BASE / "dataset"
CACHE = BASE.parent / "openpi05-cache"
CHECKPOINT = CACHE / "checkpoints" / "pi05_libero"
os.environ.setdefault("OPENPI_DATA_HOME", str(CACHE))
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("WANDB_MODE", "disabled")

import cv2
from flax import nnx
import numpy as np

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.shared import nnx_utils, normalize
from openpi.training import config, data_loader, optimizer, weight_loaders

ASSET_ID = "piper-brown-block"
HORIZON = 10


class PiperDataset:
    def __init__(self, sources, variants):
        self.manifest = json.loads((DATASET / "manifest.json").read_text())
        task = json.loads((BASE / "task.json").read_text())
        self.prompt = os.environ.get("PIPER_TASK", task["prompt"])
        self.files = {}
        self.catalog = []
        self.connections = {}
        for source in sources:
            with np.load(DATASET / source / "labels.npz") as arrays:
                self.files[source] = {k: arrays[k] for k in arrays.files}
            self.catalog.extend((source, variant, int(i)) for variant in variants
                                for i in self.files[source]["window_starts"])

    def __len__(self):
        return len(self.catalog)

    def raw(self, index):
        source, variant, frame = self.catalog[index]
        if source not in self.connections:
            uri = (DATASET / source / "rgb.sqlite3").as_uri() + "?mode=ro&immutable=1"
            self.connections[source] = sqlite3.connect(uri, uri=True)
        row = self.connections[source].execute(
            "SELECT base, wrist FROM rgb WHERE variant=? AND frame=?", (variant, frame)
        ).fetchone()
        if row is None:
            raise IndexError((source, variant, frame))
        def decode(payload):
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == (224, 224, 3)
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        base, wrist = map(decode, row)
        arrays = self.files[source]
        return {
            "state": arrays["state"][frame].copy(),
            "actions": arrays["action"][frame:frame + HORIZON].copy(),
            "image": {"base_0_rgb": base, "left_wrist_0_rgb": wrist,
                      "right_wrist_0_rgb": np.zeros_like(base)},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
            "prompt": self.prompt,
        }

    def __getitem__(self, index):
        return self.raw(index.__index__())


@dataclasses.dataclass(frozen=True)
class PiperOutputs(transforms.DataTransformFn):
    def __call__(self, data):
        return {"actions": data["actions"][..., :7]}


@dataclasses.dataclass(frozen=True)
class PiperDataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=transforms.Group(outputs=[PiperOutputs()]),
            model_transforms=config.ModelTransformFactory()(model_config),
        )


def piper_model():
    return Pi0Config(pi05=True, action_horizon=HORIZON, action_expert_variant="gemma_300m_lora",
                     discrete_state_input=True, max_token_len=64)


def read_sources():
    raw_manifest = json.loads((DATASET / "manifest.json").read_text())
    return [row["id"] for row in raw_manifest["recordings"]]


def write_normalization(sources, path):
    original = PiperDataset(sources, (0,))
    stats = {}
    for label, field in (("state", "state"), ("actions", "action")):
        values = np.concatenate([entry[field] for entry in original.files.values()]).astype(np.float64)
        low, high = np.quantile(values, [.01, .99], axis=0)
        assert np.all(high > low), (label, low, high)
        stats[label] = normalize.NormStats(mean=values.mean(0), std=values.std(0), q01=low, q99=high)
    normalize.save(path / ASSET_ID, stats)


def experiment_config(name, holdout, steps, seed, batch_size=1):
    stats_dir = BASE / "assets" / f"holdout-{holdout}"
    sources = [item for item in read_sources() if item != holdout]
    write_normalization(sources, stats_dir)
    return config.TrainConfig(
        name="pi05_piper_rank32",
        exp_name=name,
        model=piper_model(),
        data=PiperDataConfig(repo_id=ASSET_ID, assets=config.AssetsConfig(assets_dir=str(stats_dir), asset_id=ASSET_ID)),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(CHECKPOINT / "params")),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")),
        ema_decay=None,
        batch_size=batch_size,
        seed=seed,
        num_workers=0,
        num_train_steps=steps,
        log_interval=min(10, steps),
        save_interval=max(steps, 1),
        checkpoint_base_dir=str(BASE / "checkpoints"),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=min(20, steps // 3),
                                                 peak_lr=3e-5, decay_steps=steps, decay_lr=3e-6),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        wandb_enabled=False,
    )


def upstream_train(cfg, dataset):
    def create_dataset(data_cfg, action_horizon, model_cfg):
        assert data_cfg.repo_id == ASSET_ID
        assert action_horizon == HORIZON and model_cfg == cfg.model
        return dataset
    data_loader.create_torch_dataset = create_dataset
    spec = importlib.util.spec_from_file_location("openpi_upstream_train", REPO / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(cfg)


def evaluate(cfg, holdout, step, count):
    from openpi.policies.policy_config import create_trained_policy

    dataset = PiperDataset([holdout], (0,))

    if step is None:
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, action_expert_variant="gemma_300m"))
        checkpoint = CHECKPOINT
        options = {"norm_stats": cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats}
    else:
        checkpoint = cfg.checkpoint_dir / str(step)
        options = {}
    # OpenPI casts all checkpoint arrays to bfloat16, including adapters,
    # for inference. Use its standard preprocessing and checkpoint loading.
    actor = create_trained_policy(cfg, checkpoint, sample_kwargs={"num_steps": 10}, **options)
    starts = np.unique(np.linspace(0, len(dataset) - 1, min(count, len(dataset))).astype(int))
    errors = []
    for index in starts:
        row = dataset.raw(int(index))
        expected = row.pop("actions")
        predicted = actor.infer(row)["actions"]
        assert predicted.shape == expected.shape and np.isfinite(predicted).all()
        errors.append((predicted - expected).astype(np.float64))
    error = np.concatenate(errors)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    stats = data_config.norm_stats["actions"]
    normalized_error = error * 2 / (stats.q99 - stats.q01 + 1e-6)
    return {"holdout": holdout, "sampled_windows": len(starts),
            "normalized_mae": float(np.mean(np.abs(normalized_error))),
            "joint_mae_rad": np.mean(np.abs(error[:, :6]), axis=0).tolist(),
            "gripper_mae_m": float(np.mean(np.abs(error[:, 6]))),
            "joint_rmse_rad": float(np.sqrt(np.mean(error[:, :6] ** 2))),
            "gripper_rmse_m": float(np.sqrt(np.mean(error[:, 6] ** 2)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--holdout")
    parser.add_argument("--mode", choices=("original", "augmented"), default="augmented")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--evaluate", type=int, metavar="CHECKPOINT_STEP")
    parser.add_argument("--evaluate-base", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--init-run")
    parser.add_argument("--init-step", type=int, default=199)
    args = parser.parse_args()
    assert args.steps >= 3 and args.batch_size >= 1
    sources = read_sources()
    holdout = args.holdout or sources[-1]
    assert holdout in sources
    cfg = experiment_config(args.run, holdout, args.steps, args.seed, args.batch_size)
    if args.init_run:
        initial = cfg.checkpoint_dir.parent / args.init_run / str(args.init_step) / "params"
        assert initial.is_dir(), initial
        cfg = dataclasses.replace(cfg, weight_loader=weight_loaders.CheckpointWeightLoader(str(initial)))
    logging.basicConfig(level=logging.INFO)
    if args.evaluate is not None or args.evaluate_base:
        result = evaluate(cfg, holdout, args.evaluate, 24)
        path = BASE / "base-holdout-metrics.json" if args.evaluate_base else cfg.checkpoint_dir / "holdout-metrics.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return
    dataset = PiperDataset([s for s in sources if s != holdout],
                           (0,) if args.mode == "original" else range(10))
    print(f"LoRA expert attn+FFN rank32 alpha32, batch={args.batch_size}, steps={args.steps}, "
          f"windows={len(dataset)}, mode={args.mode}, holdout={holdout}", flush=True)
    upstream_train(cfg, dataset)


if __name__ == "__main__":
    main()
