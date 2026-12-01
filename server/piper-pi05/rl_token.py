"""Offline representation stage for an OpenPI RL Token experiment."""
import argparse
import json

from piper_openpi import BASE, PiperDataset, experiment_config, read_sources

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def cache_features(args, checkpoint, root):
    import jax
    import jax.numpy as jnp
    from openpi.models.model import Observation, preprocess_observation
    from openpi.models.pi0 import make_attn_mask
    from openpi.policies.policy_config import create_trained_policy

    def prefix(net, obs):
        obs = preprocess_observation(None, obs, train=False)
        tokens, valid, causal = net.embed_prefix(obs)
        (features, _), _ = net.PaliGemma.llm(
            [tokens, None], mask=make_attn_mask(valid, causal), positions=jnp.cumsum(valid, axis=1) - 1,
        )
        return features.astype(jnp.float16), valid

    actor = create_trained_policy(args.cfg, checkpoint, sample_kwargs={"num_steps": 10})
    # Bind the pure prefix method to the same frozen model and transforms as the reference policy.
    from flax import nnx
    model_def, state = nnx.split(actor._model)
    run_prefix = jax.jit(lambda frozen, observation: prefix(nnx.merge(model_def, frozen), observation))

    for source in read_sources():
        out = root / f"{source}.npz"
        if out.exists():
            continue
        dataset = PiperDataset([source], (0,))
        positions = np.unique(np.linspace(0, len(dataset) - 1, args.frames).astype(int))
        hidden, masks, states, actions, references, frames = [], [], [], [], [], []
        for index in positions:
            data = dataset.raw(int(index))
            target = data.pop("actions")
            inputs = actor._input_transform(jax.tree.map(lambda x: x, data))
            obs = Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs))
            features, mask = run_prefix(state, obs)
            # Drop the fully masked camera and retain the at-most-64 text
            # positions. Proprioception is also cached for the control head.
            features = np.asarray(features[0])
            mask = np.asarray(mask[0])
            image_tokens = (len(mask) - args.cfg.model.max_token_len) // 3
            keep = np.r_[np.arange(2 * image_tokens), np.arange(3 * image_tokens, len(mask))]
            assert mask[:2 * image_tokens].all() and not mask[2 * image_tokens:3 * image_tokens].any()
            result = actor.infer(data)["actions"]
            assert np.isfinite(features[keep]).all() and np.isfinite(result).all()
            hidden.append(features[keep])
            masks.append(mask[keep])
            states.append(data["state"])
            actions.append(target)
            references.append(result)
            frames.append(dataset.catalog[int(index)][2])
        temp = out.with_suffix(".part")
        with temp.open("wb") as stream:
            np.savez(stream, embeddings=np.stack(hidden), masks=np.stack(masks),
                     state=np.stack(states), expert=np.stack(actions),
                     reference=np.stack(references), frame=np.asarray(frames))
        temp.rename(out)
        print(f"Cached {len(positions)} frozen π0.5 prefix features for {source}", flush=True)


class TokenAutoencoder(nn.Module):
    def __init__(self, hidden, length, width=192):
        super().__init__()
        self.project = nn.Linear(hidden, width)
        self.positions = nn.Parameter(torch.randn(length, width) * .01)
        self.token = nn.Parameter(torch.randn(1, 1, width) * .02)
        encoder = nn.TransformerEncoderLayer(width, 6, 4 * width, dropout=.1,
                                             batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder, 2, enable_nested_tensor=False)
        decoder = nn.TransformerEncoderLayer(width, 6, 4 * width, dropout=.1,
                                             batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(decoder, 2, enable_nested_tensor=False)
        self.reconstruct = nn.Linear(width, hidden)
        self.register_buffer("causal", torch.triu(torch.ones(length, length, dtype=torch.bool), 1))

    def encode(self, features, valid):
        projected = self.project(features)
        query = self.token.expand(features.shape[0], 1, -1)
        prefix = torch.cat((projected + self.positions, query), dim=1)
        invalid = torch.cat((~valid, torch.zeros_like(valid[:, :1])), dim=1)
        return self.encoder(prefix, src_key_padding_mask=invalid)[:, -1], projected

    def forward(self, features, valid, zero_token=False):
        token, projected = self.encode(features, valid)
        if zero_token:
            token = torch.zeros_like(token)
        decoder_input = torch.cat((token[:, None], projected[:, :-1]), dim=1) + self.positions
        invalid = torch.cat((torch.zeros_like(valid[:, :1]), ~valid[:, :-1]), dim=1)
        decoded = self.decoder(decoder_input, mask=self.causal, src_key_padding_mask=invalid)
        return self.reconstruct(decoded)


def load_data(files):
    features, masks = [], []
    for path in files:
        with np.load(path) as array:
            features.append(torch.from_numpy(array["embeddings"]))
            masks.append(torch.from_numpy(array["masks"]))
    return TensorDataset(torch.cat(features), torch.cat(masks))


def reconstruct(args, root):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    training = load_data([root / f"{record}.npz" for record in read_sources() if record != args.holdout])
    validation = load_data([root / f"{args.holdout}.npz"])
    n, hidden = training.tensors[0].shape[1:]
    net = TokenAutoencoder(hidden, n).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01)
    train_set = DataLoader(training, batch_size=8, shuffle=True)
    validation_set = DataLoader(validation, batch_size=8)
    metrics = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        observed = []
        for embedding, valid in train_set:
            embedding, valid = embedding.to(device).float(), valid.to(device)
            loss = ((net(embedding, valid) - embedding).square().mean(-1) * valid).sum() / valid.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            assert torch.isfinite(loss)
            observed.append(float(loss.detach().cpu()))
        net.eval()
        evaluation = []
        with torch.no_grad():
            for embedding, valid in validation_set:
                embedding, valid = embedding.to(device).float(), valid.to(device)
                def mse(estimate):
                    return float((((estimate - embedding).square().mean(-1) * valid).sum() / valid.sum()).cpu())
                evaluation.append((mse(net(embedding, valid)), mse(net(embedding, valid, zero_token=True))))
        mean_val, zero = np.mean(evaluation, axis=0)
        row = {"epoch": epoch, "train_mse": float(np.mean(observed)), "validation_mse": float(mean_val),
               "zero_token_validation_mse": float(zero), "validation_source": args.holdout}
        metrics.append(row)
        print(json.dumps(row), flush=True)
        if mean_val < best:
            best = float(mean_val)
            torch.save({"state_dict": net.state_dict(), "hidden": hidden, "length": n,
                        "epoch": epoch, "validation_mse": best}, root / "rl-token.pt")
    (root / "token-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--holdout")
    p.add_argument("--stage", choices=("cache", "token"), required=True)
    args = p.parse_args()
    args.holdout = args.holdout or read_sources()[-1]
    args.cfg = experiment_config(args.run, args.holdout, max(args.step + 1, 3), args.seed)
    root = BASE / "rlt" / args.run / str(args.step)
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "cache":
        cache_features(args, args.cfg.checkpoint_dir / str(args.step), root)
    else:
        reconstruct(args, root)


if __name__ == "__main__":
    main()
