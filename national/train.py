"""Fit regional models on the CPU. Save numeric arrays only."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .model import KINDS, Column, crps
from .panel import SEED, build, profile

WEIGHTS = Path("models")
SEEDS = (SEED, SEED + 1, SEED + 2)
BATCH = 2048


def restore(kind, region, seed):
    with np.load(WEIGHTS / f"{kind}-{region}-{seed}.npz") as params:
        net = Column(params["encoder.0.weight"].shape[1], kind)
        net.load_state_dict({key: torch.from_numpy(params[key]) for key in params.files})
    return net.eval()


def fit(data, train, valid, kind, seed):
    torch.manual_seed(seed)
    net = Column(data[0].shape[1], kind)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    best = float("inf")
    history = []
    start = perf_counter()
    for epoch in range(1, 31):
        net.train()
        for idx in train[torch.randperm(len(train))].split(BATCH):
            optimizer.zero_grad()
            loss = crps(*net(data[0][idx], data[1][idx]), data[2][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            preds = [net(data[0][idx], data[1][idx]) for idx in valid.split(BATCH)]
            score = crps(*(torch.cat(x) for x in zip(*preds)), data[2][valid]).item()
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation score")
        history.append(
            {"epoch": epoch, "validation_crps": score, "seconds": perf_counter() - start}
        )
        if score < best:
            best = score
            choice = epoch
            params = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
        if epoch - choice >= 5:
            break
    return params, pd.DataFrame(history).assign(selected=lambda frame: frame.epoch == choice)


def tensor_data(panel):
    target = np.concatenate([panel.observed, profile(panel.observed)[..., None]], axis=-1)
    return tuple(map(torch.from_numpy, (panel.history, panel.forecast, target)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=KINDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    WEIGHTS.mkdir(exist_ok=True)
    panel = build()
    data = tensor_data(panel)
    for kind in [args.kind] if args.kind else KINDS:
        logs = []
        for region, train, valid, _ in panel.folds():
            for seed in SEEDS:
                params, log = fit(
                    data, torch.from_numpy(train), torch.from_numpy(valid), kind, seed
                )
                np.savez(WEIGHTS / f"{kind}-{region}-{seed}.npz", **params)
                logs.append(
                    log.assign(region=region, seed=seed, train=len(train), valid=len(valid))
                )
                print(
                    kind,
                    region,
                    seed,
                    log.validation_crps.min(),
                    len(log),
                    round(log.seconds.max(), 2),
                    flush=True,
                )
        pd.concat(logs).to_csv(WEIGHTS / f"{kind}.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
