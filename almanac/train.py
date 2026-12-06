"""Train on simulations generated on the fly.

    python -m almanac.train --config configs/killtest_train.toml --out runs/kt1

Every step draws a fresh batch (cadence, star, companion, noise), so there is no
dataset to store and no way to overfit to one. The run checkpoints on a timer
and resumes from runs/<name>/last.pt, which is what makes 12-hour Kaggle
sessions workable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
import warnings
from pathlib import Path

import torch

from .features import FeatureConfig, Featurizer, n_global
from .network import ModelConfig, OrbitNet
from .scanlaw import ScanBank
from .simulate import NoiseConfig, PriorConfig, simulate

try:
    import tomllib
except ModuleNotFoundError:  # python < 3.11
    import tomli as tomllib


@dataclasses.dataclass
class TrainConfig:
    banks: list = dataclasses.field(default_factory=lambda: ["data/nsl_nside16.npz"])
    bank_weights: list = dataclasses.field(default_factory=lambda: [1.0])
    val_frac: float = 0.2
    split_seed: int = 0
    batch_size: int = 512
    steps: int = 40000
    lr: float = 3e-4
    warmup: int = 1000
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 0
    val_size: int = 4096
    val_every: int = 1000
    log_every: int = 50
    ckpt_minutes: float = 30.0
    max_minutes: float = 660.0
    amp: bool = True
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    features: FeatureConfig = dataclasses.field(default_factory=FeatureConfig)
    prior: PriorConfig = dataclasses.field(default_factory=PriorConfig)
    noise: NoiseConfig = dataclasses.field(default_factory=NoiseConfig)


def _fill(dc, d):
    for k, v in d.items():
        if not hasattr(dc, k):
            # an older checkpoint can carry fields that no longer exist; say so, don't die
            warnings.warn(f"ignoring unknown config field {type(dc).__name__}.{k}={v!r}")
            continue
        cur = getattr(dc, k)
        if dataclasses.is_dataclass(cur):
            _fill(cur, v)
        else:
            setattr(dc, k, tuple(v) if isinstance(cur, tuple) else v)
    return dc


def load_config(path=None, **overrides) -> TrainConfig:
    cfg = TrainConfig()
    if path:
        with open(path, "rb") as fh:
            _fill(cfg, tomllib.load(fh))
    _fill(cfg, {k: v for k, v in overrides.items() if v is not None})
    return cfg


def config_from_dict(d) -> TrainConfig:
    return _fill(TrainConfig(), d)


class Simulator:
    """Mix of scan banks, split by sky region into train and validation parts."""

    def __init__(self, cfg: TrainConfig, device):
        self.cfg, self.device = cfg, device
        self.train, self.val = [], []
        for path in cfg.banks:
            tr, va = ScanBank.load(path).sky_split(cfg.val_frac, seed=cfg.split_seed)
            self.train.append(tr.to_torch(device))
            self.val.append(va.to_torch(device))
        w = torch.tensor(cfg.bank_weights[: len(cfg.banks)], dtype=torch.float64)
        self.weights = w / w.sum()
        self.featurize = Featurizer(cfg.features, device=device)

    def batch(self, n, generator, split="train", prior=None):
        """prior: swap in another PriorConfig, e.g. p_companion=0 for null systems."""
        banks = self.train if split == "train" else self.val
        counts = torch.distributions.Multinomial(n, probs=self.weights).sample().long().tolist() if len(banks) > 1 else [n]
        out = []
        for bank, k in zip(banks, counts):
            if k:
                out.append(simulate(k, bank, prior or self.cfg.prior, self.cfg.noise, generator=generator))
        if len(out) == 1:
            return out[0]
        return _concat(out)

    def featurized(self, n, generator, split="train"):
        b = self.batch(n, generator, split)
        return b, self.featurize(b.t, b.psi, b.f, b.w, b.sigma, b.mask)


def _concat(batches):
    """Concatenate batches whose padded lengths differ."""
    L = max(b.t.shape[1] for b in batches)

    def pad(x):
        return torch.nn.functional.pad(x, (0, L - x.shape[1]))

    first = batches[0]
    kw = {}
    for name in ("t", "psi", "f", "mask", "w", "sigma"):
        kw[name] = torch.cat([pad(getattr(b, name)) for b in batches])
    for name in ("has_companion", "log10_period", "ecc", "phi_p", "beta"):
        kw[name] = torch.cat([getattr(b, name) for b in batches])
    meta = {k: torch.cat([b.meta[k] for b in batches]) for k in first.meta}
    return type(first)(**kw, meta=meta)


def lr_at(step, cfg):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def evaluate(model, feats, batch, chunk=1024):
    model.eval()
    tot, n = {}, 0
    with torch.no_grad():
        for i in range(0, batch.t.shape[0], chunk):
            f = {k: v[i : i + chunk] for k, v in feats.items()}
            loss, parts = model.loss(f, batch.has_companion[i : i + chunk], batch.log10_period[i : i + chunk],
                                     batch.ecc[i : i + chunk], batch.phi_p[i : i + chunk])
            k = f["mask"].shape[0]
            for name, v in dict(loss=loss, **parts).items():
                tot[name] = tot.get(name, 0.0) + float(v) * k
            n += k
    model.train()
    return {k: v / n for k, v in tot.items()}


def save(path, model, opt, step, cfg, extra=None):
    tmp = Path(str(path) + ".tmp")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, config=dataclasses.asdict(cfg),
                    extra=extra or {}), tmp)
    tmp.replace(path)


def build_model(cfg: TrainConfig, device):
    """The network sized for this config's features (cleaning adds globals)."""
    cfg.model.n_global = n_global(cfg.features)
    return OrbitNet(cfg.model).to(device)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = config_from_dict(ck["config"])
    model = build_model(cfg, device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, ck


def train(cfg: TrainConfig, out_dir, device=None, log=print):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))

    torch.manual_seed(cfg.seed)
    sim = Simulator(cfg, device)
    model = build_model(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        log(f"resumed at step {step}")

    gval = torch.Generator(device=device).manual_seed(12345)
    val_batch, val_feats = sim.featurized(cfg.val_size, gval, split="val")
    gen = torch.Generator(device=device).manual_seed(cfg.seed * 1000003 + step)

    t_start = t_ckpt = time.time()
    best = math.inf
    logf = open(out / "log.jsonl", "a")
    model.train()
    while step < cfg.steps:
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        t0 = time.time()
        batch, feats = sim.featurized(cfg.batch_size, gen)
        t_sim = time.time() - t0
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss, parts = model.loss(feats, batch.has_companion, batch.log10_period, batch.ecc, batch.phi_p)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if torch.isfinite(gnorm):
            scaler.step(opt)
        scaler.update()
        step += 1

        if step % cfg.log_every == 0:
            rec = dict(step=step, loss=float(loss), **{k: float(v) for k, v in parts.items()}, lr=lr_at(step, cfg),
                       gnorm=float(gnorm), t_sim=t_sim, t_step=time.time() - t0,
                       minutes=(time.time() - t_start) / 60)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        if step % cfg.val_every == 0 or step == cfg.steps:
            v = evaluate(model, val_feats, val_batch)
            logf.write(json.dumps(dict(step=step, val=v)) + "\n")
            logf.flush()
            log(f"step {step} val " + " ".join(f"{k}={x:.4f}" for k, x in v.items()))
            if v["loss"] < best:
                best = v["loss"]
                save(out / "best.pt", model, opt, step, cfg, dict(val=v))
        minutes = (time.time() - t_start) / 60
        if (time.time() - t_ckpt) / 60 > cfg.ckpt_minutes:
            save(last, model, opt, step, cfg)
            t_ckpt = time.time()
        if minutes > cfg.max_minutes:
            log(f"time budget reached at step {step}")
            break
    save(last, model, opt, step, cfg)
    logf.close()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", type=int, dest="batch_size")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-minutes", type=float, dest="max_minutes")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, steps=a.steps, batch_size=a.batch_size, seed=a.seed, max_minutes=a.max_minutes)
    train(cfg, a.out, a.device)


if __name__ == "__main__":
    main()
