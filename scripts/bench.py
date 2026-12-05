"""Time the pieces: simulation, features, a training step, and posterior draws.

    python scripts/bench.py --config configs/killtest_train.toml --device cuda:0
"""

import argparse
import time

import torch

from almanac import posterior
from almanac.network import OrbitNet
from almanac.train import Simulator, load_config


def timed(fn, device, reps=5):
    fn()  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.time()
    for _ in range(reps):
        out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.time() - t0) / reps, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/killtest_train.toml")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--draws", type=int, default=1000)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    cfg = load_config(a.config, batch_size=a.batch_size)
    sim = Simulator(cfg, dev)
    g = torch.Generator(device=dev).manual_seed(0)
    B = cfg.batch_size

    t_sim, b = timed(lambda: sim.batch(B, g), dev)
    t_feat, feats = timed(lambda: sim.featurize(b.t, b.psi, b.f, b.w, b.sigma, b.mask), dev)

    model = OrbitNet(cfg.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def step():
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            loss, _ = model.loss(feats, b.has_companion, b.log10_period, b.ecc, b.phi_p)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss

    t_step, _ = timed(step, dev)
    n_inf = min(B, 256)
    data = tuple(x[:n_inf] for x in (b.t, b.psi, b.f, b.w, b.sigma, b.mask))
    model.eval()

    def infer():
        f = sim.featurize(*data)
        return posterior.posterior(model, f, data, n_samples=a.draws, linear_chunk=16)

    t_inf, _ = timed(infer, dev, reps=2)
    n_params = sum(p.numel() for p in model.parameters())
    mem = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
    print(f"device={dev} batch={B} params={n_params / 1e6:.2f}M max_len={b.t.shape[1]}")
    print(f"simulate {t_sim * 1e3:.1f} ms | features {t_feat * 1e3:.1f} ms | train step {t_step * 1e3:.1f} ms "
          f"| total {(t_sim + t_feat + t_step):.3f} s/step -> {B / (t_sim + t_feat + t_step):.0f} systems/s")
    print(f"inference ({a.draws} draws, features + flow + linear): {t_inf / n_inf * 1e3:.2f} ms per source")
    print(f"peak GPU memory {mem:.2f} GiB")


if __name__ == "__main__":
    main()
