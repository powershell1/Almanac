"""Encoder + heads.

The posterior over (P, e, phi_p) is split as
    q(log P, e | x) * q(phi_p | log P, e, x)
The first factor is a conditional neural spline flow (zuko) on standardised
(log10 P, logit e). The second is a mixture of von Mises distributions, because
phi_p is an angle and a flow on an interval would put a seam at +-pi.

The classifier head gives the logit of "has a companion". Subtracting the
training prior log-odds turns it into a log Bayes factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import zuko

from .features import N_GLOBAL, N_PGRAM_CH, N_TOKEN

LOGP_SHIFT, LOGP_SCALE = 3.0, 1.5
LOGITE_SHIFT, LOGITE_SCALE = -1.5, 1.5
E_MIN, E_MAX = 1e-4, 0.99


def to_unconstrained(log10_period, ecc):
    e = ecc.clamp(E_MIN, E_MAX)
    z1 = (log10_period - LOGP_SHIFT) / LOGP_SCALE
    z2 = (torch.log(e) - torch.log1p(-e) - LOGITE_SHIFT) / LOGITE_SCALE
    return torch.stack([z1, z2], -1)


def from_unconstrained(z):
    log10_period = z[..., 0] * LOGP_SCALE + LOGP_SHIFT
    ecc = torch.sigmoid(z[..., 1] * LOGITE_SCALE + LOGITE_SHIFT)
    return log10_period, ecc


def log_jacobian(ecc):
    """log |dz / d(log10 P, e)|, to turn flow densities into densities on (log10 P, e)."""
    e = ecc.clamp(E_MIN, E_MAX)
    return -math.log(LOGP_SCALE) - math.log(LOGITE_SCALE) - torch.log(e) - torch.log1p(-e)


@dataclass
class ModelConfig:
    encoder: str = "transformer"  # or "deepsets"
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    n_time_freqs: int = 16
    pgram_bins: int = 256
    use_pgram: bool = True
    ctx_dim: int = 256
    flow_transforms: int = 6
    flow_hidden: int = 256
    flow_bins: int = 16
    vm_components: int = 8
    dropout: float = 0.0
    n_global: int = N_GLOBAL   # set from FeatureConfig by train.build_model


class TimeEmbedding(nn.Module):
    """sin/cos of 2 pi t / P_k for log-spaced P_k between 10 days and 20 years."""

    def __init__(self, n):
        super().__init__()
        periods_yr = torch.logspace(math.log10(10 / 365.25), math.log10(20.0), n)
        self.register_buffer("omega", 2 * math.pi / periods_yr)

    def forward(self, t_scaled):
        ph = (3.0 * t_scaled).unsqueeze(-1) * self.omega  # tokens carry t / 3
        return torch.cat([torch.sin(ph), torch.cos(ph)], -1)


class SetEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.time = TimeEmbedding(cfg.n_time_freqs)
        self.inp = nn.Sequential(
            nn.Linear(N_TOKEN + 2 * cfg.n_time_freqs, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_model)
        )
        if cfg.encoder == "transformer":
            layer = nn.TransformerEncoderLayer(
                cfg.d_model, cfg.n_heads, 4 * cfg.d_model, dropout=cfg.dropout, activation="gelu",
                batch_first=True, norm_first=True,
            )
            self.body = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        elif cfg.encoder == "deepsets":
            blocks = []
            for _ in range(cfg.n_layers):
                blocks += [nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 2 * cfg.d_model), nn.GELU(),
                           nn.Linear(2 * cfg.d_model, cfg.d_model)]
            self.body = nn.Sequential(*blocks)
        else:
            raise ValueError(cfg.encoder)
        self.query = nn.Parameter(torch.randn(1, 1, cfg.d_model) / math.sqrt(cfg.d_model))
        self.attn_pool = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, batch_first=True)
        self.norm = nn.LayerNorm(2 * cfg.d_model)

    def forward(self, tokens, mask):
        x = torch.cat([tokens, self.time(tokens[..., 0]) * mask.unsqueeze(-1)], -1)
        h = self.inp(x)
        if self.cfg.encoder == "transformer":
            h = self.body(h, src_key_padding_mask=~mask)
        else:
            h = h + self.body(h)
        h = h * mask.unsqueeze(-1)
        mean = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        q = self.query.expand(h.shape[0], -1, -1)
        att, _ = self.attn_pool(q, h, h, key_padding_mask=~mask, need_weights=False)
        return self.norm(torch.cat([mean, att.squeeze(1)], -1))


class PgramEncoder(nn.Module):
    """1-D conv over log-period bins. Shifts in log P are what aliases and
    harmonics look like, so convolution is the natural prior here."""

    def __init__(self, cfg: ModelConfig, out=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(N_PGRAM_CH, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 64, 5, padding=2, stride=2), nn.GELU(),
            nn.Conv1d(64, 64, 5, padding=2, stride=2), nn.GELU(),
            nn.Conv1d(64, 32, 3, padding=1), nn.GELU(),
        )
        n_out = 32 * math.ceil(math.ceil(cfg.pgram_bins / 2) / 2)
        self.head = nn.Sequential(nn.Linear(n_out, out), nn.GELU())

    def forward(self, pgram):
        h = self.net(pgram.transpose(1, 2))
        return self.head(h.flatten(1))


class VonMisesMixture(nn.Module):
    def __init__(self, ctx_dim, k, hidden=256):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(ctx_dim + 2, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 4 * k))

    def params(self, ctx, z):
        out = self.net(torch.cat([ctx, z], -1))
        logits, cx, sx, logk = out.split(self.k, -1)
        mu = torch.atan2(sx, cx)
        kappa = F.softplus(logk) + 1e-3
        return F.log_softmax(logits, -1), mu, kappa

    def log_prob(self, phi, ctx, z):
        logw, mu, kappa = self.params(ctx, z)
        # log I0(k) = log(i0e(k)) + k, stable for large k
        comp = kappa * (torch.cos(phi.unsqueeze(-1) - mu) - 1.0) - torch.log(torch.special.i0e(kappa)) - math.log(2 * math.pi)
        return torch.logsumexp(logw + comp, -1)

    def sample(self, ctx, z):
        logw, mu, kappa = self.params(ctx, z)
        idx = torch.distributions.Categorical(logits=logw).sample()
        mu = mu.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        kappa = kappa.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        phi = torch.distributions.VonMises(mu, kappa).sample()
        return torch.remainder(phi, 2 * math.pi)


class OrbitNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        self.encoder = SetEncoder(cfg)
        n_ctx_in = 2 * cfg.d_model + 64
        if cfg.use_pgram:
            self.pgram = PgramEncoder(cfg)
            n_ctx_in += 256
        self.glob = nn.Sequential(nn.Linear(cfg.n_global, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.ctx = nn.Sequential(nn.Linear(n_ctx_in, cfg.ctx_dim), nn.GELU(), nn.Linear(cfg.ctx_dim, cfg.ctx_dim))
        self.classifier = nn.Sequential(nn.GELU(), nn.Linear(cfg.ctx_dim, 1))
        self.flow = zuko.flows.NSF(
            features=2, context=cfg.ctx_dim, transforms=cfg.flow_transforms,
            hidden_features=(cfg.flow_hidden, cfg.flow_hidden), bins=cfg.flow_bins,
        )
        self.phase = VonMisesMixture(cfg.ctx_dim, cfg.vm_components)

    def context(self, feats):
        parts = [self.encoder(feats["tokens"], feats["mask"]), self.glob(feats["globals"])]
        if self.cfg.use_pgram:
            parts.append(self.pgram(feats["pgram"]))
        return self.ctx(torch.cat(parts, -1))

    def loss(self, feats, has_companion, log10_period, ecc, phi_p):
        ctx = self.context(feats).float()
        # splines and von Mises terms are touchy in half precision; keep the heads in fp32
        with torch.autocast(device_type=ctx.device.type, enabled=False):
            return self._head_loss(ctx, has_companion, log10_period, ecc, phi_p)

    def _head_loss(self, ctx, has_companion, log10_period, ecc, phi_p):
        logit = self.classifier(ctx).squeeze(-1)
        cls = F.binary_cross_entropy_with_logits(logit, has_companion.float())
        sel = has_companion.bool()
        if bool(sel.any()):
            z = to_unconstrained(log10_period[sel].float(), ecc[sel].float())
            c = ctx[sel]
            nll_flow = -self.flow(c).log_prob(z)
            nll_phase = -self.phase.log_prob(phi_p[sel].float(), c, z)
            nll = (nll_flow + nll_phase).mean()
        else:
            nll_flow = nll_phase = torch.zeros(1, device=ctx.device)
            nll = ctx.sum() * 0
        return cls + nll, dict(cls=cls.detach(), flow=nll_flow.mean().detach(), phase=nll_phase.mean().detach())

    @torch.no_grad()
    def sample(self, feats, n):
        """n posterior draws per star: dict of (B, n) tensors plus p_companion (B,)."""
        ctx = self.context(feats).float()
        p = torch.sigmoid(self.classifier(ctx).squeeze(-1))
        z = self.flow(ctx).sample((n,))  # (n, B, 2)
        c = ctx.unsqueeze(0).expand(n, -1, -1)
        phi = self.phase.sample(c, z)
        logp, ecc = from_unconstrained(z)
        return dict(log10_period=logp.T, ecc=ecc.T, phi_p=phi.T, p_companion=p)

    @torch.no_grad()
    def log_prob(self, feats, log10_period, ecc, phi_p):
        """log q(log10 P, e, phi_p | x) for (B, S) query points."""
        ctx = self.context(feats).float()
        z = to_unconstrained(log10_period, ecc).transpose(0, 1)  # (S, B, 2)
        lp = self.flow(ctx).log_prob(z)
        c = ctx.unsqueeze(0).expand(z.shape[0], -1, -1)
        lp = lp + self.phase.log_prob(phi_p.T, c, z)
        return (lp + log_jacobian(ecc.T)).T
