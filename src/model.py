"""The Branch C model: predict dG and sigma, conditions in closed form.

Phase 0 retired the thermodynamic decomposition (PHASE0B_FINDINGS §10), so the
six heads of the original design collapse to what the data can identify:

  dG        binding free energy at the observed temperature -> pKi
  log_var   heteroscedastic uncertainty (the contribution now)
  pKa1/pKa2 Dixon-Webb pH layer, applied only where pH was measured
  b_t       per-enzyme random intercept, solved in closed form (component 3)

The encoder is deliberately featurization-agnostic: it takes a protein vector
and a ligand vector, so the cheap CPU features in features.py can be swapped
for frozen ESM-2 / ChemBERTa embeddings without touching this file.

Branch C puts temperature in as an *input feature* rather than through van 't
Hoff, because the 283 multi-temperature pairs cannot identify dH0 and dS0. The
pH layer survives as closed-form physics, gated on the audit's measured pH
spread.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import physics as P
# Component 3's closed form lives in itc_model and is imported, not restated.
# hier.py holds the kernel-ridge version used by the CA IX curve; these two are
# the neural ones. One definition each, per that module's own argument.
from itc_model import loo_intercepts, shrunk_intercepts

LN10 = math.log(10.0)


def mlp(d_in: int, d_out: int, hidden: int, depth: int = 2, dropout: float = 0.1):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class KiModel(nn.Module):
    """Configurable along the ablation ladder.

    use_conditions  concatenate (T, pH) as input features        -> model B
    heteroscedastic emit log_var and train an NLL                 -> model C/D
    use_pH_layer    route pH through Dixon-Webb instead of as a feature -> E
    n_enz           >0 adds the per-enzyme random intercept     -> component 3
    """

    def __init__(
        self,
        d_protein: int,
        d_ligand: int,
        hidden: int = 512,
        proj: int = 256,
        dropout: float = 0.1,
        use_conditions: bool = True,
        heteroscedastic: bool = True,
        use_pH_layer: bool = False,
        n_enz: int = 0,
        lam_enz: float = 30.0,
    ):
        super().__init__()
        self.use_conditions = use_conditions
        self.heteroscedastic = heteroscedastic
        self.use_pH_layer = use_pH_layer

        # Per-enzyme random intercept. NOT an nn.Parameter: it is the closed-
        # form posterior mean b_t = sum_i r_i / (n_t + lam), re-solved from the
        # residuals between gradient steps. Gradient descent on a free
        # per-enzyme bias would happily drive a one-row enzyme onto its own
        # label; the shrinkage estimator cannot, and at n_t = 0 it is exactly
        # 0, so a held-out enzyme falls back to the pooled prediction. That
        # zero is the property the cold-isozyme split turns on.
        self.n_enz = int(n_enz)
        self.lam_enz = float(lam_enz)
        self.register_buffer("enz_b", torch.zeros(max(self.n_enz, 1)))
        self.register_buffer("enz_n", torch.zeros(max(self.n_enz, 1)))

        self.prot = nn.Sequential(nn.Linear(d_protein, proj), nn.LayerNorm(proj),
                                  nn.GELU())
        self.lig = nn.Sequential(nn.Linear(d_ligand, proj), nn.LayerNorm(proj),
                                 nn.GELU())
        # conditions never enter the trunk when the pH layer is in use; that is
        # the organizing principle the project keeps from the original design
        d_cond = 2 if (use_conditions and not use_pH_layer) else 0
        self.trunk = mlp(2 * proj + d_cond, hidden, hidden, 2, dropout)

        self.head_mean = nn.Linear(hidden, 1)

        # The variance gets its OWN trunk, deliberately small. A linear head on
        # the mean's trunk cannot express input-dependent variance: the
        # representation was optimised to predict the mean, so sigma collapses
        # to nearly constant (measured span 1.17x, rho(sigma,|err|) = 0.03,
        # not even monotone - PHASE0B_FINDINGS §15). With its own branch sigma
        # has capacity, and freezing the mean path in stage 2 still protects
        # the mean from the variance escape hatch.
        if heteroscedastic:
            sig_hidden = max(hidden // 4, 64)
            self.sigma_trunk = mlp(2 * proj + d_cond, sig_hidden, sig_hidden,
                                   2, dropout)
            self.head_logvar = nn.Linear(sig_hidden, 1)
        else:
            self.sigma_trunk = None
            self.head_logvar = None
        if use_pH_layer:
            self.head_pka1 = nn.Linear(hidden, 1)
            self.head_pka2 = nn.Linear(hidden, 1)

        # start at the population mean with sigma ~ the known noise floor,
        # so early training is not dominated by a wild variance estimate
        nn.init.zeros_(self.head_mean.weight)
        nn.init.constant_(self.head_mean.bias, 6.9)
        if self.head_logvar is not None:
            nn.init.zeros_(self.head_logvar.weight)
            nn.init.constant_(self.head_logvar.bias, 2 * math.log(0.5))
        if use_pH_layer:
            # start near pKa1 = 5, pKa2 = 9, the typical enzyme bell curve
            for h, b in ((self.head_pka1, -0.5108),   # 2 + 8*sigmoid -> 5.0
                         (self.head_pka2, 3.4698)):   # softplus+0.5 -> gap 4.0
                nn.init.zeros_(h.weight)
                nn.init.constant_(h.bias, b)

    def forward(self, prot, lig, T_K=None, pH=None, pH_observed=None,
                enz=None, enz_offset=None):
        h = torch.cat([self.prot(prot), self.lig(lig)], dim=-1)
        if self.use_conditions and not self.use_pH_layer:
            T = ((T_K - P.T0) / 10.0).unsqueeze(-1)
            p = ((pH - 7.4)).unsqueeze(-1)
            h = torch.cat([h, T, p], dim=-1)
        z = self.trunk(h)

        pKi = self.head_mean(z).squeeze(-1)

        # The offset enters the INTRINSIC affinity, before the pH correction:
        # it is a property of the enzyme, not of the row's conditions, so the
        # Dixon-Webb term must apply on top of it rather than beside it.
        #
        # `enz_offset` (a per-row vector) overrides the table so training can
        # pass leave-one-out values. Without that, a row contributes to the
        # offset applied to itself and its own label leaks into its own
        # prediction -- at n_t = 1 the prediction is f + (y - f)/(1 + lam),
        # which is partly just the answer.
        b = self._offset(pKi, enz, enz_offset)
        if b is not None:
            pKi = pKi + b
        out = {"pKi": pKi, "b_enz": b}

        if self.use_pH_layer:
            # Dixon-Webb raises apparent Ki away from the optimum, i.e. it
            # LOWERS pKi. Applied only where pH was actually measured
            # (PHASE0B_FINDINGS §5: with a narrow pH window this layer hurts).
            #
            # pKa1 < pKa2 is enforced BY CONSTRUCTION - pKa1 plus a positive
            # gap - rather than by the ReLU(pKa1 - pKa2 + 0.5) penalty in
            # physics-loss-design §4. Hard constraints beat soft ones (the
            # PCINN principle the project adopts), and under Branch C that
            # penalty is the only bound left worth enforcing at all
            # (PHASE0B_FINDINGS §12).
            pKa1 = 2.0 + 8.0 * torch.sigmoid(self.head_pka1(z).squeeze(-1))
            gap = F.softplus(self.head_pka2(z).squeeze(-1)) + 0.5
            pKa2 = torch.clamp(pKa1 + gap, max=12.0)
            corr = P.pH_correction(pKa1, pKa2, pH) / LN10
            mask = pH_observed.to(corr.dtype)
            out["pKi"] = pKi - corr * mask
            out["pKa1"], out["pKa2"] = pKa1, pKa2

        if self.head_logvar is not None:
            zs = self.sigma_trunk(h)
            out["log_var"] = self.head_logvar(zs).squeeze(-1).clamp(-6.0, 4.0)
        else:
            out["log_var"] = torch.zeros_like(out["pKi"])

        # dG at the observed temperature, for the sign bound
        out["dG"] = -LN10 * P.R * T_K * out["pKi"] if T_K is not None else None
        return out

    def _offset(self, like: torch.Tensor, enz, enz_offset):
        if enz_offset is not None:
            return enz_offset.to(like.dtype)
        if self.n_enz and enz is not None:
            return self.enz_b[enz].to(like.dtype)
        return None

    @torch.no_grad()
    def refresh_offsets(self, resid: torch.Tensor, enz: torch.Tensor) -> None:
        """Re-solve the offsets from pooled-model residuals.

        `resid` must come from a forward pass with the offsets OFF, otherwise
        the solve is applied to residuals that already contain it and the
        offsets compound instead of converging. Half of a coordinate descent:
        the trunk steps with the offsets fixed, then this steps the offsets
        with the trunk fixed.
        """
        if not self.n_enz:
            return
        b, cnts, _ = shrunk_intercepts(resid, enz, self.n_enz, self.lam_enz)
        self.enz_b.copy_(b)
        self.enz_n.copy_(cnts)

    @torch.no_grad()
    def loo_offsets(self, resid: torch.Tensor, enz: torch.Tensor) -> torch.Tensor:
        """Per-row leave-one-out offsets for the rows that fitted them."""
        return loo_intercepts(resid, enz, self.n_enz, self.lam_enz)

    def enz_summary(self) -> dict:
        if not self.n_enz:
            return {"n_enz": 0}
        seen = self.enz_n > 0
        return {"n_enz": self.n_enz,
                "n_seen_in_train": int(seen.sum()),
                "lam_enz": self.lam_enz,
                "b_sd": float(self.enz_b[seen].std()) if int(seen.sum()) > 1 else 0.0,
                "b_absmax": float(self.enz_b.abs().max())}

    def variance_parameters(self):
        """Everything on the sigma path — what stage 2 trains."""
        if self.head_logvar is None:
            return []
        return list(self.sigma_trunk.parameters()) + \
            list(self.head_logvar.parameters())

    @torch.no_grad()
    def sigma(self, log_var):
        return torch.exp(0.5 * log_var)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
