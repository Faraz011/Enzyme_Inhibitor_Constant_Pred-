"""Models for the PLBD ITC route: a direct baseline and the physics-coupled net.

The ablation ladder, and what each rung is for
----------------------------------------------
  A  direct          encoder(pair, T, pH) -> dH_obs, pKd_obs.
                     No physics, and no linkage inputs either.
  B  direct+linkage   encoder(pair, T, pH, every pKa/dHa, and the physics
                     products themselves) -> dH_obs, pKd_obs. This rung has
                     STRICTLY MORE INPUT than any physics rung and the same
                     number of free outputs. It is the baseline that matters:
                     if the physics rungs beat A but not B, the win was the
                     features, not the structure.
  C  physics, fixed   encoder(pair) -> dH_int, pKd_int, then closed-form
                     linkage with every stoichiometry pinned at 1.
                     Predicted to be poor: the cross-buffer measurement puts
                     the enthalpy stoichiometry at 0.51 with CI [0.38, 0.64],
                     so unity is not a neutral default but a wrong one.
  D  physics, learned same, with the four stoichiometries learned. Four scalars
                     for the whole dataset.
  E  D + Kirchhoff    adds a dCp head, so the enthalpy carries temperature
                     dependence and the affinity follows through van 't Hoff.

Every rung has one encoder and two pair-level outputs; what changes is whether
conditions enter the network or enter a closed form. Note that capacity is NOT
held equal across rungs in the reported results: train_itc.tune picks hidden
size and regularisation per rung by validation loss, so the rungs span roughly
16k-80k parameters. Equal tuning effort was preferred over equal capacity,
because the rung most likely to win is the strong baseline B and handicapping
it would manufacture a physics result. An earlier version of this docstring
claimed equal capacity, which was wrong.

Conditions never reach the encoder in C/D/E (experiment-plan section 4). That
is what makes the condition holdouts a real test: the physics rungs have no
way to memorise a temperature or a buffer, because they never see one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import physics_itc as PI  # noqa: E402

RUNGS = ("A_direct", "B_direct_linkage", "C_physics_fixed",
         "D_physics_learned", "E_physics_dCp")
PHYSICS_RUNGS = ("C_physics_fixed", "D_physics_learned", "E_physics_dCp")

# Measured TSA - ITC affinity offset: +0.301 pKd (sd 0.591) over the 608
# (compound, protein batch, T, pH) cells PLBD records under both techniques.
# Used only to initialise the learned offset, so the fit starts where the
# measurement says rather than at zero.
AUX_OFFSET_INIT = 0.301
# Inverse-variance weight for those rows.
#
# This was previously (0.162 / 0.567)^2 = 0.082, where 0.162 was taken as the
# ITC replicate noise floor and 0.567 as TSA's own sd, both deconvolved from
# the 0.591 spread of paired differences on the assumption that the whole
# spread is the two assays' independent noise.
#
# Measuring the floors directly instead -- the pooled within-cell sd over rows
# sharing compound, protein batch, buffer, T and pH -- gives 0.277 for ITC
# (187 cells) and 0.321 for TSA (1,064 cells). The old 0.567 for TSA was
# close to right by accident: replicate noise explains only 41% of the paired
# variance, and folding the unexplained 0.470 pKd back in gives TSA an
# effective error of 0.569 against the ITC scale. But 0.162 for ITC was too
# small by 1.7x, which made the ratio too small by about 2.9x.
#
# So the weight is built from ITC's measured floor and TSA's TOTAL error
# against that scale, since total error is what a TSA label actually costs.
SIGMA_ITC = 0.277        # measured, 187 replicate cells
SIGMA_AUX_EFFECTIVE = 0.569   # replicate noise plus unexplained systematic
AUX_W_DEFAULT = (SIGMA_ITC / SIGMA_AUX_EFFECTIVE) ** 2   # 0.237


def shrunk_intercepts(resid: torch.Tensor, enz: torch.Tensor, n_enz: int,
                      lam: float, mask: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form partial pooling: the per-enzyme random intercept.

    Framework component 3. Given the residuals of the pooled model, the
    posterior mean of a Gaussian random intercept with prior precision `lam`
    is the textbook shrinkage estimator

        b_t = sum_i r_i / (n_t + lam)

    over enzyme t's own labelled rows. Two properties are the whole reason
    this term has to exist rather than be approximated by slopes:

      * at n_t = 0 it is exactly 0, so an enzyme never measured falls back to
        the pooled prediction instead of to something arbitrary;
      * the shrinkage is automatically a function of n_t. Nobody tunes a
        schedule -- two rows move the offset a little, two hundred move it
        nearly all the way to the local mean.

    Returns (table, counts, sums): the per-enzyme offsets and the per-enzyme
    label counts and residual sums, the latter two so a leave-one-out variant
    can be formed without a second pass.
    """
    w = torch.ones_like(resid) if mask is None else mask
    r = resid * w
    sums = torch.zeros(n_enz, dtype=resid.dtype).index_add_(0, enz, r)
    cnts = torch.zeros(n_enz, dtype=resid.dtype).index_add_(0, enz, w)
    return sums / (cnts + lam), cnts, sums


def loo_intercepts(resid: torch.Tensor, enz: torch.Tensor, n_enz: int,
                   lam: float, mask: torch.Tensor | None = None
                   ) -> torch.Tensor:
    """Per-row leave-one-out offsets, for use on the rows that fitted them.

    A row must not contribute to the offset applied to itself, or its own
    label enters its own prediction and the training loss becomes
    optimistically biased -- at n_t = 1 the prediction would be
    f + (y - f)/(1 + lam), which is partly just the answer. Dropping row i
    from its own group's sum and count fixes that exactly and costs nothing,
    since both are already available.
    """
    w = torch.ones_like(resid) if mask is None else mask
    _, cnts, sums = shrunk_intercepts(resid, enz, n_enz, lam, w)
    return (sums[enz] - resid * w) / (cnts[enz] - w + lam)


def mlp(d_in: int, hidden: int, depth: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                   nn.Dropout(dropout)]
        d = hidden
    return nn.Sequential(*layers)


class ITCModel(nn.Module):
    """One encoder, two pair-level outputs, and a rung-dependent output path."""

    def __init__(self, rung: str, d_pair: int, d_cond: int, stats: dict,
                 hidden: int = 64, depth: int = 2, dropout: float = 0.2,
                 aux_offset: bool = False, learn_aux_offset: bool = False,
                 n_enz: int = 0, lam_enz: float = 10.0):
        super().__init__()
        if rung not in RUNGS:
            raise ValueError(f"unknown rung {rung!r}; expected one of {RUNGS}")
        self.rung = rung
        self.physics = rung in PHYSICS_RUNGS
        self.use_dCp = rung == "E_physics_dCp"
        self.stats = stats

        # Framework components 3 and 4: a per-enzyme random intercept on each
        # intrinsic quantity, held as a table rather than as parameters.
        #
        # It is deliberately NOT an nn.Embedding. An embedding is a parameter,
        # so a new enzyme needs gradient steps to acquire a row, which is the
        # fine-tuning this project is trying to avoid; and it carries no
        # notion of how many rows backed it, so it cannot shrink. The table
        # here is refit in closed form from the current residuals (see
        # `shrunk_intercepts`), which makes adaptation to an unseen enzyme a
        # single arithmetic update from however many rows exist -- zero
        # included, where the offset is exactly zero and the model reverts to
        # its pooled prediction.
        #
        # The offsets enter the INTRINSIC quantities, before the physics, and
        # so flow through Gibbs, van't Hoff and the linkage terms. That is the
        # opposite of the treatment `aux_offset` gets, and for the opposite
        # reason: an enzyme binding an inhibitor more tightly is real binding
        # free energy, whereas a technique offset is an instrument artefact.
        self.n_enz = int(n_enz)
        self.lam_enz = float(lam_enz)
        if self.n_enz:
            self.register_buffer("b_pkd", torch.zeros(self.n_enz))
            self.register_buffer("b_dh", torch.zeros(self.n_enz))
            self.register_buffer("enz_n", torch.zeros(self.n_enz))
        else:
            self.b_pkd = self.b_dh = self.enz_n = None

        d_in = d_pair if self.physics else d_pair + d_cond
        self.trunk = mlp(d_in, hidden, depth, dropout)
        # Two outputs in every rung: (affinity, enthalpy). For the physics
        # rungs these are the INTRINSIC values at T0; for the direct rungs they
        # are the observed values. Same capacity either way.
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.head_dCp = nn.Linear(hidden, 1) if self.use_dCp else None
        if self.head_dCp is not None:
            nn.init.zeros_(self.head_dCp.weight)
            nn.init.zeros_(self.head_dCp.bias)

        # Learned stoichiometries. Initialised at the cross-buffer estimate
        # (0.51) rather than at 1.0, so rung D does not have to walk out of a
        # region the data has already excluded. Rung C pins them at 1.0 and
        # keeps them out of the parameter list entirely.
        if rung == "D_physics_learned" or self.use_dCp:
            self.n_H = nn.Parameter(torch.tensor(0.51))
            self.n_Zn = nn.Parameter(torch.tensor(0.36))
            self.m_c = nn.Parameter(torch.tensor(0.37))
            self.m_z = nn.Parameter(torch.tensor(0.41))
        elif rung == "C_physics_fixed":
            for name in ("n_H", "n_Zn", "m_c", "m_z"):
                self.register_buffer(name, torch.tensor(1.0))

        # Technique offset for auxiliary (TSA) rows. TSA reads systematically
        # tighter than ITC by +0.301 pKd over the 608 (compound, batch, T, pH)
        # cells measured both ways, so without this the shared encoder would
        # absorb a measurement artefact as chemistry. It is added to the
        # OBSERVED affinity, after the physics: it describes the instrument,
        # not the thermodynamics, so it must not reach the intrinsic
        # quantities or the van't Hoff and linkage relations built on them.
        # Only ITC rows are ever scored, so this term is inert at evaluation.
        # It is FIXED at the measured value by default, not learned. A
        # learned offset is only weakly identified: its gradient comes from
        # auxiliary rows alone, and for the 536 of 729 TSA compounds that ITC
        # never measured it is perfectly confounded with that compound's own
        # intrinsic affinity, since the encoder can absorb a global shift per
        # compound. Only the 193 shared compounds constrain it, and in
        # practice it decays from 0.301 to about 0 over training, which
        # defeats the purpose. The direct measurement is far better
        # determined than the fit: 0.591/sqrt(608) is a standard error
        # of 0.024.
        if not aux_offset:
            self.aux_offset = None
        elif learn_aux_offset:
            self.aux_offset = nn.Parameter(torch.tensor(AUX_OFFSET_INIT))
        else:
            self.register_buffer("aux_offset",
                                 torch.tensor(AUX_OFFSET_INIT))

    # -- scaling ---------------------------------------------------------
    def _affine(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map two standardised head outputs onto physical scales.

        Heads start at zero, so an untrained model predicts the training mean
        of each target. That matters more than usual here: it means the
        physics rungs begin at a thermodynamically consistent state rather
        than at a random one.
        """
        s = self.stats
        pkd = s["pkd_mean"] + s["pkd_sd"] * raw[:, 0]
        dh = s["dh_mean"] + s["dh_sd"] * raw[:, 1]
        return pkd, dh

    def stoichiometry(self) -> dict:
        if not self.physics:
            return {}
        return {k: float(getattr(self, k).detach())
                for k in ("n_H", "n_Zn", "m_c", "m_z")}

    def physics_parameters(self):
        if self.rung in ("D_physics_learned", "E_physics_dCp"):
            return [self.n_H, self.n_Zn, self.m_c, self.m_z]
        return []

    # -- the per-enzyme random effect (components 3 and 4) ----------------
    def refresh_offsets(self, resid_pkd: torch.Tensor,
                        resid_dh: torch.Tensor, enz: torch.Tensor,
                        m_pkd: torch.Tensor, m_dh: torch.Tensor) -> None:
        """Refit the intercept table in closed form from current residuals.

        Called periodically during training, which makes the fit block
        coordinate descent: the trunk takes a gradient step with the offsets
        held fixed, then the offsets are re-solved with the trunk held fixed.
        Both blocks descend the same objective, so it converges, and it costs
        one extra no-grad pass every few epochs rather than a second pass
        every epoch.
        """
        if not self.n_enz:
            return
        with torch.no_grad():
            bp, cnt, _ = shrunk_intercepts(
                resid_pkd, enz, self.n_enz, self.lam_enz, m_pkd)
            bd, _, _ = shrunk_intercepts(
                resid_dh, enz, self.n_enz, self.lam_enz, m_dh)
            self.b_pkd.copy_(bp)
            self.b_dh.copy_(bd)
            self.enz_n.copy_(cnt)

    def adapt(self, resid_pkd: torch.Tensor, resid_dh: torch.Tensor,
              enz: torch.Tensor, m_pkd: torch.Tensor, m_dh: torch.Tensor,
              ) -> None:
        """Few-shot adaptation to a new enzyme: component 4, no fine-tuning.

        Takes a support set of rows for one or more enzymes the model has not
        seen, and writes their intercepts. There is no optimiser, no gradient
        and no change to any weight -- the network is frozen and only the
        table moves, so the same trained model serves every enzyme and the
        cost of adapting is one pass plus a division. With an empty support
        set the offsets stay at zero, which is the pooled prediction.

        The residuals must come from a forward pass with the offsets at zero
        for those enzymes, which is their state in a freshly trained model.
        """
        self.refresh_offsets(resid_pkd, resid_dh, enz, m_pkd, m_dh)

    def enzyme_offsets(self, enz: torch.Tensor | None
                       ) -> tuple[torch.Tensor | float, torch.Tensor | float]:
        """Per-row offsets from the table; 0 when the effect is switched off."""
        if not self.n_enz or enz is None:
            return 0.0, 0.0
        return self.b_pkd[enz], self.b_dh[enz]

    # -- forward ---------------------------------------------------------
    def forward(self, pair_x: torch.Tensor, cond: torch.Tensor,
                phys: dict, m_aux: torch.Tensor | None = None,
                enz: torch.Tensor | None = None,
                b_pkd: torch.Tensor | None = None,
                b_dh: torch.Tensor | None = None) -> dict:
        x = pair_x if self.physics else torch.cat([pair_x, cond], dim=1)
        z = self.trunk(x)
        a, b = self._affine(self.head(z))

        # Per-row enzyme offsets. Explicit tensors win, so the training loop
        # can pass leave-one-out values for the rows that fitted the table;
        # everything else reads the table, where an unseen enzyme is 0.
        if b_pkd is None and b_dh is None:
            b_pkd, b_dh = self.enzyme_offsets(enz)
        a = a + (b_pkd if b_pkd is not None else 0.0)
        b = b + (b_dh if b_dh is not None else 0.0)

        def observed(pkd):
            if self.aux_offset is None or m_aux is None:
                return pkd
            return pkd + self.aux_offset * m_aux

        if not self.physics:
            return dict(pkd=observed(a), dh=b)

        pkd_int, dH0 = a, b
        dCp = (torch.tanh(self.head_dCp(z).squeeze(-1)) * 4.0
               if self.use_dCp else torch.zeros_like(dH0))
        # dS0 is not a head: it is pinned by Gibbs from the two predicted
        # intrinsic quantities, which is what couples the two targets.
        dS0 = PI.dS0_from_dH_and_pKd(dH0, pkd_int)

        ln_Kd = PI.ln_Kd_observed(
            dH0=dH0, dS0=dS0, dCp=dCp, T=phys["T"], pH=phys["pH"],
            pKa_cmpd=phys["pKa_cmpd"], pKa_Zn=phys["pKa_Zn"],
            m_c=self.m_c, m_z=self.m_z,
            mask_pka_cmpd=phys["mask_pka_cmpd"],
            mask_pka_Zn=phys["mask_pka_Zn"])
        dh = PI.dH_observed(
            dH0=dH0, dCp=dCp, T=phys["T"],
            pH=phys["pH"], pKa_cmpd=phys["pKa_cmpd"],
            dHa_cmpd=phys["dHa_cmpd"], dHa_buf=phys["dHa_buf"],
            pKa_Zn=phys["pKa_Zn"], dHa_Zn=phys["dHa_Zn"],
            n_H=self.n_H, n_Zn=self.n_Zn,
            mask_cmpd=phys["mask_exch"], mask_Zn=phys["mask_zn"])
        return dict(pkd=observed(PI.pKd_from_ln_Kd(ln_Kd)), dh=dh,
                    pkd_int=pkd_int, dH0=dH0, dS0=dS0, dCp=dCp)


def masked_mse(pred: torch.Tensor, obs: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    n = mask.sum().clamp(min=1.0)
    return (((pred - obs) ** 2) * mask).sum() / n


def loss_fn(out: dict, y_pkd, y_dh, m_pkd, m_dh, stats: dict,
            w_dh: float = 1.0, dCp_weight: float = 0.0,
            dCp: torch.Tensor | None = None,
            m_aux: torch.Tensor | None = None,
            w_aux: float = 1.0) -> torch.Tensor:
    """Both targets in units of their own training spread, so neither
    dominates by virtue of being measured in kJ/mol rather than log units.

    w_aux down-weights auxiliary-technique rows by their own precision.
    masked_mse normalises by the mask sum, so a fractional mask is a weighted
    mean and needs no extra machinery. The principled value is the variance
    ratio, AUX_W_DEFAULT = (0.277/0.569)^2 ~= 0.24, from ITC's directly
    measured replicate floor and TSA's total error against that scale; see
    the derivation at AUX_W_DEFAULT for why the earlier 0.08 was too small.
    w_aux=1.0 leaves the loss exactly as it was.
    """
    if m_aux is not None and w_aux != 1.0:
        m_pkd = m_pkd * (1.0 - (1.0 - w_aux) * m_aux)
    l_pkd = masked_mse(out["pkd"], y_pkd, m_pkd) / stats["pkd_sd"] ** 2
    l_dh = masked_mse(out["dh"], y_dh, m_dh) / stats["dh_sd"] ** 2
    total = l_pkd + w_dh * l_dh
    if dCp_weight and dCp is not None:
        # Keeps dCp near zero unless multi-temperature rows pay for it. Only
        # 51 pairs span two temperatures, so this is a real identifiability
        # guard rather than cosmetic regularisation.
        total = total + dCp_weight * (dCp ** 2).mean()
    return total
