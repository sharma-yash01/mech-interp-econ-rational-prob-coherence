"""Finite-menu second-order dominance diagnostics."""
from functools import lru_cache
from itertools import product

import numpy as np
from econ_interp.stage0.profile.menu_feasibility import OfferedMenus, _choices
from econ_interp.stage0.profile.scorers import SOLVER_TOL


def _observed(choice_set, chosen_indices):
    if not len(choice_set):
        raise ValueError("Provide one observed choice per nonempty dataset menu")
    menus = OfferedMenus(choice_set)
    return menus, _choices(menus, chosen_indices)


def _comparison(menu, index):
    """Payout and stop-loss differences between one menu's options and the chosen one."""
    payouts = np.asarray(menu, float)
    chosen = payouts[index]
    cutoffs = np.unique(payouts)[None, :, None]
    stop_loss = np.maximum(cutoffs - chosen, 0) - np.maximum(cutoffs - payouts[:, None, :], 0)
    return payouts - chosen, stop_loss


def _numpy_flags(menus, indices, beliefs):
    """A flag depends on one menu and its choice alone, so repeated draws reuse it."""
    known = menus.__dict__.setdefault("dominance_flags", {}).setdefault(beliefs.tobytes(), {})
    for i, index in enumerate(indices):
        if (i, index) not in known:
            differences, stop_loss = _comparison(menus[i], index)
            mean = differences @ beliefs.T
            below = np.all(stop_loss @ beliefs.T >= -SOLVER_TOL, axis=1)
            known[i, index] = np.any((mean > SOLVER_TOL) & below, axis=0)
        yield known[i, index]


def objective_dominance(choice_set, chosen_indices, state_probabilities):
    menus, indices = _observed(choice_set, chosen_indices)
    beliefs = np.asarray(state_probabilities, float)
    if (beliefs.shape != (menus[0].shape[1],) or not np.isfinite(beliefs).all()
            or np.any(beliefs <= 0) or not np.isclose(beliefs.sum(), 1, rtol=0, atol=SOLVER_TOL)):
        raise ValueError("State probabilities must have full support")
    flags = [bool(flag[0]) for flag in _numpy_flags(menus, indices, beliefs[None, :])]
    return {"belief": beliefs.tolist(), "resolution": None, "flags": flags,
            "unflagged_share": 1 - float(np.mean(flags))}


@lru_cache(maxsize=8)
def _simplex(states, divisions):
    return np.asarray([(*prefix, divisions-sum(prefix)) for prefix in
                       product(range(1, divisions-states+2), repeat=states-1) if sum(prefix) < divisions],
                      dtype=float) / divisions


def seu_dominance(choice_set, chosen_indices, *, resolution=None, device="cpu"):
    divisions = round(1 / (resolution or (.01 if device.startswith("cuda") else .05)))
    if divisions not in (20, 100) or (resolution is not None and resolution != 1/divisions):
        raise ValueError("Use the declared 5% or 1% belief simplex")
    menus, indices = _observed(choice_set, chosen_indices)
    beliefs = _simplex(menus[0].shape[1], divisions)
    if device.startswith("cuda"):
        import torch

        def gpu_flags():
            weights = torch.as_tensor(beliefs.T, device=device)
            for differences, stop_loss in map(_comparison, menus, indices):
                mean = torch.as_tensor(differences, device=device) @ weights
                below = (torch.as_tensor(stop_loss, device=device) @ weights >= -SOLVER_TOL).all(dim=1)
                yield ((mean > SOLVER_TOL) & below).any(dim=0).cpu().numpy()

        flags = np.asarray(list(gpu_flags()))
    elif device == "cpu":
        flags = np.asarray(list(_numpy_flags(menus, indices, beliefs)))
    else:
        raise ValueError("Menu dominance uses CPU or CUDA")
    best = int(flags.sum(axis=0).argmin())
    return {"belief": beliefs[best].tolist(), "resolution": 1/divisions, "flags": flags[:, best].tolist(),
            "unflagged_share": 1 - float(flags[:, best].mean())}
