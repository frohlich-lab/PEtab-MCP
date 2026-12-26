"""The effective parameter count ``k_eff = tr(J·H⁻¹)`` — how many parameters the data see — and
the plumbing that persists it with the version while keeping it off every result the agent reads.

The statistic is exercised on a fake built objective (residuals + sensitivities in residual mode,
an AMICI model whose sigma-residual flag it toggles), so each property is pinned by construction
rather than against the implementation's own arithmetic: the ``k_eff = m`` identity for unit
residuals, a redundant column counting nothing, high-leverage misfit inflating it, the
per-experiment row folding, the ρ²-weighted sigma information, and the failure modes. Only the
hierarchical detour runs on the real toy, against the joint objective it has to agree with.
"""

from __future__ import annotations

import numpy as np
import pytest

from petab_mcp import fitting
from petab_mcp.identifiability import effective_parameter_count

from conftest import scale_offset_problem


class _Model:
    def __init__(self):
        self.sigma_residuals = False
        self.flags_seen: list[bool] = []

    def get_add_sigma_residuals(self):
        return self.sigma_residuals

    def set_add_sigma_residuals(self, flag):
        self.sigma_residuals = bool(flag)


class _Objective:
    """A built objective as `effective_parameter_count` sees it: residuals + sensitivities in
    residual mode, and an AMICI model whose sigma-residual flag it toggles. `blocks` are the
    per-condition row counts pyPESTO reports through `rdatas`."""

    def __init__(self, res, sres, blocks=None, *, fail_res=False):
        self.amici_model = _Model()
        self.res, self.sres = res, sres
        self.blocks = blocks or [len(res)]
        self.fail_res = fail_res

    def __call__(self, x, sensi_orders=(0,), mode="mode_fun", return_dict=False):
        assert mode == "mode_res", "only the residual mode is evaluated — one call, not two"
        self.amici_model.flags_seen.append(self.amici_model.sigma_residuals)
        if self.fail_res:
            raise RuntimeError("no residual mode here")
        return {
            "res": self.res,
            "sres": self.sres,
            "rdatas": [{"res": [0.0] * b} for b in self.blocks],
        }


class _Problem:
    def __init__(self, objective):
        self.objective = objective


def _k_eff(X, res, *, k=None, blocks=None, fail_res=False):
    """`X` and `res` are the DATA rows; each condition block gets a zero sigma half appended, as
    AMICI lays a fixed-sigma problem out."""
    X = np.asarray(X, dtype=float)
    res = np.asarray(res, dtype=float)
    blocks = blocks or [len(res)]
    rows_res, rows_sres, start = [], [], 0
    for b in blocks:
        rows_res += [res[start : start + b], np.zeros(b)]
        rows_sres += [X[start : start + b], np.zeros((b, X.shape[1]))]
        start += b
    obj = _Objective(
        np.concatenate(rows_res), np.vstack(rows_sres), [2 * b for b in blocks], fail_res=fail_res
    )
    return effective_parameter_count(_Problem(obj), np.zeros(X.shape[1]), k=k), obj


# -- the statistic ---------------------------------------------------------
def test_a_correctly_specified_fit_has_as_many_effective_parameters_as_it_has_parameters():
    """The identity that makes the count equal k when the model is right: unit-variance
    residuals on any design give tr(J·H⁻¹) = tr(I) = m."""
    X = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0], [2.0, 0.5]]
    k_eff, _ = _k_eff(X, [1, -1, 1, -1, 1])
    assert k_eff == pytest.approx(2.0)


def test_a_parameter_the_data_cannot_see_counts_nothing():
    """Two identical columns: the data determine one direction, and the undetermined one is
    dropped from H⁻¹ rather than blowing up, so a redundant parameter does not count — k_eff well
    below k."""
    X = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [1.0, 1.0]]
    k_eff, _ = _k_eff(X, [1, 1, -1, -1])
    assert k_eff == pytest.approx(1.0)


@pytest.mark.parametrize("stiff", [1.0, 1e7])
def test_the_sensitivities_noise_determines_no_parameter(stiff):
    """REGRESSION: a relative noise of 1e-7 in the sensitivities of two identical columns counted as
    a direction the data determine: up to 5 more effective parameters, and twice that in TIC."""
    rng = np.random.default_rng(0)
    r, res = rng.normal(size=(12, 3)) * [stiff, 1.0, 1.0], rng.normal(size=12)
    X = r[:, [0, 0, 1, 2]] * (1 + 1e-7 * rng.normal(size=(12, 4)))
    assert _k_eff(X, res)[0] == pytest.approx(_k_eff(r, res)[0], abs=1e-3)


def test_the_effective_count_does_not_depend_on_a_parameters_unit():
    """REGRESSION: a parameter with sensitivities of 1e9 set the numerical floor of the others,
    which then counted nothing. The trace is the same in any unit."""
    rng = np.random.default_rng(0)
    r, res = rng.normal(size=(12, 3)), rng.normal(size=12)
    assert _k_eff(r * [1e9, 1.0, 1.0], res)[0] == pytest.approx(_k_eff(r, res)[0])


def test_a_model_of_inert_parameters_counts_only_what_has_no_coordinate():
    """No direction determined is an effective count of 0, not a missing one: a missing count leaves
    the version without a TIC."""
    assert _k_eff([[1e-6]] * 4, [1, -1, 1, -1], k=2)[0] == pytest.approx(1.0)


def test_misfit_on_a_high_leverage_point_inflates_the_effective_count():
    """k_eff = Σ rᵢ² hᵢᵢ: the same total squared residual costs more when it sits where the model
    is sensitive. Here one parameter, four equal-leverage points (h = 1/4): four unit residuals
    give 1, one residual of 3 gives 9/4."""
    X = [[1.0]] * 4
    assert _k_eff(X, [1, 1, 1, 1])[0] == pytest.approx(1.0)
    assert _k_eff(X, [3, 0, 0, 0])[0] == pytest.approx(2.25)


def test_the_sigma_rows_are_folded_onto_their_own_data_rows():
    """AMICI lays a condition out as the data half followed by the sigma half, index-aligned. Each
    sigma row here exactly cancels its partner's res·sres, so the right pairing gives k_eff = 0
    and any other pairing (adjacent rows, or the wrong condition) gives something positive."""
    d = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    res = np.array([1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 1.0, 1.0, -1.0, -1.0])
    sres = np.vstack([d, d, [[1.0, 2.0]], [[3.0, 4.0]], [[1.0, 2.0]], [[3.0, 4.0]]])
    obj = _Objective(res, sres, blocks=[6, 4])
    assert effective_parameter_count(_Problem(obj), np.zeros(2)) == pytest.approx(0.0)


def test_an_estimated_sigma_carries_its_full_fisher_information():
    """One parameter, ln σ itself, on n unit residuals. Its score per point is ``r² − 1`` and its
    Fisher information ``2`` per point, and the ρ²-weighted sigma rows put that 2 in H — which is
    what building H from the rows buys over the objective's own ``hess`` (docs/RATIONALE.md)."""
    n, rho = 4, 3.0
    r = np.sqrt([1.5, 1.5, 0.5, 0.5]) * [1, -1, 1, -1]  # Σ r² = n, as at the MLE of a shared sigma
    res = np.concatenate([r, np.full(n, rho)])
    sres = np.concatenate([-r, np.full(n, 1.0 / rho)])[:, None]  # ∂r/∂lnσ = −r, ∂ρ/∂lnσ = 1/ρ
    obj = _Objective(res, sres, blocks=[2 * n])
    scores = -(r**2) + 1.0  # r·∂r + ρ·∂ρ per point
    H = float((r**2).sum() + n)  # Σ r² + Σ ρ²·(1/ρ)² = 2n
    assert H == pytest.approx(2 * n)
    assert effective_parameter_count(_Problem(obj), np.zeros(1)) == pytest.approx(
        float((scores**2).sum()) / H
    )


def test_inner_solved_parameters_are_charged_one_unit_each():
    """A hierarchical fit's sigmas/scalings have no coordinate in the outer problem, so `k`
    counting them exceeds the FIM's dimension; the difference is added at one unit each."""
    X = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]
    assert _k_eff(X, [1, -1, 1, -1], k=5)[0] == pytest.approx(2.0 + 3)
    assert _k_eff(X, [1, -1, 1, -1], k=2)[0] == pytest.approx(2.0)


def test_the_sigma_residual_flag_is_on_for_the_evaluation_and_restored_after_it():
    """pyPESTO refuses residual sensitivities under an estimated sigma without the flag, and
    leaving it on would change every later objective call the optimizer makes."""
    _, obj = _k_eff([[1.0], [1.0]], [1, 1])
    assert obj.amici_model.flags_seen == [True]
    assert obj.amici_model.sigma_residuals is False
    k_eff, obj = _k_eff([[1.0], [1.0]], [1, 1], fail_res=True)
    assert k_eff is None, "an unevaluable objective is 'no count', never a fallback to k"
    assert obj.amici_model.sigma_residuals is False, "restored even when the evaluation raised"


def test_mismatched_row_counts_are_no_count_rather_than_a_wrong_one():
    """The pairing rests on the blocks summing to the residual vector and each having a sigma
    half; anything else means the layout is not the one assumed. An objective reporting NO
    conditions at all is one of those: it sums to an empty residual vector, so the parity check
    passes vacuously and only the emptiness itself refuses it."""
    obj = _Objective(np.ones(4), np.ones((4, 1)), blocks=[3])
    assert effective_parameter_count(_Problem(obj), np.zeros(1)) is None
    empty = _Objective(np.zeros(0), np.zeros((0, 1)), blocks=[])
    assert effective_parameter_count(_Problem(empty), np.zeros(1)) is None


# -- where it rides --------------------------------------------------------
def _fitsim(nll: float, *, n: int = 40, k: int = 3, k_eff: float | None = 2.5) -> dict:
    return {
        "status": "fit",
        "neg_log_likelihood": nll,
        "chi2": float(n),
        "n_data_points": n,
        "n_estimated": k,
        "k_eff": k_eff,
        "fitted_parameters": {},
        "records": [{"observable_id": "obs", "measurement": 1.0, "simulation": 1.0}],
    }


def test_no_result_the_agent_reads_carries_the_count():
    """The count is on the fit PAYLOAD only: neither the block every fit-bearing tool result is
    built from nor the score table `get_fit_summary` shares with it copies it
    (docs/RATIONALE.md)."""
    fs = _fitsim(100.0)
    assert fs["k_eff"] == 2.5
    assert "k_eff" not in fitting.fit_result_block(fs, improvement=None)
    assert "k_eff" not in fitting.goodness_of_fit(100.0, 40.0, 3, 40)


def test_a_snapshot_keeps_the_count_out_of_the_meta_and_in_the_stored_simulation(session):
    """`list_versions` returns the meta, so it stays out; the stored simulation is what a client's
    scoring reads back through `get_version`. Exercised through `_snapshot_version` itself."""
    version = session._snapshot_version(meta={}, sim=_fitsim(100.0))
    assert "k_eff" not in session.provenance.get_meta(version)
    assert session.provenance.get_version(version)["simulation"]["k_eff"] == 2.5


def test_the_stored_simulation_persists_the_count():
    """A later process (a resume, a restore) cannot recompute it without a build, so the stored
    blob has to carry it — and carry `None` faithfully for a fit that produced none."""
    assert fitting.build_sim_payload_for_version(_fitsim(100.0))["k_eff"] == 2.5
    assert fitting.build_sim_payload_for_version(_fitsim(100.0, k_eff=None))["k_eff"] is None


@pytest.mark.parametrize("sigma_scale", ["lin", "log10"])
def test_a_hierarchical_objectives_rows_are_the_joint_rows_at_its_inner_optimum(
    tmp_path, amici_build_root, sigma_scale
):
    """pyPESTO refuses residual sensitivities while a sigma is inner-solved, so the rows are taken
    from its plain calculator with the inner solution filled in. On the real toy, with its sigma
    made a noise override: the joint objective at that same sigma must give the same rows, bar
    the sigma's own column. A sigma estimated on log10 is inner-solved all the same, on a linear
    scale: pyPESTO refuses any other for an inner parameter."""
    import shutil

    import pandas as pd
    from pypesto.C import INNER_PARAMETERS

    from petab_mcp.engine import AmiciEngine
    from petab_mcp.identifiability import _fim_from_rows
    from petab_mcp.problem import scale
    from petab_mcp.references import StubReferenceResolver
    from petab_mcp.session import PetabSession

    from conftest import DATA_DIR

    work = tmp_path / "toy"
    shutil.copytree(DATA_DIR, work)
    (work / "observables.tsv").write_text(
        "observableId\tobservableFormula\tnoiseFormula\tnoisePlaceholders\n"
        "obs_B\tB\tnoiseParameter1_obs_B\tnoiseParameter1_obs_B\n"
    )
    meas = pd.read_csv(work / "measurements.tsv", sep="\t", keep_default_na=False)
    meas.assign(noiseParameters="sigma_B").to_csv(work / "measurements.tsv", sep="\t", index=False)
    pars = work / "parameters.tsv"
    pars.write_text(  # sigma_B's row
        pars.read_text()
        .replace("sigma_B\tlin", f"sigma_B\t{sigma_scale}")
        .replace("0.1\tfalse", "0.1\ttrue")
    )
    session = PetabSession(
        str(work / "problem.yaml"),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )
    engine = AmiciEngine(session, build_root=str(amici_build_root))

    hierarchical, inner = fitting.estimation_problem(session, engine)
    assert list(inner) == ["sigma_B"], "the sigma is inner-solved"
    x = np.log10([0.4, 0.08])  # k1, k2 on their log10 scale
    sigma = hierarchical.objective(x, sensi_orders=(0,), return_dict=True)[INNER_PARAMETERS][0]
    joint = fitting.pypesto_problem(
        session.problem, engine.pypesto_importer_kwargs(session.module_hash())
    )
    assert joint.x_names[:3] == ["k1", "k2", "sigma_B"]

    H, S = _fim_from_rows(hierarchical, x)
    H_joint, S_joint = _fim_from_rows(joint, np.append(x, scale(sigma, sigma_scale)))
    assert H == pytest.approx(H_joint[:2, :2], rel=1e-6)
    assert S == pytest.approx(S_joint[:, :2], rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("scale_ub", [100.0, 0.5])
def test_solved_scales_are_profiled_out_of_the_joint_rows(fit_session, scale_ub):
    """The fit solves the scale and the offset again wherever the outer parameters go, so its FIM
    is the joint one with both eliminated (the Schur complement), and its scores go with it.
    Dropping their columns took them as known. One held at its bound does stay put."""
    from pypesto.C import INNER_PARAMETERS

    from petab_mcp.identifiability import _fim_from_rows

    p = scale_offset_problem(fit_session)
    p.parameter_df.loc["scale_B", ["lowerBound", "upperBound"]] = [0.01, scale_ub]
    p.parameter_df.loc["sigma_B", "estimate"] = True

    solved, inner = fitting.estimation_problem(fit_session, fit_session.engine)
    assert set(inner) == {"scale_B", "offset_B"}
    joint, _ = fitting.estimation_problem(fit_session, fit_session.engine, solve_inner=False)
    outer = [solved.x_names[i] for i in solved.x_free_indices]
    assert outer == ["k1", "k2", "sigma_B"]
    x = np.array([np.log10(0.4), np.log10(0.08), 0.1])
    values = solved.objective(x, sensi_orders=(0,), return_dict=True)[INNER_PARAMETERS]
    ids = solved.objective.calculator.get_interpretable_inner_par_ids()
    at = {**dict(zip(outer, x)), **dict(zip(ids, values))}
    assert (at["scale_B"] == scale_ub) == (scale_ub == 0.5), "held at its bound"

    names = [joint.x_names[i] for i in joint.x_free_indices]
    H_joint, S_joint = _fim_from_rows(joint, np.array([at[n] for n in names]))
    keep = [names.index(n) for n in outer]
    out = [names.index(n) for n in ids if at[n] != scale_ub]
    follow = np.linalg.solve(H_joint[np.ix_(out, out)], H_joint[np.ix_(out, keep)])
    H, S = _fim_from_rows(solved, x)
    expected = H_joint[np.ix_(keep, keep)] - H_joint[np.ix_(keep, out)] @ follow
    assert H == pytest.approx(expected, rel=1e-5, abs=1e-6 * H_joint.max())
    assert S == pytest.approx(S_joint[:, keep] - S_joint[:, out] @ follow, rel=1e-5, abs=1e-6)
