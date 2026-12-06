"""Bayesian calibration of the reduced-order models with sequential Monte Carlo.

A reduced-order model with known geometry (V0, Vw) and a wall law of known
form is calibrated to pressure-volume data. The wall law is scaled by
log-parameters theta: "c" multiplies every stiffness (a, a4f, ...), "k"
every exponent (b, b4f, ...), so that the true values are c = k = 1 when the
data come from a 3D model with the reference material. The exponential EDPVR
is calibrated in (A, beta) instead.

Likelihood: Gaussian in pressure with the effective variance
sigma_P^2 + (dP/dV)^2 sigma_V^2 of errors in both pressure and volume.
Posterior: waste-free SMC with adaptive tempering (Dau and Chopin 2022) in
the particles package, which also gives the log evidence.
"""
import copy

import numpy as np

from . import models as M

STIFF = ("a", "a4f", "a4s", "afs")
EXPO = ("b", "b4f", "b4s", "bfs")


def scaled_material(material, c=1.0, k=1.0):
    """Material with all stiffnesses times c and all exponents times k."""
    m = copy.deepcopy(material)
    for s in STIFF:
        if s in m:
            m[s] = m[s] * c
    for e in EXPO:
        if e in m:
            m[e] = m[e] * k
    return m


class ROMForward:
    """P(V) of one reduced-order model for a parameter vector.

    params: names of the log-parameters, a subset of ("c", "k") for the
    mechanistic models, ("A", "beta") for the EDPVR."""

    def __init__(self, model, V0, Vw, material, params=("c",), n=61, V_max=None, **kw):
        self.model, self.V0, self.Vw, self.material = model, V0, Vw, material
        self.params, self.n, self.kw = tuple(params), n, kw
        self.V_max = V_max

    def curve(self, theta):
        """Static curve (V, P) for one parameter vector (dict of log values)."""
        p = {k: float(np.exp(theta[k])) for k in self.params}
        if self.model == "edpvr":
            V = np.linspace(self.V0, self.V_max, self.n)
            return V, M.edpvr_pressure(V, self.V0, p["A"], p["beta"])
        mat = scaled_material(self.material, p.get("c", 1.0), p.get("k", 1.0))
        return M.pv_curve(self.model, self.V0, self.Vw, mat, self.V_max, n=self.n, strict=True,
                          **self.kw)

    def volume_at(self, theta, P_target, factors=(1.0, 1.4, 2.0, 3.0)):
        """Volume at pressure P_target on the curve of theta. The curve is
        extended to V0 + f (V_max - V0) for f in factors until it reaches
        P_target; nan if it does not, or if the solver fails."""
        V_max0 = self.V_max
        try:
            for f in factors:
                self.V_max = self.V0 + f * (V_max0 - self.V0)
                try:
                    Vc, Pc = self.curve(theta)
                except Exception:
                    return np.nan
                if np.nanmax(Pc) >= P_target:
                    keep = np.concatenate([[True], np.diff(Pc) > 0])
                    return float(np.interp(P_target, Pc[keep], Vc[keep]))
            return np.nan
        finally:
            self.V_max = V_max0

    def pressure(self, theta, V):
        """Pressure and dP/dV at volumes V (monotone cubic interpolation)."""
        from scipy.interpolate import PchipInterpolator
        Vc, Pc = self.curve(theta)
        keep = np.concatenate([[True], np.diff(Vc) > 0])
        f = PchipInterpolator(Vc[keep], Pc[keep], extrapolate=True)
        return f(V), f.derivative()(V)


# log-likelihood of a parameter whose forward run fails: finite, so that a
# tempering exponent of zero gives weight one instead of 0 * inf
LOGLIK_FAIL = -1e12


def loglik(forward, theta, V, P, sigma_P, sigma_V):
    """Gaussian log-likelihood with the effective variance."""
    try:
        Pm, dP = forward.pressure(theta, V)
    except Exception:  # solver failure: reject the parameter
        return LOGLIK_FAIL
    if not (np.all(np.isfinite(Pm)) and np.all(np.isfinite(dP))):
        return LOGLIK_FAIL
    var = sigma_P**2 + (dP * sigma_V) ** 2
    ll = float(-0.5 * np.sum((P - Pm) ** 2 / var + np.log(2.0 * np.pi * var)))
    # an overflowing slope (an exponential law far beyond the data) gives an
    # infinite variance and -inf, and a misfit beyond LOGLIK_FAIL defeats the
    # search for the next tempering exponent (bounded below by 1e-12): both
    # count as a failed evaluation
    return max(ll, LOGLIK_FAIL) if np.isfinite(ll) else LOGLIK_FAIL


def make_static_model(forward, prior, V, P, sigma_P, sigma_V, n_jobs=1):
    """particles StaticModel whose log-likelihood is evaluated for all
    particles at once (in parallel with joblib when n_jobs > 1)."""
    from particles import smc_samplers as ssp

    names = prior.laws.keys() if hasattr(prior.laws, "keys") else [n for n, _ in prior.laws]
    names = list(names)

    def one(row):
        return loglik(forward, dict(zip(names, row)), V, P, sigma_P, sigma_V)

    class Model(ssp.StaticModel):
        n_evals = 0

        def loglik(self, theta, t=None):
            rows = [tuple(float(th[nm]) for nm in names) for th in theta]
            Model.n_evals += len(rows)
            if n_jobs == 1:
                out = [one(r) for r in rows]
            else:
                from joblib import Parallel, delayed
                out = Parallel(n_jobs=n_jobs, batch_size=max(1, len(rows) // (4 * n_jobs)))(
                    delayed(one)(r) for r in rows)
            return np.array(out)

    return Model(data=None, prior=prior)


def run_smc(static_model, N=100, len_chain=10, seed=0, verbose=False):
    """Waste-free SMC with adaptive tempering; returns (samples, weights,
    log evidence, number of likelihood evaluations, tempering steps).

    N is the number of Markov chains that start from the resampled particles
    at every step, each of length len_chain, so that the sampler carries
    N * len_chain particles (particles' waste-free convention)."""
    import particles
    from particles import smc_samplers as ssp

    np.random.seed(seed)
    fk = ssp.AdaptiveTempering(model=static_model, len_chain=len_chain, wastefree=True)
    alg = particles.SMC(fk=fk, N=N, ESSrmin=0.5, verbose=verbose)
    alg.run()
    X = alg.X.theta
    W = alg.W
    return dict(theta=X, W=W, logLt=float(alg.logLt), n_evals=int(type(static_model).n_evals),
                n_steps=int(alg.t))


def lognormal_prior(spec):
    """spec: {name: (median, sd of log)} -> StructDist of the log-parameters."""
    from particles import distributions as dists
    return dists.StructDist({k: dists.Normal(loc=float(np.log(m)), scale=float(s))
                             for k, (m, s) in spec.items()})


def summarize(res, names, truth=None, q=(0.025, 0.5, 0.975)):
    """Weighted quantiles of exp(theta) and, with truth, whether the
    central interval covers it."""
    out = {}
    for nm in names:
        x = np.exp(res["theta"][nm])
        order = np.argsort(x)
        cw = np.cumsum(res["W"][order])
        qs = [float(x[order][np.searchsorted(cw, qq)]) for qq in q]
        out[nm] = dict(q025=qs[0], median=qs[1], q975=qs[2])
        if truth is not None and nm in truth:
            out[nm]["covers"] = bool(qs[0] <= truth[nm] <= qs[2])
            out[nm]["bias"] = qs[1] / truth[nm] - 1.0
    return out
