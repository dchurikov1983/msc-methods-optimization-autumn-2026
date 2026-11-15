import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def inner(a, b):
    return float(np.sum(np.asarray(a) * np.asarray(b)))


def proj_box(y, lo=0.0, hi=1.0):
    if np.any(np.asarray(lo) > np.asarray(hi)):
        raise ValueError('lo must not exceed hi')
    return np.clip(y, lo, hi)


def proj_simplex(y, r=1.0):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0 or r < 0:
        raise ValueError('Expected a nonempty vector and r >= 0')
    if r == 0:
        return np.zeros_like(y)
    u = np.sort(y)[::-1]
    css = np.cumsum(u) - r
    idx = np.arange(1, y.size + 1)
    active = u - css / idx > 0
    rho = idx[active][-1]
    theta = css[rho - 1] / rho
    return np.maximum(y - theta, 0.0)


def proj_l1(y, r=1.0):
    y = np.asarray(y, dtype=float)
    if r < 0:
        raise ValueError('r must be nonnegative')
    if np.abs(y).sum() <= r:
        return y.copy()
    return np.sign(y) * proj_simplex(np.abs(y), r)


def proj_l2(y, r=1.0):
    y = np.asarray(y, dtype=float)
    if r < 0:
        raise ValueError('r must be nonnegative')
    norm = np.linalg.norm(y)
    return y.copy() if norm <= r else y * (r / norm)


def proj_nuclear(Y, r=1.0):
    U, sv, Vt = np.linalg.svd(Y, full_matrices=False)
    return (U * proj_l1(sv, r)) @ Vt


def lmo_box(g, lo=0.0, hi=1.0):
    return np.where(np.asarray(g) <= 0, hi, lo).astype(float)


def lmo_simplex(g, r=1.0):
    s = np.zeros_like(g, dtype=float)
    s[np.argmin(g)] = r
    return s


def lmo_l1(g, r=1.0):
    s = np.zeros_like(g, dtype=float)
    i = np.argmax(np.abs(g))
    # For zero gradient, every feasible point is optimal; choose an atom.
    s[i] = -r if g[i] >= 0 else r
    return s


def lmo_l2(g, r=1.0):
    norm = np.linalg.norm(g)
    return np.zeros_like(g, dtype=float) if norm == 0 else -r * g / norm


def lmo_nuclear(G, r=1.0):
    """Return factors of an approximate LMO; svds does not certify its gap."""
    if r < 0:
        raise ValueError('r must be nonnegative')
    norm = spla.norm(G) if sp.issparse(G) else np.linalg.norm(G)
    if norm == 0 or r == 0:
        return np.zeros(G.shape[0]), np.zeros(G.shape[1])
    if min(G.shape) == 1:
        U, _, Vt = np.linalg.svd(G.toarray() if sp.issparse(G) else G, full_matrices=False)
    else:
        # A fixed start makes the educational experiment reproducible.
        U, _, Vt = spla.svds(G, k=1, which='LM', tol=1e-9,
                             v0=np.linspace(1., 2., min(G.shape)))
    return -r * U[:, 0], Vt[0]


class Trace:
    def __init__(self, name):
        self.name = name
        self.t0 = time.perf_counter()
        self.rows = []
        self.status = 'running'
        self.steps = []

    def add(self, f, crit, extra=0.0):
        self.rows.append((time.perf_counter() - self.t0, f, crit, extra))

    def __getattr__(self, item):
        cols = {'t': 0, 'fs': 1, 'crit': 2, 'extra': 3}
        if item in cols:
            return np.asarray(self.rows)[:, cols[item]]
        raise AttributeError(item)

    @property
    def niter(self):
        return len(self.steps)


def projected_gd(f, gradf, proj, x0, alpha=None, armijo=False, c1=0.1,
                 rho=0.5, tol=1e-8, max_iter=1000, name='PG', extra=None):
    """crit[k] is the mapping norm at x_k, with the step selected there."""
    if alpha is None or max_iter < 0 or tol < 0 or not 0 < rho < 1 or not 0 < c1 < 1:
        raise ValueError('Invalid step, budget, tolerance, or line-search parameters')
    x = np.array(x0, dtype=float)
    if not np.allclose(proj(x), x, atol=1e-12, rtol=1e-12):
        raise ValueError('x0 must be feasible')
    tr = Trace(name)
    for k in range(max_iter + 1):
        g, fx = gradf(x), f(x)
        a = float(alpha(k) if callable(alpha) else alpha)
        if a <= 0 or not np.isfinite(a):
            raise ValueError('alpha must be finite and positive')
        accepted = not armijo
        for attempt in range(50 if armijo else 1):
            xn = proj(x - a * g)
            if not armijo or f(xn) <= fx + c1 * inner(g, xn - x):
                accepted = True
                break
            if attempt < 49:
                a *= rho
        crit = np.linalg.norm(x - xn) / a
        tr.add(fx, crit, extra(x) if extra else 0.0)
        if not accepted:
            tr.status = 'line_search_failed'
            break
        if crit <= tol:
            tr.status = 'tolerance'
            break
        if k == max_iter:
            tr.status = 'iteration_limit'
            break
        tr.steps.append(a)
        x = xn
    return x, tr


def frank_wolfe(f, gradf, lmo, x0, step='2/(k+2)', tol=1e-8,
                max_iter=1000, name='FW', extra=None, exact=None, c1=0.1, rho=0.5):
    """x0 and lmo outputs must lie in Q; a certified gap requires an exact LMO."""
    if max_iter < 0 or tol < 0 or not 0 < c1 < 1 or not 0 < rho < 1:
        raise ValueError('Invalid stopping or line-search parameters')
    x = np.array(x0, dtype=float)
    tr = Trace(name)
    for k in range(max_iter + 1):
        g, fx = gradf(x), f(x)
        s = lmo(g)
        d = s - x
        gap = -inner(g, d)
        tr.add(fx, gap, extra(x) if extra else 0.0)
        if gap < -1e-9 * max(1., abs(fx)):
            raise ValueError('Negative gap: check feasibility and the LMO')
        if gap <= tol:
            tr.status = 'tolerance'
            break
        if k == max_iter:
            tr.status = 'iteration_limit'
            break
        if step == '2/(k+2)':
            a = 2. / (k + 2)
        elif step == 'exact':
            if exact is None:
                raise ValueError('Provide exact(x, d)')
            a = float(exact(x, d))
        elif step == 'armijo':
            a = 1.
            for attempt in range(50):
                if f(x + a * d) <= fx - c1 * a * gap:
                    break
                a *= rho
            else:
                tr.status = 'line_search_failed'
                break
        else:
            a = float(step)
        if not np.isfinite(a) or not 0 <= a <= 1:
            raise ValueError('FW step must lie in [0, 1]')
        tr.steps.append(a)
        x = x + a * d
    return x, tr
