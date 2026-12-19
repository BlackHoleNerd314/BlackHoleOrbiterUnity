import numpy as np
import pygame
import math
import sys

"""
Black Hole Orbiter:

Author: Erik Jorgensen
Date: 12/17/2026

Changelog... 


Comprehensive General Relativity Testing for a single particle(2009 to 2012) MATLAB and SCILAB:
    1: Tested against a single Lorentz trajectory and it agreed exactly,
        in the weak field limit only. 
    2: Tested against Kepler's orbits for a central mass, and it agreed exactly, 
        in the slow motion field limit only. 
    3: Tested against Schwarzschild geodesics for a central body, and it agreed exactly. 
    4: Tested against Kerr geodesics for a central body, and it agreed exactly. 
Comprehensive General Relativity Testing for many particles(2017 to late 2024) UNITY C# and Open Relativity:
    1: Tested against many Lorentz trajectories and it agreed exactly, 
        retardation in the view events was also doing its job correctly
        under a player boost, again only in the weak field limit. 
    2: Tested against the Newtonian N body problem, and it agreed exactly, 
        again only in the slow motion limit. 
    3: Tested a two body problem in full GR, beginning with two spin-0 particles, 
        no spin was introduced mid flight, and the orbit was decaying as expected. 
    4: Tested another two body problem in full GR, this time with spin, and the spin 
        transport equations were causing spin orbit and spin spin couplings. This is expected. 
    5: Tested against peters radial decay formula, and it disagreed by the wrong factors
        of distance vs mass, so a debug was needed. 
Debugging the peters inspiral formula(November 2025 to May 2026) PYTHON 3 going forward:
    1: Likely was a bug with the whole system, as GR is nonlinear, so if I was getting
        incorrect answers, the kerr-schild superposition for acceleration must have failed.
    2: But kerr-schild linearizes the metric for a single body, and allows retarded 
        accelerations in the newman janis trick for the Kerr solution. So if the glitch
        is of the code, and not of the physics, it must be in the pair acceleration find.
    3: Found the culprit! I was calculating the geodesic of a source respect to itself, 
        not for the particle, so all 4-velocities happened to be non-relativistic. So, 
        not only was the velocity wrong, it was always [1,0,0,0], but also the particle
        it was affecting was its own, not the source affecting the particle in its own frame. 
Fixed the particle to source bug in compute acceleration(October 2026) with Pygame going forward:
    1: After the fix a new bug surfaced where the Christoffels contracted with the
        co-vector(which reversed the direction of gravitational wave energy transfer),
        and I contracted the 4-vectors with the metric first to get the right index placement
        for the compute acceleration. 
    2: Compute acceleration is now consistent with the frame sandwhich used in build observer view, 
        such as when finding retarded events. Now both bugs are fixed, the orbit no longer explodes, 
        under attraction, and the decay due to gravitational waves agrees fully with peters formulae. 
Included full quantum mechanics not just a wick rotated nelson noise term(early November 2026): 
    1: A wick rotated noise does obey a kind of full quantum mechanics, but had to fix the wick rotated time bug. 
    2: Included the bohmian velocity, and osmotic velocity, to the nelson noise,
        and made compute acceleration dual use in computing the wavefunction at given retarded time. 
    3: Let the wavefunction be a hilbert space product between the 
        hydrogen atom orbitals(gravity active and not relativity), 
        and the klein gordon plane waves(relativity active and not gravity), 
        as ground state wavefunctions in their source rest frames, 
        hence the compute acceleration integration. 
    4: Fixed a bug where the transverse velocity would explode after a few iterations,
        and did so, by decoupling velocity integration handled by the christoffels,
        from the flattened velocity function which was outputing a velocity and thus 
        overwriting particle velocity, instead of particle position
        like nelson's velocities should update only. 
New Features for the new Relativistic Quantum Gravitational Simulator(late November 2026): 
    1: Introduced rebased caches, that per frame
        boosts all caches into the observer's rest frame: 
    2: Although slow for large numbers of data points, 
        it remains useful for later domain switching, 
        which I figured I should later include. 
        So I reimplimented it, and no bugs surfaced, even after temporarily 
        removing the lorentz boost to observer frame in view events. 
    3: Included an integrator fallback to other CGH domains,
        with relativistic, gravitational, and quantum flags, all set to true.
        And instead of changing scales, 
        I flagged the integrator to lesser versions of itself. No bugs surfaced. 
Computational efficiency bottlenecks fixed(first week of December 2026):
    1: trajectory history is a columnar NumPy cache.
        Particle history reads and writes go through TrajectoryCache
        arrays (append, copy_state, write, truncate, transform_inplace),
        not list-of-dict rows.
    2: per-particle dlambda. The passed dlambda is the longest
        step; |acceleration| shrinks it so distant bodies are not forced
        onto the close-encounter step.
    3: analytic Lorentz boosts and Rodrigues rotations replace expm.
        Kerr metric, its Kerr-Schild inverse, and Christoffel symbols
        are closed form. The einsum contraction is unchanged.
    4: Barnes-Hut octree. Cells smaller than one Planck length,
        or closer than BHTheta, stay exact. Distant cells are one monopole.
Testing compute speed for many particles(second week of 2026):         
    1: Created a new test scene with 100 to 500 particles, relativity
        set to true, no gravity or quantum, and it ran smoothly. 
    2: Set gravity and relativity to true, and the cube scene
        was now running smoothly. Even after setting all three to true, was
        it still playable. 
    3: Fixed a bug in the new test scene that only surfaced with all
        set to false, the cube and other scene continued to behave functionally. 
        Was a view/mutation problem in rebase_newtonian_observer.

"""

Relativity = True
Gravity = True
Quantum = True
# Largest |Δu| (or |Δs|) accepted in one step. The caller's dlambda is the
# ceiling: weak accelerations keep it, strong ones shrink until |a| * dλ = AccelStep.
AccelStep = 0.05
DlambdaFloorFrac = 1e-3
DlambdaGrow = 2.0
# Octree leaf size. The integrator is in Planck units, so 1 is one Planck length.
BHResolution = 1.0
# Accept a cell as a monopole when (cell width) / (distance) is below this.
BHTheta = 0.5


class TrajectoryCache:
    def __init__(self, capacity: int = 64):
        cap = max(int(capacity), 1)
        self._t = np.empty(cap, dtype=np.float64)
        self._pos = np.empty((cap, 4), dtype=np.float64)
        self._vel = np.empty((cap, 4), dtype=np.float64)
        self._spin = np.empty((cap, 4), dtype=np.float64)
        self._lam = np.empty(cap, dtype=np.float64)
        self.n = 0

    def __len__(self):
        return self.n

    def __bool__(self):
        return self.n > 0

    @property
    def t(self):
        return self._t[: self.n]

    @property
    def pos(self):
        return self._pos[: self.n]

    @property
    def vel(self):
        return self._vel[: self.n]

    @property
    def spin(self):
        return self._spin[: self.n]

    @property
    def lam(self):
        return self._lam[: self.n]

    def _grow(self, need: int) -> None:
        cap = int(self._t.shape[0])
        if need <= cap:
            return
        new_cap = cap
        while new_cap < need:
            new_cap *= 2
        n = self.n
        t = np.empty(new_cap, dtype=np.float64)
        pos = np.empty((new_cap, 4), dtype=np.float64)
        vel = np.empty((new_cap, 4), dtype=np.float64)
        spin = np.empty((new_cap, 4), dtype=np.float64)
        lam = np.empty(new_cap, dtype=np.float64)
        t[:n] = self._t[:n]
        pos[:n] = self._pos[:n]
        vel[:n] = self._vel[:n]
        spin[:n] = self._spin[:n]
        lam[:n] = self._lam[:n]
        self._t = t
        self._pos = pos
        self._vel = vel
        self._spin = spin
        self._lam = lam

    def snapshot(self, pos, vel, spin, lam):
        return self.append(pos, vel, spin, lam)

    def append(self, pos, vel=None, spin=None, lam=None, t=None):
        if vel is None and isinstance(pos, dict):
            entry = pos
            pos = entry["pos"]
            vel = entry["vel"]
            spin = entry["spin"]
            lam = entry["lam"]
            t = entry["t"]
        pos = np.asarray(pos, dtype=np.float64).reshape(4)
        vel = np.asarray(vel, dtype=np.float64).reshape(4)
        spin = np.asarray(spin, dtype=np.float64).reshape(4)
        if t is None:
            t = float(pos[0])
        i = self.n
        self._grow(i + 1)
        self._t[i] = float(t)
        self._pos[i, :] = pos
        self._vel[i, :] = vel
        self._spin[i, :] = spin
        self._lam[i] = float(lam)
        self.n = i + 1
        return i

    def copy_state(self, index):
        """Return copies of ``(pos, vel, spin, lam)`` for one live row."""
        i = self._index(index)
        return (
            self._pos[i].copy(),
            self._vel[i].copy(),
            self._spin[i].copy(),
            float(self._lam[i]),
        )

    def write(self, index, pos, vel, spin, lam, t=None):
        """Overwrite one live row from arrays. ``t`` defaults to ``pos[0]``."""
        i = self._index(index)
        pos = np.asarray(pos, dtype=np.float64).reshape(4)
        vel = np.asarray(vel, dtype=np.float64).reshape(4)
        spin = np.asarray(spin, dtype=np.float64).reshape(4)
        if t is None:
            t = float(pos[0])
        self._t[i] = float(t)
        self._pos[i, :] = pos
        self._vel[i, :] = vel
        self._spin[i, :] = spin
        self._lam[i] = float(lam)
        return i

    def truncate(self, n: int):
        self.n = max(0, min(int(n), self.n))
        return self

    def clear(self) -> None:
        self.n = 0

    def arrays(self):
        """Live columns ``(t, pos, vel, spin, lam)`` as views of length ``n``."""
        return self.t, self.pos, self.vel, self.spin, self.lam

    def _index(self, index: int) -> int:
        i = int(index)
        if i < 0:
            i += self.n
        if i < 0 or i >= self.n:
            raise IndexError("trajectory cache index out of range")
        return i

    def row(self, index: int) -> dict:
        i = self._index(index)
        return {
            "t": float(self._t[i]),
            "pos": self._pos[i].copy(),
            "vel": self._vel[i].copy(),
            "spin": self._spin[i].copy(),
            "lam": float(self._lam[i]),
        }

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.n)
            if step == 1:
                idx = None
                count = max(0, stop - start)
            else:
                idx = np.arange(start, stop, step)
                count = int(idx.shape[0])
            out = TrajectoryCache(max(count, 1))
            out.n = count
            if count == 0:
                return out
            if idx is None:
                out._t[:count] = self._t[start:stop]
                out._pos[:count] = self._pos[start:stop]
                out._vel[:count] = self._vel[start:stop]
                out._spin[:count] = self._spin[start:stop]
                out._lam[:count] = self._lam[start:stop]
            else:
                out._t[:count] = self._t[idx]
                out._pos[:count] = self._pos[idx]
                out._vel[:count] = self._vel[idx]
                out._spin[:count] = self._spin[idx]
                out._lam[:count] = self._lam[idx]
            return out
        return self.row(index)

    def __setitem__(self, index, entry):
        self.write(index, entry["pos"], entry["vel"], entry["spin"], entry["lam"], t=entry["t"])

    def __iter__(self):
        for i in range(self.n):
            yield self.row(i)

    def _bracket(self, t_query: float):
        n = self.n
        if n <= 0:
            raise IndexError("interpolate on an empty trajectory cache")
        t = self._t
        if n == 1 or t_query <= t[0]:
            return 0, 0, 0.0
        last = n - 1
        if t_query >= t[last]:
            return last, last, 0.0
        hi = int(np.searchsorted(t[:n], t_query, side="right"))
        if hi >= n:
            hi = last
        lo = hi - 1
        if lo < 0:
            return 0, 0, 0.0
        dt = float(t[hi] - t[lo])
        if dt < 1e-15:
            return lo, lo, 0.0
        frac = (float(t_query) - float(t[lo])) / dt
        return lo, hi, frac

    def interpolate_at(self, t_query: float):
        lo, hi, frac = self._bracket(float(t_query))
        if frac == 0.0:
            return (
                self._pos[lo].copy(),
                self._vel[lo].copy(),
                self._spin[lo].copy(),
                float(self._lam[lo]),
            )
        pos = self._pos[lo] + frac * (self._pos[hi] - self._pos[lo])
        vel = self._vel[lo] + frac * (self._vel[hi] - self._vel[lo])
        spin = self._spin[lo] + frac * (self._spin[hi] - self._spin[lo])
        lam = float(self._lam[lo] + frac * (self._lam[hi] - self._lam[lo]))
        return pos, vel, spin, lam

    def position_at(self, t_query: float) -> np.ndarray:
        lo, hi, frac = self._bracket(float(t_query))
        if frac == 0.0:
            return self._pos[lo].copy()
        return self._pos[lo] + frac * (self._pos[hi] - self._pos[lo])

    def transform_inplace(self, L, x_obs) -> None:
        n = self.n
        if n == 0:
            return
        L = np.asarray(L, dtype=np.float64).reshape(4, 4)
        x_obs = np.asarray(x_obs, dtype=np.float64).reshape(4)
        LT = np.ascontiguousarray(L.T)
        self._pos[:n] = (self._pos[:n] - x_obs) @ LT
        self._vel[:n] = self._vel[:n] @ LT
        self._spin[:n] = self._spin[:n] @ LT
        self._t[:n] = self._pos[:n, 0]
        order = np.argsort(self._t[:n], kind="mergesort")
        if n > 1 and not np.array_equal(order, np.arange(n)):
            self._t[:n] = self._t[:n][order]
            self._pos[:n] = self._pos[:n][order]
            self._vel[:n] = self._vel[:n][order]
            self._spin[:n] = self._spin[:n][order]
            self._lam[:n] = self._lam[:n][order]


def metric() -> np.ndarray:
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def _boost_rapidity_matrix(Kx: float, Ky: float, Kz: float) -> np.ndarray:
    K2 = Kx * Kx + Ky * Ky + Kz * Kz
    L = np.eye(4)
    if K2 == 0.0:
        return L
    phi = math.sqrt(K2)
    ch = math.cosh(phi)
    sh = math.sinh(phi)
    nx = Kx / phi
    ny = Ky / phi
    nz = Kz / phi
    L[0, 0] = ch
    L[0, 1] = nx * sh
    L[0, 2] = ny * sh
    L[0, 3] = nz * sh
    L[1, 0] = nx * sh
    L[2, 0] = ny * sh
    L[3, 0] = nz * sh
    f = ch - 1.0
    L[1, 1] = 1.0 + f * nx * nx
    L[1, 2] = f * nx * ny
    L[1, 3] = f * nx * nz
    L[2, 1] = f * ny * nx
    L[2, 2] = 1.0 + f * ny * ny
    L[2, 3] = f * ny * nz
    L[3, 1] = f * nz * nx
    L[3, 2] = f * nz * ny
    L[3, 3] = 1.0 + f * nz * nz
    return L


def _rodrigues_matrix(Jx: float, Jy: float, Jz: float) -> np.ndarray:
    J2 = Jx * Jx + Jy * Jy + Jz * Jz
    R4 = np.eye(4)
    if J2 == 0.0:
        return R4
    K = np.array([[0.0, -Jz, Jy],
                  [Jz, 0.0, -Jx],
                  [-Jy, Jx, 0.0]])
    phi = math.sqrt(J2)
    if phi < 1e-6:
        K2 = K @ K
        Rs = np.eye(3) + K + 0.5 * K2 + (K2 @ K) / 6.0 + (K2 @ K2) / 24.0
    else:
        s = math.sin(phi) / phi
        c = (1.0 - math.cos(phi)) / J2
        Rs = np.eye(3) + s * K + c * (K @ K)
    R4[1:, 1:] = Rs
    return R4


def _expm4(M: np.ndarray) -> np.ndarray:
    n1 = float(np.linalg.norm(M, ord=1))
    s = 0
    if n1 > 0.5:
        s = int(math.ceil(math.log2(n1 / 0.5)))
    A = M / (2 ** s)
    term = np.eye(4)
    out = np.eye(4)
    for k in range(1, 16):
        term = term @ A / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


def lorentz_transform_matrix(Kx: float, Ky: float, Kz: float,
                             Jx: float, Jy: float, Jz: float) -> np.ndarray:
    pure_K = Jx == 0.0 and Jy == 0.0 and Jz == 0.0
    pure_J = Kx == 0.0 and Ky == 0.0 and Kz == 0.0
    if pure_K and pure_J:
        return np.eye(4)
    if pure_K:
        return _boost_rapidity_matrix(Kx, Ky, Kz)
    if pure_J:
        return _rodrigues_matrix(Jx, Jy, Jz)
    M = np.array([[0.0, Kx, Ky, Kz],
                  [Kx, 0.0, -Jz, Jy],
                  [Ky, Jz, 0.0, -Jx],
                  [Kz, -Jy, Jx, 0.0]])
    return _expm4(M)


def boost_matrix_from_3vel(v3) -> np.ndarray:
    vx, vy, vz = float(v3[0]), float(v3[1]), float(v3[2])
    vmag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if vmag < 1e-14:
        return np.eye(4)
    vmag_c = min(vmag, 1.0 - 1e-10)
    rapidity = math.atanh(vmag_c)
    nx, ny, nz = vx / vmag, vy / vmag, vz / vmag
    return lorentz_transform_matrix(nx * rapidity, ny * rapidity, nz * rapidity,
                                    0.0, 0.0, 0.0)


def lorentz_inverse(Lambda: np.ndarray) -> np.ndarray:
    eta = metric()
    return eta @ Lambda.T @ eta


def rotation_to_align_spin(spin_unit) -> tuple:
    nx, ny, nz = float(spin_unit[0]), float(spin_unit[1]), float(spin_unit[2])
    cos_theta = max(-1.0, min(1.0, nz))
    if cos_theta > 1.0 - 1e-12:
        return np.eye(4), np.eye(4)
    if cos_theta < -1.0 + 1e-12:
        R = lorentz_transform_matrix(0, 0, 0, math.pi, 0, 0)
        R_inv = lorentz_transform_matrix(0, 0, 0, -math.pi, 0, 0)
        return R, R_inv
    theta = math.acos(cos_theta)
    sin_theta = math.sqrt(max(1.0 - cos_theta * cos_theta, 0.0))
    omx = theta * ny / sin_theta
    omy = -theta * nx / sin_theta
    omz = 0.0
    R = lorentz_transform_matrix(0, 0, 0, omx, omy, omz)
    R_inv = lorentz_transform_matrix(0, 0, 0, -omx, -omy, omz)
    return R, R_inv


def interval(v: np.ndarray) -> float:
    return -v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]


def normalize_4velocity(u: np.ndarray) -> np.ndarray:
    n2 = interval(u)
    if abs(n2) < 1e-14:
        return u
    return u / math.sqrt(max(-n2, 1e-14))


def normalize_4spin(j: np.ndarray) -> np.ndarray:
    n2 = interval(j)
    if abs(n2) < 1e-14:
        return j
    return j / math.sqrt(max(n2, 1e-14))


def four_velocity_from_3velocity(v3) -> np.ndarray:
    vx, vy, vz = float(v3[0]), float(v3[1]), float(v3[2])
    vmag = math.sqrt(vx * vx + vy * vy + vz * vz)
    vmag = min(vmag, 1.0 - 1e-10)
    gamma = 1.0 / math.sqrt(1.0 - vmag * vmag)
    return np.array([gamma, gamma * vx, gamma * vy, gamma * vz])


def three_velocity_from_4velocity(u: np.ndarray) -> np.ndarray:
    if abs(u[0]) < 1e-14:
        return np.zeros(3)
    return u[1:4] / u[0]


def _ks_r(a: float, x: float, y: float, z: float) -> float:
    R2 = x * x + y * y + z * z
    Ra = R2 - a * a
    b3 = math.sqrt(Ra * Ra + 4.0 * a * a * z * z)
    r2 = (Ra + b3) * 0.5
    return math.sqrt(max(r2, 0.0))


def _ks_H(m: float, a: float, r: float, z: float) -> float:
    denom = r ** 4 + a * a * z * z
    if denom < 1e-30:
        return 0.0
    return 2.0 * m * r ** 3 / denom


def _ks_L(a: float, r: float, x: float, y: float, z: float) -> np.ndarray:
    L = np.zeros(4)
    denom = r * r + a * a
    L[0] = 1
    if denom > 1e-30:
        L[1] = (r * x + a * y) / denom
        L[2] = (r * y - a * x) / denom
    if r > 1e-30:
        L[3] = z / r
    return L


def _ks_derivatives(m: float, a: float, x: float, y: float, z: float):
    R2 = x * x + y * y + z * z
    Ra = R2 - a * a
    b3 = math.sqrt(Ra * Ra + 4.0 * a * a * z * z)
    r2 = (Ra + b3) * 0.5
    r = math.sqrt(max(r2, 0.0))
    H = _ks_H(m, a, r, z)
    L = _ks_L(a, r, x, y, z)
    dH = np.zeros(3)
    dL = np.zeros((3, 4))
    if r < 1e-30 or b3 < 1e-30:
        return H, L, dH, dL
    cxy = 1.0 + Ra / b3
    cz = 1.0 + (Ra + 2.0 * a * a) / b3
    s = 0.5 / r
    drx = x * cxy * s
    dry = y * cxy * s
    drz = z * cz * s
    D = r ** 4 + a * a * z * z
    if D >= 1e-30:
        r3 = r * r * r
        N = 2.0 * m * r3
        dr = (drx, dry, drz)
        for k in range(3):
            dN = 6.0 * m * r * r * dr[k]
            dD = 4.0 * r3 * dr[k]
            if k == 2:
                dD += 2.0 * a * a * z
            dH[k] = (dN * D - N * dD) / (D * D)
    Q = r * r + a * a
    if Q > 1e-30:
        num1 = r * x + a * y
        num2 = r * y - a * x
        dnum1 = (drx * x + r, dry * x + a, drz * x)
        dnum2 = (drx * y - a, dry * y + r, drz * y)
        dr = (drx, dry, drz)
        QQ = Q * Q
        for k in range(3):
            dQ = 2.0 * r * dr[k]
            dL[k, 1] = (dnum1[k] * Q - num1 * dQ) / QQ
            dL[k, 2] = (dnum2[k] * Q - num2 * dQ) / QQ
    if r > 1e-30:
        r2i = 1.0 / (r * r)
        dL[0, 3] = -z * drx * r2i
        dL[1, 3] = -z * dry * r2i
        dL[2, 3] = (r - z * drz) * r2i
    return H, L, dH, dL


def kerr_tetrad_restframe(m: float, a: float, x3) -> np.ndarray:
    x, y, z = float(x3[0]), float(x3[1]), float(x3[2])
    eta = metric()
    r = _ks_r(a, x, y, z)
    H = _ks_H(m, a, r, z)
    L = _ks_L(a, r, x, y, z)
    l = eta @ L
    e = np.eye(4) + 0.5 * H * np.outer(L, l)
    return e


def kerr_metric_restframe(m: float, a0: float, x3) -> np.ndarray:
    x, y, z = float(x3[0]), float(x3[1]), float(x3[2])
    r = _ks_r(a0, x, y, z)
    H = _ks_H(m, a0, r, z)
    L = _ks_L(a0, r, x, y, z)
    eta = metric()
    return eta + H * np.outer(L, L)


def kerr_metric_inverse_restframe(m: float, a0: float, x3) -> np.ndarray:
    x, y, z = float(x3[0]), float(x3[1]), float(x3[2])
    r = _ks_r(a0, x, y, z)
    H = _ks_H(m, a0, r, z)
    L = _ks_L(a0, r, x, y, z)
    eta = metric()
    l = eta @ L
    return eta - H * np.outer(l, l)


def christoffel_fd(x3, m: float, a: float, eps: float = 1e-6) -> np.ndarray:
    x, y, z = float(x3[0]), float(x3[1]), float(x3[2])
    H, L, dH, dL = _ks_derivatives(m, a, x, y, z)
    dg = np.zeros((4, 4, 4))
    for k in range(3):
        dg[k + 1] = (dH[k] * np.outer(L, L)
                     + H * (np.outer(dL[k], L) + np.outer(L, dL[k])))
    ginv = kerr_metric_inverse_restframe(m, a, x3)
    return 0.5 * (np.einsum('mn,anb->mab', ginv, dg)
                  + np.einsum('mn,bna->mab', ginv, dg)
                  - np.einsum('mn,nab->mab', ginv, dg))


def geodesic_acceleration(u: np.ndarray, Gamma: np.ndarray) -> np.ndarray:
    return -np.einsum('mab,a,b->m', Gamma, u, u)


def geodesic_spin_transport(j: np.ndarray, u: np.ndarray, Gamma: np.ndarray) -> np.ndarray:
    return -np.einsum('mab,a,b->m', Gamma, j, u)


def Initialize_spin_vector(j: np.ndarray, u: np.ndarray):
    j[0] = (j[1] * u[1] + j[2] * u[2] + j[3] * u[3]) / u[0]
    return j


class Particle:
    def __init__(self, pos4: np.ndarray, vel4: np.ndarray, spin4: np.ndarray,
                 mass: float,
                 name: str = ""):
        self.pos = pos4.astype(float).copy()
        self.vel = normalize_4velocity(vel4.astype(float).copy())
        self.spin = Initialize_spin_vector(spin4.astype(float).copy(), self.vel)
        self.mass = mass
        self.name = name
        self.proper_time: float = 0.0
        self._cache = TrajectoryCache()
        self._cache.append(self.pos, self.vel, self.spin, self.proper_time)
        self.parent_ids = []
        self.children = []
        self.birth_time = None
        self.death_time = None
        self.is_ghost = False
        self.dlambda = None

    def _snapshot(self) -> dict:
        if self._cache:
            pos, vel, spin, lam = self._cache.copy_state(-1)
            return {
                't': float(self._cache.t[-1]),
                'pos': pos,
                'vel': vel,
                'spin': spin,
                'lam': lam,
            }
        return {
            't': float(self.pos[0]),
            'pos': self.pos.copy(),
            'vel': self.vel.copy(),
            'spin': self.spin.copy(),
            'lam': self.proper_time,
        }

    def record(self) -> None:
        self._cache.append(self.pos, self.vel, self.spin, self.proper_time)

    @property
    def coord_time(self) -> float:
        return float(self.pos[0])

    @property
    def cache_t_min(self) -> float:
        return float(self._cache.t[0])

    @property
    def cache_t_max(self) -> float:
        return float(self._cache.t[self._cache.n - 1])

    def interpolate_at(self, t_query: float):
        return self._cache.interpolate_at(t_query)

    def retarded_position(self, observer_pos4: np.ndarray,
                          tol: float = 1e-10, max_iter: int = 64):
        t_obs = float(observer_pos4[0])
        x_obs = observer_pos4[1:4]
        t_lo = self.cache_t_min
        t_hi = min(self.cache_t_max, t_obs)
        if t_hi <= t_lo:
            return self._cache.copy_state(0)

        def residual(t_ret: float) -> float:
            pos_r = self._cache.position_at(t_ret)
            dx = pos_r[1:4] - x_obs
            dist = math.sqrt(float(np.dot(dx, dx)))
            return (t_obs - t_ret) - dist

        f_lo = residual(t_lo)
        f_hi = residual(t_hi)
        if f_lo * f_hi > 0:
            t_ret = t_lo if abs(f_lo) < abs(f_hi) else t_hi
        else:
            for _ in range(max_iter):
                t_mid = 0.5 * (t_lo + t_hi)
                f_mid = residual(t_mid)
                if abs(f_mid) < tol:
                    break
                if f_lo * f_mid <= 0.0:
                    t_hi = t_mid
                    f_hi = f_mid
                else:
                    t_lo = t_mid
                    f_lo = f_mid
            t_ret = 0.5 * (t_lo + t_hi)
        return self.interpolate_at(t_ret)


def QuantumRestWave(pos4: np.ndarray, M: float) -> complex:
    B2 = (M * pos4[0])
    A2 = 0
    B1 = - (M ** 5 * pos4[0] / 2)
    A1 = (-M ** 3 * np.sqrt(pos4[1] ** 2 + pos4[2] ** 2 + pos4[3] ** 2))
    if Relativity and Gravity:
        B = B1 + B2
        A = A1 + A2
    elif Relativity and not Gravity:
        B = B2
        A = A2
    elif Gravity and not Relativity:
        B = B1
        A = A1
    elif not Gravity and not Relativity:
        B = 0
        A = 0
    return np.exp(A + B * 1j)


_OCT_OFF = np.array([
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
], dtype=np.float64)

_bh_tree = None


def _octant(pos, center) -> int:
    i = 0
    if pos[0] >= center[0]:
        i |= 1
    if pos[1] >= center[1]:
        i |= 2
    if pos[2] >= center[2]:
        i |= 4
    return i


class _CellSource:
    """Instantaneous monopole. Distant cells have no worldline of their own."""

    def __init__(self, pos, vel, spin, mass):
        self.pos = pos
        self.vel = vel
        self.spin = spin
        self.mass = mass
        self.name = ""

    def retarded_position(self, observer_pos4, tol: float = 1e-10, max_iter: int = 64):
        return self.pos.copy(), self.vel.copy(), self.spin.copy(), 0.0


class _BHNode:
    def __init__(self, center, size: float):
        self.center = np.asarray(center, dtype=np.float64)
        self.size = float(size)
        self.particles = []
        self.children = None
        self.count = 0
        self._mass = 0.0
        self._com = np.zeros(3, dtype=np.float64)
        self._mom = np.zeros(4, dtype=np.float64)
        self._spin_m = np.zeros(4, dtype=np.float64)
        self._t_m = 0.0
        self.source = None

    def insert(self, p) -> None:
        m = float(p.mass)
        self.count += 1
        self._mass += m
        self._com += m * p.pos[1:4]
        self._mom += m * p.vel
        self._spin_m += m * p.spin
        self._t_m += m * float(p.pos[0])
        if self.children is not None:
            self._place(p)
            return
        self.particles.append(p)
        if len(self.particles) > 1 and self.size > BHResolution:
            self._split()

    def _split(self) -> None:
        pts = self.particles
        self.particles = []
        self.children = [None] * 8
        for p in pts:
            self._place(p)

    def _place(self, p) -> None:
        i = _octant(p.pos[1:4], self.center)
        child = self.children[i]
        if child is None:
            child = _BHNode(
                self.center + _OCT_OFF[i] * (self.size * 0.25),
                self.size * 0.5,
            )
            self.children[i] = child
        child.insert(p)

    def finalize(self) -> None:
        if self.count > 1 and self._mass > 0.0:
            inv = 1.0 / self._mass
            com = self._com * inv
            vel = self._mom * inv
            spin = self._spin_m * inv
            if Relativity:
                vel = normalize_4velocity(vel)
            else:
                vel = np.array(vel, dtype=np.float64, copy=True)
                vel[0] = 1.0
            self.source = _CellSource(
                np.array([self._t_m * inv, com[0], com[1], com[2]], dtype=np.float64),
                vel,
                spin,
                self._mass,
            )
        if self.children is not None:
            for child in self.children:
                if child is not None:
                    child.finalize()

    def _accept_monopole(self, x3) -> bool:
        if self.source is None:
            return False
        dx = x3 - self.source.pos[1:4]
        dist = math.sqrt(float(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]))
        return self.size / max(dist, 1e-30) < BHTheta

    def kerr(self, particle, pos4_eps):
        du_total = np.zeros(4)
        dj_total = np.zeros(4)
        Psi = 0 + 0j
        x3 = particle.pos[1:4]

        def walk(node):
            nonlocal Psi
            if node is None or node.count == 0:
                return
            if node.children is None or node.size <= BHResolution or node.count == 1:
                for src in node.particles:
                    du, dj, psi = _kerr_pair(particle, src, pos4_eps)
                    du_total[0] += du[0]
                    du_total[1] += du[1]
                    du_total[2] += du[2]
                    du_total[3] += du[3]
                    dj_total[0] += dj[0]
                    dj_total[1] += dj[1]
                    dj_total[2] += dj[2]
                    dj_total[3] += dj[3]
                    Psi += psi
                return
            if node._accept_monopole(x3):
                du, dj, psi = _kerr_pair(particle, node.source, pos4_eps)
                du_total[0] += du[0]
                du_total[1] += du[1]
                du_total[2] += du[2]
                du_total[3] += du[3]
                dj_total[0] += dj[0]
                dj_total[1] += dj[1]
                dj_total[2] += dj[2]
                dj_total[3] += dj[3]
                Psi += psi
                return
            for child in node.children:
                walk(child)

        walk(self)
        return du_total, dj_total, Psi

    def newton(self, particle) -> np.ndarray:
        du_total = np.zeros(4)
        x3 = particle.pos[1:4]

        def walk(node):
            if node is None or node.count == 0:
                return
            if node.children is None or node.size <= BHResolution or node.count == 1:
                for src in node.particles:
                    dx_src = (particle.pos - src.pos)[1:4]
                    r = np.linalg.norm(dx_src)
                    du_total[1:4] += -src.mass * dx_src / r ** 3
                return
            if node._accept_monopole(x3):
                dx_src = (particle.pos - node.source.pos)[1:4]
                r = np.linalg.norm(dx_src)
                du_total[1:4] += -node.source.mass * dx_src / r ** 3
                return
            for child in node.children:
                walk(child)

        walk(self)
        return du_total


def BarnesHutTree(sources) -> _BHNode:
    if not sources:
        root = _BHNode(np.zeros(3, dtype=np.float64), BHResolution)
        return root
    lo = np.array(sources[0].pos[1:4], dtype=np.float64, copy=True)
    hi = lo.copy()
    for src in sources[1:]:
        x = src.pos[1:4]
        lo = np.minimum(lo, x)
        hi = np.maximum(hi, x)
    center = 0.5 * (lo + hi)
    size = float(np.max(hi - lo))
    if size < BHResolution:
        size = BHResolution
    else:
        size *= 1.0 + 1e-9
    root = _BHNode(center, size)
    for src in sources:
        root.insert(src)
    root.finalize()
    return root


def _bind_tree(sources):
    global _bh_tree
    if sources is not None and len(sources) >= 2 and (Gravity or Quantum):
        _bh_tree = BarnesHutTree(sources)
    else:
        _bh_tree = None


def _enter_tree(sources) -> bool:
    """Build a tree only if the caller does not already hold one.

    Sources stay put while one particle takes its substeps, so the tree
    built for that advance is reused instead of rebuilt every kick.
    """
    global _bh_tree
    if _bh_tree is not None:
        return False
    _bind_tree(sources)
    return True


def _leave_tree(owned: bool) -> None:
    global _bh_tree
    if owned:
        _bh_tree = None


def _kerr_pair(particle, src, pos4_eps):
    x_ret, u_ret, j_ret, lam_ret = src.retarded_position(particle.pos)
    v3_src = three_velocity_from_4velocity(u_ret)
    Lambda_to_src = boost_matrix_from_3vel(-v3_src)
    Lambda_from_src = lorentz_inverse(Lambda_to_src)
    u_part = Lambda_to_src @ particle.vel
    j_part = Lambda_to_src @ particle.spin
    dx_src = Lambda_to_src @ (particle.pos - x_ret)
    j_src = Lambda_to_src @ j_ret
    norm_j_src = normalize_4spin(j_src)
    spin_a = math.sqrt(max(interval(j_src), 1e-14))
    if spin_a > 1e-14:
        spin_unit = (norm_j_src[1], norm_j_src[2], norm_j_src[3])
    else:
        spin_unit = np.array([0.0, 0.0, 1.0])
    R_to_z, R_from_z = rotation_to_align_spin(spin_unit)
    Q_dx_src = Lambda_to_src @ ((particle.pos + pos4_eps) - x_ret)
    dx_rot = R_to_z @ dx_src
    u_rot = R_to_z @ u_part
    j_rot = R_to_z @ j_part
    Q_dx_rot = R_to_z @ Q_dx_src
    psi = QuantumRestWave(Q_dx_rot, src.mass)
    x_rel = dx_rot[1:4]
    u_rot0 = - metric() @ u_rot
    j_rot0 = metric() @ j_rot
    Gamma = christoffel_fd(x_rel, src.mass, spin_a)
    du_rot = geodesic_acceleration(u_rot0, Gamma)
    dj_rot = geodesic_spin_transport(j_rot0, u_rot0, Gamma)
    du_src_frame = R_from_z @ du_rot
    dj_src_frame = R_from_z @ dj_rot
    return Lambda_from_src @ du_src_frame, Lambda_from_src @ dj_src_frame, psi


def acceleration_and_quantum_wave(particle: Particle,
                                  sources: list, pos4_eps: np.ndarray) -> tuple:
    if _bh_tree is not None:
        return _bh_tree.kerr(particle, pos4_eps)
    du_total = np.zeros(4)
    dj_total = np.zeros(4)
    Psi = 0 + 0j
    for src in sources:
        du, dj, psi = _kerr_pair(particle, src, pos4_eps)
        du_total += du
        dj_total += dj
        Psi += psi
    return du_total, dj_total, Psi


def QuantumPath(particle, sources, M: float) -> np.ndarray:
    _, _, Psi0 = acceleration_and_quantum_wave(particle, sources, np.array([0, 0, 0, 0]))
    _, _, PsiT = acceleration_and_quantum_wave(particle, sources, np.array([1, 0, 0, 0]))
    _, _, PsiX = acceleration_and_quantum_wave(particle, sources, np.array([0, 1, 0, 0]))
    _, _, PsiY = acceleration_and_quantum_wave(particle, sources, np.array([0, 0, 1, 0]))
    _, _, PsiZ = acceleration_and_quantum_wave(particle, sources, np.array([0, 0, 0, 1]))
    Dpsi = np.array([0, 0, 0, 0], dtype=complex)
    Dpsi[0] = PsiT - Psi0
    Dpsi[1] = PsiX - Psi0
    Dpsi[2] = PsiY - Psi0
    Dpsi[3] = PsiZ - Psi0
    phase_complex = - metric() @ Dpsi / (M * (Psi0 + 1))
    u = np.real(phase_complex)
    v = np.imag(phase_complex)
    return v + u


def QuantumNoise(particle: Particle, dlambda: float) -> np.ndarray:
    M = particle.mass
    v4 = particle.vel
    dr = np.sqrt(dlambda / M)
    deltaX = np.zeros((4))
    deltaX[0] = 0
    deltaX[1] = np.random.normal() * dr
    deltaX[2] = np.random.normal() * dr
    deltaX[3] = np.random.normal() * dr
    v3 = three_velocity_from_4velocity(v4)
    if Relativity:
        Lambda_from_rest = boost_matrix_from_3vel(v3)
    else:
        Lambda_from_rest = np.eye(4)
    dX4 = Lambda_from_rest @ deltaX
    return dX4


def flatten_quantum_velocity(vel4: np.ndarray, Q_vel4: np.ndarray, dlambda) -> np.ndarray:
    v3 = three_velocity_from_4velocity(vel4)
    if Relativity:
        Lambda_to_rest = boost_matrix_from_3vel(-v3)
    else:
        Lambda_to_rest = np.eye(4)
    Q_rest = Lambda_to_rest @ Q_vel4
    rest = Lambda_to_rest @ vel4
    Q_rest[0] = 0
    dx4 = lorentz_inverse(Lambda_to_rest) @ (Q_rest + rest) * dlambda
    return dx4


def _motion_scale(du, dj=None) -> float:
    scale = float(np.linalg.norm(du))
    if dj is not None:
        scale = max(scale, float(np.linalg.norm(dj)))
    return scale


def choose_dlambda(particle: Particle, dlambda: float, du, dj=None) -> float:
    """Longest stable step at or below ``dlambda`` for this acceleration.

    Feeble ``|du|`` (and ``|dj|``) keeps the caller's step. A large
    acceleration shortens it so the 4-velocity changes by about ``AccelStep``.
    The chosen step is stored on ``particle.dlambda``.
    """
    ceiling = float(dlambda)
    if ceiling <= 0.0:
        particle.dlambda = ceiling
        return ceiling
    acc = _motion_scale(du, dj)
    floor = ceiling * DlambdaFloorFrac
    if acc < 1e-18:
        target = ceiling
    else:
        target = AccelStep / acc
        if target < floor:
            target = floor
        if target > ceiling:
            target = ceiling
    prev = particle.dlambda
    if prev is None or prev <= 0.0 or target < prev:
        step = target
    else:
        step = min(target, float(prev) * DlambdaGrow)
    particle.dlambda = step
    return step


def euler_step(particle: Particle, dlambda: float,
               sources: list) -> None:
    owned = _enter_tree(sources)
    try:
        if Gravity:
            du, dj, _ = acceleration_and_quantum_wave(particle, sources, np.zeros(4))
            dlambda = choose_dlambda(particle, dlambda, du, dj)
            particle.vel = particle.vel + du * dlambda
            particle.spin = particle.spin + dj * dlambda
        else:
            particle.dlambda = float(dlambda)
        if Quantum:
            Q_vel = QuantumPath(particle, sources, particle.mass)
            dx4 = flatten_quantum_velocity(particle.vel, Q_vel, dlambda)
            dX4 = dx4 + QuantumNoise(particle, dlambda)
            particle.pos += dX4
        else:
            particle.pos += particle.vel * dlambda
        particle.proper_time += dlambda
        particle.record()
    finally:
        _leave_tree(owned)


def advance_to_coord_time(particle: Particle, t_target: float,
                          dlambda: float, sources: list,
                          integrator=euler_step) -> None:
    owned = _enter_tree(sources)
    try:
        while (particle.coord_time < t_target):
            integrator(particle, dlambda, sources)
    finally:
        _leave_tree(owned)


def build_observer_view(observer: Particle,
                        particles: list,
                        ghosts: list = None):
    if ghosts is None:
        ghosts = []
    x_obs = observer.pos.copy()
    u_obs = observer.vel.copy()
    if Relativity:
        v3_obs = three_velocity_from_4velocity(u_obs)
        Lambda_to_obs = boost_matrix_from_3vel(-v3_obs)
        candidates = list(particles) + list(ghosts)
    else:
        Lambda_to_obs = np.eye(4)
        candidates = list(particles)
    events = []
    for src in candidates:
        if src is observer:
            continue
        if Relativity:
            x_ret, u_ret, j_ret, lam_ret = src.retarded_position(x_obs)
            t_ret = float(x_ret[0])
            if src.birth_time is not None:
                if t_ret < src.birth_time + 1e-8:
                    continue
                if abs(t_ret - src.cache_t_min) < 1e-8:
                    continue
            if src.death_time is not None:
                if t_ret >= src.death_time - 1e-6:
                    continue
                if t_ret >= src.cache_t_max - 1e-6:
                    continue
        else:
            x_ret = src.pos
            u_ret = src.vel
            j_ret = src.spin
            lam_ret = x_obs[0]
            t_ret = float(lam_ret)
        dx_lab = x_ret - x_obs
        dx_obs = Lambda_to_obs @ dx_lab
        U_obs = Lambda_to_obs @ u_ret
        J_obs = Lambda_to_obs @ j_ret
        events.append({
            'name': src.name,
            'x4_obs': dx_obs,
            'v4_obs': U_obs,
            'j4_obs': J_obs,
            'lambda_src_ret': lam_ret,
            'src_mass': src.mass,
            'is_ghost': src.is_ghost,
            'death_time': src.death_time,
            't_ret': t_ret,
        })
    return events


def newtonian_gravity(particle: Particle,
                      sources: list) -> np.ndarray:
    if _bh_tree is not None:
        return _bh_tree.newton(particle)
    du_total = np.zeros(4)
    for src in sources:
        dx_src = (particle.pos - src.pos)[1:4]
        r = np.linalg.norm(dx_src)
        du = np.zeros(4)
        du[1:4] = - src.mass * dx_src / r ** 3
        du_total += du
    return du_total


def newton_step(particle: Particle,
                sources: list, dlambda: float) -> None:
    owned = _enter_tree(sources)
    try:
        if Gravity:
            du = newtonian_gravity(particle, sources)
            dlambda = choose_dlambda(particle, dlambda, du)
            particle.vel = particle.vel + du * dlambda
        else:
            particle.dlambda = float(dlambda)
        particle.vel[0] = 1
        if Quantum:
            Q_vel = QuantumPath(particle, sources, particle.mass)
            dx4 = flatten_quantum_velocity(particle.vel, Q_vel, dlambda)
            dX4 = dx4 + QuantumNoise(particle, dlambda)
            particle.pos += dX4
        else:
            particle.pos = particle.pos + particle.vel * dlambda
        particle.proper_time += dlambda
        particle.pos[0] = particle.proper_time
    finally:
        _leave_tree(owned)


def newton_integrator(particle: Particle, dlambda: float, sources: list) -> None:
    """euler_step argument order, so advance_to_coord_time can drive Newton steps."""
    newton_step(particle, sources, dlambda)


def rebase_newtonian_observer(particles: list, observer_name: str):
    particles_by_name = {p.name: p for p in particles}
    observer = particles_by_name[observer_name]
    v3_obs = observer.vel[1:4].copy()
    x3_obs = observer.pos[1:4].copy()
    for p in particles:
        p.vel[1:4] -= v3_obs
        p.pos[1:4] -= x3_obs
        p.vel[0] = 1
        p.pos[0] = observer.pos[0]
    observer.vel = np.array([1, 0, 0, 0])
    observer.pos[1:4] = np.array([0, 0, 0])
    return particles


def run_nbody_step(particles: list,
                   ghosts: list,
                   observer_name: str,
                   dlambda: float):
    particles_by_name = {p.name: p for p in particles}
    observer = particles_by_name[observer_name]
    other_particles = [p for p in particles if p is not observer]
    if Relativity:
        euler_step(observer, dlambda, other_particles)
        t_target = observer.coord_time
        for p in other_particles:
            p_sources = [q for q in particles if q is not p]
            advance_to_coord_time(p, t_target, dlambda, p_sources)
    else:
        newton_step(observer, other_particles, dlambda)
        t_target = float(observer.coord_time) + float(dlambda)
        for p in particles:
            p_sources = [q for q in particles if q is not p]
            advance_to_coord_time(p, t_target, dlambda, p_sources, integrator=newton_integrator)
    view_events = build_observer_view(observer, particles, ghosts)
    t_target = observer.coord_time
    return view_events, t_target, particles, ghosts


def rebind_observer(observer, particles):
    if observer in particles:
        return observer
    for p in particles:
        if observer.name in p.parent_ids:
            return p
    return min(
        particles,
        key=lambda p: np.linalg.norm(p.pos - observer.pos)
    )


def relative_ks_r(p_obs: Particle, p_src: Particle) -> float:
    x_ret0, u_ret0, j_ret0, lam_ret0 = p_src.retarded_position(p_obs.pos.copy())
    v3_src = three_velocity_from_4velocity(u_ret0)
    Lambda_to_src = boost_matrix_from_3vel(-v3_src)
    dx_src = Lambda_to_src @ (p_obs.pos - x_ret0)
    j_src = Lambda_to_src @ j_ret0
    spin_a = math.sqrt(max(interval(j_src), 1e-14))
    if spin_a > 1e-14:
        norm_j = normalize_4spin(j_src)
        spin_unit = (norm_j[1], norm_j[2], norm_j[3])
    else:
        spin_unit = np.array([0.0, 0.0, 1.0])
    R_to_z, _ = rotation_to_align_spin(spin_unit)
    dx_rot = R_to_z @ dx_src
    x_rel = dx_rot[1:4]
    return _ks_r(spin_a, x_rel[0], x_rel[1], x_rel[2])


def is_singularity(p1: Particle, p2: Particle, eps: float = 1) -> bool:
    r12 = relative_ks_r(p1, p2)
    r21 = relative_ks_r(p2, p1)
    return min(r12, r21) < eps


def renorm_via_tetrad(V_lab: np.ndarray,
                      src: Particle,
                      obs_pos: np.ndarray) -> np.ndarray:
    v3_src = three_velocity_from_4velocity(src.vel)
    Lambda_to_src = boost_matrix_from_3vel(-v3_src)
    Lambda_from_src = lorentz_inverse(Lambda_to_src)
    V_src = Lambda_to_src @ V_lab
    dx_src = Lambda_to_src @ (obs_pos - src.pos)
    j_src = Lambda_to_src @ src.spin
    spin_a = math.sqrt(max(interval(j_src), 1e-14))
    if spin_a > 1e-14:
        norm_j = normalize_4spin(j_src)
        spin_unit = (norm_j[1], norm_j[2], norm_j[3])
    else:
        spin_unit = np.array([0.0, 0.0, 1.0])
    R_to_z, R_from_z = rotation_to_align_spin(spin_unit)
    V_rot = R_to_z @ V_src
    dx_rot = R_to_z @ dx_src
    x_rel = dx_rot[1:4]
    e = kerr_tetrad_restframe(src.mass, spin_a, x_rel).copy()
    e_map = e.T
    V_local = e_map @ V_rot
    V_src_frame = R_from_z @ V_local
    V_lab_ren = Lambda_from_src @ V_src_frame
    return V_lab_ren


def merge_particles_tetrad(p1: Particle, p2: Particle) -> Particle:
    P1 = p1.mass * p1.vel
    P2 = p2.mass * p2.vel
    J1 = p1.spin.copy() * p1.mass
    J2 = p2.spin.copy() * p2.mass
    P1_ren = renorm_via_tetrad(P1, p2, p1.pos)
    J1_ren = renorm_via_tetrad(J1, p2, p1.pos)
    P2_ren = renorm_via_tetrad(P2, p1, p2.pos)
    J2_ren = renorm_via_tetrad(J2, p1, p2.pos)
    P_new = P1_ren + P2_ren
    m_new = math.sqrt(max(-(interval(P_new)), 1e-14))
    u_new = P_new / m_new
    X3 = (p1.pos - p2.pos)
    P3 = (p1.vel * p1.mass - p2.vel * p2.mass)
    v3_new = three_velocity_from_4velocity(u_new)
    Lambda_to_rest = boost_matrix_from_3vel(-v3_new)
    X0 = Lambda_to_rest @ X3
    P0 = Lambda_to_rest @ P3
    J3_rest = np.array([0,
                        P0[2] * X0[3] - X0[2] * P0[3],
                        P0[3] * X0[1] - X0[3] * P0[1],
                        P0[1] * X0[2] - X0[1] * P0[2]])
    Lambda_from_rest = lorentz_inverse(Lambda_to_rest)
    J3 = Lambda_from_rest @ J3_rest
    J_new = (J1_ren + J2_ren + J3) / m_new
    x_new = (p1.mass * p1.pos + p2.mass * p2.pos) / (p1.mass + p2.mass)
    merged = Particle(
        pos4=x_new,
        vel4=u_new,
        spin4=J_new,
        mass=m_new,
        name=f"{p1.name}+{p2.name}"
    )
    merged.parent_ids = [p1.name, p2.name]
    p1.children.append(merged)
    p2.children.append(merged)
    return merged


def horizon_radius(p: Particle) -> float:
    M = p.mass
    return 2 * M


def check_merger_condition(p1: Particle, p2: Particle) -> bool:
    x1 = p1.pos[1:4]
    x2 = p2.pos[1:4]
    r12 = float(np.linalg.norm(x1 - x2))
    R1 = horizon_radius(p1)
    R2 = horizon_radius(p2)
    return r12 <= (R1 + R2)


def apply_mergers(particles, ghosts, dlambda_plunge=1, max_plunge_steps=2000):
    new_live = []
    new_ghosts = list(ghosts)
    skip = set()
    for i, p1 in enumerate(particles):
        if i in skip:
            continue
        for j, p2 in enumerate(particles):
            if j <= i or j in skip:
                continue
            if not check_merger_condition(p1, p2):
                continue
            singularity_hit = False
            for _ in range(max_plunge_steps):
                if is_singularity(p1, p2):
                    singularity_hit = True
                    break
                try:
                    len1 = len(p1._cache)
                    len2 = len(p2._cache)
                    euler_step(p1, dlambda_plunge, [p2])
                    euler_step(p2, dlambda_plunge, [p1])
                    if (np.linalg.norm(p1.pos[1:4] - p2.pos[1:4]) > (p1.mass + p2.mass) or
                            abs(p1.vel[0]) > 100 or abs(p2.vel[0]) > 100 or
                            not np.all(np.isfinite(p1.pos)) or not np.all(np.isfinite(p2.pos))):
                        p1._cache.truncate(len1)
                        p2._cache.truncate(len2)
                        if len1 > 0:
                            p1.pos, p1.vel, p1.spin, p1.proper_time = p1._cache.copy_state(-1)
                        if len2 > 0:
                            p2.pos, p2.vel, p2.spin, p2.proper_time = p2._cache.copy_state(-1)
                        singularity_hit = True
                        break
                except Exception:
                    p1._cache.truncate(len1)
                    p2._cache.truncate(len2)
                    singularity_hit = True
                    break
            if not singularity_hit:
                singularity_hit = True
            t_merge = max(p1.coord_time, p2.coord_time)
            merged = merge_particles_tetrad(p1, p2)
            merged.birth_time = t_merge
            p1.death_time = t_merge
            p2.death_time = t_merge
            p1.is_ghost = True
            p2.is_ghost = True
            new_ghosts.append(p1)
            new_ghosts.append(p2)
            new_live.append(merged)
            skip.add(i)
            skip.add(j)
            break
        else:
            if not p1.is_ghost:
                new_live.append(p1)
    return new_live, new_ghosts


def prune_ghosts(ghosts, observer):
    alive_ghosts = []
    x_obs = observer.pos
    for g in ghosts:
        if g.death_time is None:
            alive_ghosts.append(g)
            continue
        if g.cache_t_max < g.death_time - 1e-6:
            alive_ghosts.append(g)
            continue
        x_ret, _, _, _ = g.retarded_position(x_obs)
        t_ret = float(x_ret[0])
        if t_ret < g.death_time - 1e-6 and t_ret < g.cache_t_max - 1e-6:
            alive_ghosts.append(g)
    return alive_ghosts


def _composite_transform(observer: Particle):
    u_obs = observer.vel.copy()
    v3_obs = three_velocity_from_4velocity(u_obs)
    Lambda_to_obs = boost_matrix_from_3vel(-v3_obs)
    return Lambda_to_obs


def _transform_entry(entry: dict, L: np.ndarray, x_obs: np.ndarray) -> dict:
    row = TrajectoryCache(1)
    row.append(entry["pos"], entry["vel"], entry["spin"], entry["lam"], t=entry["t"])
    row.transform_inplace(L, x_obs)
    pos, vel, spin, lam = row.copy_state(0)
    return {
        "t": float(row.t[0]),
        "pos": pos,
        "vel": vel,
        "spin": spin,
        "lam": lam,
    }


def rebase_caches(particles, ghosts, observer_name, reinit_observer_spin=True):
    particles_by_name = {p.name: p for p in particles}
    if observer_name not in particles_by_name:
        raise ValueError(f"Observer '{observer_name}' not found in particles")
    observer = particles_by_name[observer_name]
    x_obs = observer.pos.copy()
    L = _composite_transform(observer)
    all_bodies = list(particles) + list(ghosts)
    for body in all_bodies:
        if not body._cache:
            continue
        body._cache.transform_inplace(L, x_obs)
        last_i = body._cache.n - 1
        body.pos = body._cache.pos[last_i].copy()
        body.vel = body._cache.vel[last_i].copy()
        body.spin = body._cache.spin[last_i].copy()
        body.proper_time = float(body._cache.lam[last_i])
        if body.birth_time is not None:
            body.birth_time = float(body._cache.t[0])
        if body.death_time is not None:
            body.death_time = float(body._cache.t[last_i])
    observer.pos = np.array([0.0, 0.0, 0.0, 0.0])
    observer.vel = np.array([1.0, 0.0, 0.0, 0.0])
    if reinit_observer_spin:
        observer.spin = Initialize_spin_vector(observer.spin.copy(), observer.vel)
    observer.proper_time = 0.0
    observer.birth_time = 0.0
    if observer._cache:
        observer._cache.write(
            -1,
            observer.pos,
            observer.vel,
            observer.spin,
            observer.proper_time,
            t=0.0,
        )
    return particles, ghosts


class SceneMenu:
    def __init__(self):
        self.active = False
        self.text = ""
        self.message = "Type a scene number, then press Enter."
        self.font = pygame.font.Font(None, 30)
        self.small_font = pygame.font.Font(None, 23)

    def open(self):
        self.active = True
        self.text = ""
        self.message = "Type a scene number, then press Enter."

    def close(self):
        self.active = False

    def handle_event(self, event):
        if event.type != pygame.KEYDOWN:
            return None
        if event.key == pygame.K_ESCAPE:
            self.close()
            return None
        if event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
            return None
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if not self.text:
                self.message = "Enter a scene number first."
                return None
            return int(self.text)
        if event.unicode in "0123456789":
            self.text += event.unicode
            self.message = "Type a scene number, then press Enter."
        return None

    def draw(self, screen):
        width, height = screen.get_size()
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 170))
        screen.blit(overlay, (0, 0))
        panel = pygame.Rect(0, 0, 440, 180)
        panel.center = (width // 2, height // 2)
        pygame.draw.rect(screen, (28, 32, 42), panel, border_radius=12)
        pygame.draw.rect(screen, (120, 180, 255), panel, width=2, border_radius=12)
        title = self.font.render("Load scene", True, (245, 247, 255))
        prompt = self.small_font.render(
            f"Scene number: {self.text}_", True, (225, 230, 240)
        )
        message = self.small_font.render(
            self.message, True, (165, 205, 255)
        )
        help_text = self.small_font.render(
            "Enter: load    Esc: cancel    Backspace: erase",
            True,
            (175, 180, 195),
        )
        screen.blit(title, (panel.x + 24, panel.y + 20))
        screen.blit(prompt, (panel.x + 24, panel.y + 65))
        screen.blit(message, (panel.x + 24, panel.y + 102))
        screen.blit(help_text, (panel.x + 24, panel.y + 138))


def spawn_grid(n, spacing, M):
    pts = []
    counter = 0
    for i in range(n):
        x = np.random.normal() * spacing
        y = np.random.normal() * spacing
        z = np.random.normal() * spacing
        pos4 = np.array([0.0, x, y, z])
        vel4 = four_velocity_from_3velocity((0, 0, 0))
        spin = np.array([
            0.0,
            np.random.normal(),
            np.random.normal(),
            np.random.normal()
        ])
        pts.append(
            Particle(
                pos4=pos4,
                vel4=vel4,
                spin4=spin,
                mass=M,
                name=f"p{counter}"
            )
        )
        counter += 1
    return pts


def run_example_debug(n, t, r, m):
    particles = []
    particles += spawn_grid(n, r, m)
    observer = particles[0]
    observer_name = observer.name
    dlambda = t
    return particles, observer_name, dlambda


def run_example():
    M = 10
    r0 = 100
    v_c = math.sqrt(M / r0)
    t_ret0 = np.sqrt(r0 ** 2 + (r0 * 15) ** 2)
    p1 = Particle(
        pos4=np.array([-t_ret0, 0.0, -r0, r0 * 15]),
        vel4=four_velocity_from_3velocity((v_c / 2, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, 0.4, 0.3, 1.2]),
        name="p1",
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([-t_ret0, 0.0, r0, r0 * 15]),
        vel4=four_velocity_from_3velocity((-v_c / 2, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, -0.0, 0.0, 0.0]),
        name="p2",
    )
    p2.birth_time = p2.pos[0]
    p3 = Particle(
        pos4=np.array([0.0, 0, 0, 0]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, -0.0)),
        mass=M,
        spin4=np.array([0.0, 0.0, 0.0, 0.0]),
        name="p3",
    )
    p3.birth_time = p3.pos[0]
    particles = [p1, p2, p3]
    observer_name = "p3"
    dlambda = 10
    return particles, observer_name, dlambda


def run_cube_demo():
    M = 1
    r = 1000
    vel4 = four_velocity_from_3velocity((0, 0, 0))
    spin = np.array([
        0.0,
        0.0,
        0.0,
        0.0
    ])
    p0 = Particle(
        pos4=np.array([0, r / 2, r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p0"
    )
    p0.birth_time = p0.pos[0]
    p1 = Particle(
        pos4=np.array([0, - r / 2, r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p1"
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([0, r / 2, - r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p2"
    )
    p2.birth_time = p2.pos[0]
    p3 = Particle(
        pos4=np.array([0, - r / 2, - r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p3"
    )
    p3.birth_time = p3.pos[0]
    p4 = Particle(
        pos4=np.array([0, r / 2, r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p4"
    )
    p4.birth_time = p4.pos[0]
    p5 = Particle(
        pos4=np.array([0, - r / 2, r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p5"
    )
    p5.birth_time = p5.pos[0]
    p6 = Particle(
        pos4=np.array([0, r / 2, - r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p6"
    )
    p6.birth_time = p6.pos[0]
    p7 = Particle(
        pos4=np.array([0, - r / 2, - r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p7"
    )
    p7.birth_time = p7.pos[0]
    p8 = Particle(
        pos4=np.array([0.0, 0, 0, -5 * r]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, 0.0, 0.0, 1.0]),
        name="p8",
    )
    p8.birth_time = p8.pos[0]
    particles = [p0, p1, p2, p3, p4, p5, p6, p7, p8]
    observer_name = "p8"
    dlambda = 100
    return particles, observer_name, dlambda


def run_blackhole_demo():
    p1 = Particle(
        pos4=np.array([-1000, 0, 0, 1000]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, 0.0)),
        mass=100,
        spin4=np.array([0.0, 0.0, 1.0, 0.0]),
        name="p1",
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([0.0, 0, 0, 0]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, -0.1)),
        mass=5,
        spin4=np.array([0.0, 0.0, 0.0, 1.0]),
        name="p2",
    )
    p2.birth_time = p2.pos[0]
    particles = [p1, p2]
    observer_name = "p2"
    dlambda = 1
    return particles, observer_name, dlambda


def domain_test():
    M = 1
    r0 = 10
    v_c = math.sqrt(M / r0)
    p1 = Particle(
        pos4=np.array([0.0, 0.0, -15 * r0, 0.0]),
        vel4=four_velocity_from_3velocity((v_c / 2, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, 0.5, 0.0, 0.0]),
        name="p1",
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([0.0, 0.0, 0.0, 0.0]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, 0.0)),
        mass=0.1,
        spin4=np.array([0.0, -0.4, 0.0, 0.3]),
        name="p2",
    )
    p2.birth_time = p2.pos[0]
    p3 = Particle(
        pos4=np.array([0.0, 0, 0, 10]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, -0.0)),
        mass=0.1,
        spin4=np.array([0.0, 0.0, 0.0, 1.0]),
        name="p3",
    )
    p3.birth_time = p3.pos[0]
    particles = [p1, p2, p3]
    observer_name = "p3"
    dlambda = 1
    return particles, observer_name, dlambda

def test5():
    n = 500
    t = 10
    r = 100
    m = 1
    particles, observer_name, dlambda = run_example_debug(n, t, r, m)
    return particles, observer_name, dlambda

def initialize_scene(scene_number):
    scenes = {
        1: run_example,
        2: run_blackhole_demo,
        3: run_cube_demo,
        4: domain_test,
        5: test5,
    }
    try:
        scene_builder = scenes[scene_number]
    except KeyError:
        available = ", ".join(str(number) for number in sorted(scenes))
        raise ValueError(
            f"Unknown scene {scene_number}. Available scenes: {available}"
        )
    return scene_builder()


def ResetScale(particles, ghosts, observer_name, dlambda, R0, T, R, M):
    particles_by_name = {p.name: p for p in particles}
    observer = particles_by_name[observer_name]
    view_events = build_observer_view(observer, particles, ghosts)
    for p in particles:
        p._cache.clear()
    for g in ghosts:
        g._cache.clear()
    events_by_name = {ev['name']: ev for ev in view_events}
    for p in particles + ghosts:
        if p is observer:
            continue
        ev = events_by_name.get(p.name)
        if ev is None:
            continue
        pos = np.asarray(R0 @ ev["x4_obs"], dtype=np.float64)
        vel = np.asarray(R0 @ ev["v4_obs"], dtype=np.float64)
        spin = np.asarray(R0 @ ev["j4_obs"], dtype=np.float64)
        mass = float(ev["src_mass"])
        pos[1:4] *= R
        vel[1:4] *= (R / T)
        spin[0] *= (R * R / T)
        pos[0] *= T
        spin[1:4] *= R
        mass *= M
        p.pos = pos
        p.vel = vel
        p.spin = spin
        p.mass = mass
        p.proper_time = 0.0
        p.pos[0] = - np.linalg.norm(p.pos[1:4])
        p.birth_time = p.pos[0]
        p.spin = Initialize_spin_vector(p.spin, p.vel)
    observer.pos = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    observer.vel = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    observer.spin = Initialize_spin_vector(
        np.zeros(4, dtype=np.float64), observer.vel
    )
    observer.proper_time = 0.0
    observer.birth_time = 0.0
    for p in particles:
        p.record()
    for g in ghosts:
        g.record()
    return particles, observer_name, dlambda


def Start():
    pygame.init()
    width, height = 720, 480
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Black Hole Orbiter")
    clock = pygame.time.Clock()
    particles, observer_name, dlambda = initialize_scene(1)
    ghosts = []
    frame_idx = 0
    observer = {p.name: p for p in particles}[observer_name]
    prev_lambdas = {}
    w_body = np.array([0, 0, 0], dtype=float)
    X = np.array([1.0, 0.0, 0.0])
    Y = np.array([0.0, 0.0, 1.0])
    Z = np.array([0.0, 1.0, 0.0])
    R0 = np.eye(4)
    boost_strength = 0.06
    rot_strength = 0.001
    DomainKey = 0
    return screen, clock, ghosts, frame_idx, observer, prev_lambdas, w_body, X, Y, Z, R0, boost_strength, rot_strength, particles, observer_name, dlambda, width, height, DomainKey


def Update(screen, clock, ghosts, frame_idx, observer, prev_lambdas, w_body, X, Y, Z, R0, boost_strength, rot_strength,
           particles, observer_name, dlambda, width, height, DomainKey):
    keys = pygame.key.get_pressed()
    T01 = 1
    R01 = 1
    M01 = 1
    if keys[pygame.K_t]:    T01 = 2 ** (1 / 12)
    if keys[pygame.K_g]:    T01 = 0.5 ** (1 / 12)
    if keys[pygame.K_y]:    R01 = 2 ** (1 / 12)
    if keys[pygame.K_h]:    R01 = 0.5 ** (1 / 12)
    if keys[pygame.K_u]:    M01 = 2 ** (1 / 12)
    if keys[pygame.K_j]:    M01 = 0.5 ** (1 / 12)
    boost_strength *= R01 / T01
    dlambda *= T01
    observer.mass *= M01
    boost_input = np.zeros(3)
    rot_input = np.zeros(3)
    w_world = (X * w_body[0] + Y * w_body[1] + Z * w_body[2])
    R = lorentz_transform_matrix(0.0, 0.0, 0.0,
                                 w_world[0] * dlambda, w_world[1] * dlambda, w_world[2] * dlambda)
    R0 = R0 @ R
    R3 = np.linalg.inv(R[1:4, 1:4])
    if keys[pygame.K_w]:          boost_input[1] += 1
    if keys[pygame.K_s]:          boost_input[1] -= 1
    if keys[pygame.K_a]:          boost_input[0] -= 1
    if keys[pygame.K_d]:          boost_input[0] += 1
    if keys[pygame.K_SPACE]:      boost_input[2] += 1
    if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
        boost_input[2] -= 1
    if keys[pygame.K_UP]:         rot_input[0] += 1
    if keys[pygame.K_DOWN]:       rot_input[0] -= 1
    if keys[pygame.K_LEFT]:       rot_input[2] += 1
    if keys[pygame.K_RIGHT]:      rot_input[2] -= 1
    if keys[pygame.K_q]:          rot_input[1] += 1
    if keys[pygame.K_e]:          rot_input[1] -= 1
    if np.linalg.norm(boost_input) > 1e-6:
        body_dir = boost_input / np.linalg.norm(boost_input)
        world_dir = body_dir[0] * X + body_dir[1] * Y + body_dir[2] * Z
        boost_vel3 = world_dir * boost_strength
        Boost = boost_matrix_from_3vel(boost_vel3)
        if Relativity:
            observer.vel = Boost @ observer.vel
            observer.spin = Boost @ observer.spin
        else:
            observer.vel = observer.vel.astype(np.float64)
            observer.vel[1:4] += boost_vel3
    if np.linalg.norm(rot_input) > 1e-6:
        body_dir0 = rot_input / np.linalg.norm(rot_input)
        w_body += body_dir0 * rot_strength / dlambda
    X = R3 @ X
    Y = R3 @ Y
    Z = R3 @ Z
    observer.spin = np.array((0.0, w_world[0], w_world[1], w_world[2]))
    if Relativity:
        observer.vel = normalize_4velocity(observer.vel)
        observer.spin = Initialize_spin_vector(observer.spin, observer.vel)
    else:
        observer.vel[0] = 1.0
    view_events, t_obs, particles, ghosts = run_nbody_step(
        particles, ghosts, observer_name, dlambda)
    if Relativity and Gravity:
        particles, ghosts = apply_mergers(particles, ghosts)
        observer = rebind_observer(observer, particles)
        ghosts = prune_ghosts(ghosts, observer)
    observer_name = observer.name
    if Relativity:
        particles, ghosts = rebase_caches(particles, ghosts, observer_name)
    else:
        particles = rebase_newtonian_observer(particles, observer_name)
    screen.fill((0, 0, 0))
    for ev in view_events:
        name = ev['name']
        lam = ev['lambda_src_ret']
        if name in prev_lambdas:
            delta_lambda = lam - prev_lambdas[name]
        else:
            delta_lambda = 0.0
        prev_lambdas[name] = lam
        if delta_lambda < 1e-8:
            delta_lambda = 1e-8
        brightness = min(1.0, delta_lambda * 0.5 / dlambda)
        grey = int(255 * brightness)
        color = (grey, grey, grey)
        size_factor = 1
        x4 = R0 @ ev["x4_obs"]
        Xv, Yv, Zv = x4[1], x4[2], x4[3]
        if Zv > 0.1:
            sx = int(width / 2 + 540 * Xv / Zv)
            sy = int(height / 2 - 540 * Yv / Zv)
            if 0 <= sx < width and 0 <= sy < height:
                dist = max(np.sqrt(Xv * Xv + Yv * Yv + Zv * Zv), 1.0)
                radius = max(1, int(2 + 540 * ev['src_mass'] * size_factor / dist))
                pygame.draw.circle(screen, color, (sx, sy), radius)
    visible_names = {ev['name'] for ev in view_events}
    prev_lambdas = {k: v for k, v in prev_lambdas.items() if k in visible_names}
    pygame.display.flip()
    clock.tick(60)
    frame_idx += 1
    return screen, clock, ghosts, frame_idx, observer, prev_lambdas, w_body, X, Y, Z, R0, boost_strength, rot_strength, particles, observer_name, dlambda, width, height, DomainKey


def play():
    (
        screen,
        clock,
        ghosts,
        frame_idx,
        observer,
        prev_lambdas,
        w_body,
        X,
        Y,
        Z,
        R0,
        boost_strength,
        rot_strength,
        particles,
        observer_name,
        dlambda,
        width,
        height,
        DomainKey,
    ) = Start()
    running = True
    scene_menu = SceneMenu()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            if scene_menu.active:
                requested_scene = scene_menu.handle_event(event)
                if requested_scene is not None:
                    try:
                        (
                            particles,
                            observer_name,
                            dlambda,
                        ) = initialize_scene(requested_scene)
                        particles_by_name = {p.name: p for p in particles}
                        if observer_name not in particles_by_name:
                            raise ValueError(
                                f"Scene {requested_scene} names "
                                f"'{observer_name}' as its observer, "
                                "but that particle was not returned."
                            )
                        observer = particles_by_name[observer_name]
                        ghosts = []
                        frame_idx = 0
                        prev_lambdas = {}
                        w_body = np.array([0.0, 0.0, 0.0])
                        X = np.array([1.0, 0.0, 0.0])
                        Y = np.array([0.0, 0.0, 1.0])
                        Z = np.array([0.0, 1.0, 0.0])
                        R0 = np.eye(4)
                        boost_strength = 0.06
                        rot_strength = 0.001
                        scene_menu.close()
                    except ValueError as error:
                        scene_menu.message = str(error)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F1:
                scene_menu.open()
        if not running:
            break
        if scene_menu.active:
            scene_menu.draw(screen)
            pygame.display.flip()
            clock.tick(60)
            continue
        (
            screen,
            clock,
            ghosts,
            frame_idx,
            observer,
            prev_lambdas,
            w_body,
            X,
            Y,
            Z,
            R0,
            boost_strength,
            rot_strength,
            particles,
            observer_name,
            dlambda,
            width,
            height,
            DomainKey,
        ) = Update(
            screen,
            clock,
            ghosts,
            frame_idx,
            observer,
            prev_lambdas,
            w_body,
            X,
            Y,
            Z,
            R0,
            boost_strength,
            rot_strength,
            particles,
            observer_name,
            dlambda,
            width,
            height,
            DomainKey,
        )
    return


if __name__ == "__main__":
    play()
    pygame.quit()
    sys.exit()