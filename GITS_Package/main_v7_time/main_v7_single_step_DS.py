"""Independent doubled-space, rank-one encoding of a vectorized density matrix.

Theory: GITS_v14/main_v1.3.tex, ``Pure-state encoding in the doubled space``
(appendix_single_step_simulation_rank1), appendix_q_q2_doubled_space and eq:tau.
The evolving variables are psi = vec(rho) / ||rho||_F on 2*n qubits and the
classical scalar scale = ||rho||_F. No eigendecomposition is used for evolution.
``rank one`` describes |psi><psi|, not the physical density matrix rho.

Only NumPy/SciPy are required. Qutip objects are accepted as matrix inputs.
No single-space implementation or shared GITS helpers are imported or changed.
This is a statevector simulator with exact overlaps, not a shot-based backend.
The full Pauli pool grows as 4**(2*n)-1; restrict domains for larger systems.
"""

from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, lstsq


def _array(value):
    return np.asarray(value.full() if hasattr(value, "full") else value,
                      dtype=complex)


class GITSDoubledSpace:
    """Single-step OMP simulator, iterated for up to N time steps.

    n is the PHYSICAL qubit count; Pauli words contain 2*n entries (0=I,
    1=X, 2=Y, 3=Z). rho0 is a nonzero positive semidefinite physical matrix,
    with arbitrary positive trace. Xs/Ys define sum(X rho Y + Y† rho X†).

    domains = [greedy, eta_tol, Dmin, Dmax, allowed_nonidentity_Paulis].
    Dmin/Dmax count nonidentity factors across BOTH registers. Greedy OMP
    starts empty over this pool plus Pauli_index_0 (optional extra candidates).
    With greedy=False, fit Pauli_index_0, or the entire domain if it is None.

    For adaptive steps, use taus = [True, local_error_tol, tau_max, tau_min].
    The controller caps the step from the asymptotic error estimate
    eta*tau + kappa*tau**2 at tau_max.
    The five-entry form [adaptive, local_error_tol, max_tau_ratio, tau_min,
    tau_fix] uses tau_fix for fixed steps and max_tau_ratio*tau_fix as the cap.

    evolution='pauli_product' applies exp(-i*tau*a_j*P_j) in selection order
    (the last selected gate is leftmost). 'expm' applies exp(-i*tau*sum aP).
    scale_mode='exact' implements the paper's P(tau)=||exp(L*tau) psi||;
    this uses a classical exact propagator ONLY for the scalar rescaling and
    optional benchmarks. 'taylor2' uses 1+q*tau+q2*tau**2/2 instead.
    Neither mode projects rho onto positive matrices or renormalizes its trace.
    """

    def __init__(self, n, Xs, Ys, domains, taus, N, rho0,
                 Pauli_index_0=None, *, evolution="pauli_product",
                 scale_mode="exact", record_exact=True, max_paulis=None):
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive physical qubit count")
        if not isinstance(N, (int, np.integer)) or N < 0:
            raise ValueError("N must be a nonnegative integer")
        self.n, self.n_qubits, self.N = int(n), 2 * int(n), int(N)
        self.dim, self.vector_dim = 2**self.n, 4**self.n
        if len(domains) != 5 or len(taus) not in (4, 5):
            raise ValueError("expected five domain entries and four or five step-size entries")
        self.greedy = bool(domains[0])
        self.eta_tol = float(domains[1])
        dmin, dmax = domains[2:4]
        allowed = tuple(dict.fromkeys(domains[4]))
        if (not isinstance(dmin, (int, np.integer)) or
                not isinstance(dmax, (int, np.integer)) or
                not 1 <= dmin <= dmax <= self.n_qubits or
                not allowed or any(not isinstance(p, (int, np.integer)) or p not in (1, 2, 3)
                                   for p in allowed)):
            raise ValueError("domains require 1 <= Dmin <= Dmax <= 2*n and Pauli types 1,2,3")
        self.adaptive = bool(taus[0])
        self.error_tol = float(taus[1])
        self.tau_min = float(taus[3])
        if len(taus) == 4:
            if not self.adaptive:
                raise ValueError("fixed stepping requires tau_fix in the five-entry form")
            self.tau_max = float(taus[2])
            self.max_tau_ratio = self.tau_fix = None
        else:
            self.max_tau_ratio, self.tau_fix = float(taus[2]), float(taus[4])
            if self.max_tau_ratio <= 0 or self.tau_fix <= 0:
                raise ValueError("max_tau_ratio and tau_fix must be positive")
            self.tau_max = self.max_tau_ratio * self.tau_fix
        if (not np.all(np.isfinite([self.eta_tol, self.error_tol, self.tau_min, self.tau_max]))
                or self.eta_tol < 0 or self.error_tol <= 0 or self.tau_max <= 0
                or not 0 <= self.tau_min <= self.tau_max):
            raise ValueError("invalid error tolerances or step-size limits")
        if evolution not in ("pauli_product", "expm"):
            raise ValueError("evolution must be 'pauli_product' or 'expm'")
        if scale_mode not in ("exact", "taylor2"):
            raise ValueError("scale_mode must be 'exact' or 'taylor2'")
        if max_paulis is not None and (not isinstance(max_paulis, (int, np.integer)) or max_paulis < 1):
            raise ValueError("max_paulis must be a positive integer or None")
        self.evolution, self.scale_mode = evolution, scale_mode
        self.record_exact, self.max_paulis = bool(record_exact), max_paulis
        self.rho0 = self._physical_matrix(rho0, "rho0").copy()
        if not np.allclose(self.rho0, self.rho0.conj().T, atol=1e-12, rtol=1e-12):
            raise ValueError("rho0 must be Hermitian")
        self.scale0 = float(np.linalg.norm(self.rho0))
        if self.scale0 == 0:
            raise ValueError("rho0 cannot be zero: its normalized encoding is undefined")
        if np.linalg.eigvalsh(self.rho0).min() < -1e-12 * self.scale0:
            raise ValueError("rho0 must be positive semidefinite")
        self.psi0 = self.rho0.reshape(-1, order="F") / self.scale0
        Xs, Ys = list(Xs), list(Ys)
        if len(Xs) != len(Ys):
            raise ValueError("Xs and Ys must have the same length")
        self.L = np.zeros((self.vector_dim, self.vector_dim), dtype=complex)
        for X, Y in zip(Xs, Ys):
            X, Y = self._physical_matrix(X, "X"), self._physical_matrix(Y, "Y")
            self.L += np.kron(Y.T, X) + np.kron(X.conj(), Y.conj().T)

        pool = []
        for weight in range(int(dmin), int(dmax) + 1):
            for positions in combinations(range(self.n_qubits), weight):
                for types in product(allowed, repeat=weight):
                    word = [0] * self.n_qubits
                    for position, pauli in zip(positions, types):
                        word[position] = pauli
                    pool.append(tuple(word))
        initial = None if Pauli_index_0 is None else [self._word(w) for w in Pauli_index_0]
        if initial is not None:
            pool = list(dict.fromkeys(pool + initial)) if self.greedy else list(dict.fromkeys(initial))
        self.pauli_pool = pool
        self._actions = {}
        # Pauli words are monomial matrices: retain O(pool_size*4**n) actions,
        # rather than O(pool_size*16**n) dense matrices.
        actions = [self._action(word) for word in pool]
        self._gathers = np.array([a[0] for a in actions], dtype=int).reshape(-1, self.vector_dim)
        self._phases = np.array([a[1] for a in actions], dtype=complex).reshape(-1, self.vector_dim)
        self._propagator_cache = None

    def _physical_matrix(self, value, name):
        value = _array(value)
        if value.shape != (self.dim, self.dim) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be a finite {self.dim} x {self.dim} matrix")
        return value

    def _word(self, word):
        word = tuple(word)
        if (len(word) != self.n_qubits or
                any(not isinstance(x, (int, np.integer)) or x not in (0, 1, 2, 3) for x in word) or
                not any(word)):
            raise ValueError("Pauli words must contain 2*n entries in 0..3, excluding all-identity")
        return word

    def _action(self, word):
        word = tuple(word)
        if word not in self._actions:
            indices = np.arange(self.vector_dim)
            flip, ny = 0, 0
            phase = np.ones(self.vector_dim, dtype=complex)
            for qubit, pauli in enumerate(word):
                bit = 1 << (self.n_qubits - 1 - qubit)
                if pauli in (1, 2):
                    flip ^= bit
                if pauli in (2, 3):
                    phase *= 1 - 2 * ((indices & bit) != 0)
                ny += pauli == 2
            phase *= 1j**ny
            gather = indices ^ flip
            self._actions[word] = (gather, phase[gather])
        return self._actions[word]

    def apply_pauli(self, word, vector):
        """Apply a 2*n-qubit Pauli with the same tensor order as np.kron."""
        gather, phase = self._action(self._word(word))
        return phase * np.asarray(vector)[gather]

    def _apply_generator(self, vector, coefficients, words):
        out = np.zeros_like(vector)
        for a, word in zip(coefficients, words):
            out += a * self.apply_pauli(word, vector)
        return out

    @staticmethod
    def _real_fit(V, target):
        # Solving complex least squares and taking Re(a) is NOT equivalent.
        return lstsq(np.vstack((V.real, V.imag)),
                     np.concatenate((target.real, target.imag)),
                     lapack_driver="gelsy")[0]

    def fit(self, psi, scale=1.0):
        """Fit A at a normalized encoded state; errors use unnormalized vec(rho).

        q2 is P''(0), not q**2. Both gate models use their actual second
        derivative to compute kappa. Definitions of b and r2 are used directly
        to avoid the simplified-b and factor-of-two inconsistencies in the draft.
        """
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        scale = float(scale)
        if (psi.shape != (self.vector_dim,) or not np.all(np.isfinite(psi)) or
                not np.isclose(np.linalg.norm(psi), 1.0, atol=1e-10, rtol=1e-10) or
                not np.isfinite(scale) or scale <= 0):
            raise ValueError("fit requires a normalized finite psi and positive scale")
        Lpsi = self.L @ psi
        L2psi = self.L @ Lpsi
        q = float(np.vdot(psi, Lpsi).real)
        q2 = float((np.vdot(Lpsi, Lpsi) + np.vdot(psi, L2psi)).real - q*q)
        target = scale * (Lpsi - q * psi)
        V = (-1j * self._phases * (scale * psi)[self._gathers]).T
        support, coefficients = [], np.empty(0, dtype=float)
        residual = target.copy()
        history = [[0, float(np.linalg.norm(residual))]]
        if self.greedy:
            # For the encoded statevector (including its phase), the tangent
            # kernel {A=A†: A psi=0} has dimension (D-1)**2. Thus the
            # nonredundant first-order circuit depth is bounded by 2*D-1.
            # This bounds independent directions, not accumulated rotations.
            limit = min(len(self.pauli_pool), 2 * self.vector_dim - 1)
            if self.max_paulis is not None:
                limit = min(limit, self.max_paulis)
            for _ in range(limit):
                if np.linalg.norm(residual) <= self.eta_tol:
                    break
                # The objective is a REAL least squares problem. Purely imaginary
                # overlaps cannot reduce it and must not drive OMP selection.
                scores = np.abs((V.conj().T @ residual).real)
                scores[support] = -np.inf
                index = int(np.argmax(scores))
                floor = 64 * np.finfo(float).eps * scale * np.linalg.norm(target)
                if scores[index] <= floor:
                    break
                support.append(index)
                coefficients = self._real_fit(V[:, support], target)
                residual = target - V[:, support] @ coefficients
                history.append([len(support), float(np.linalg.norm(residual))])
        else:
            support = list(range(len(self.pauli_pool)))
            if support:
                coefficients = self._real_fit(V, target)
                residual = target - V @ coefficients
                history.append([len(support), float(np.linalg.norm(residual))])
        words = [self.pauli_pool[j] for j in support]
        selected = V[:, support]
        d1 = -1j * self._apply_generator(psi, coefficients, words)
        if self.evolution == "expm":
            d2 = -self._apply_generator(
                self._apply_generator(psi, coefficients, words), coefficients, words)
        else:
            d2, prefix_d1 = np.zeros_like(psi), np.zeros_like(psi)
            for a, word in zip(coefficients, words):
                d2 += -a*a * psi - 2j*a * self.apply_pauli(word, prefix_d1)
                prefix_d1 += -1j*a * self.apply_pauli(word, psi)
        r2 = scale * (L2psi - (q2 * psi + 2*q * d1 + d2))
        return dict(q=q, q2=q2, coefficients=coefficients, pauli_indices=words,
                    S=(selected.conj().T @ selected).real,
                    b=(selected.conj().T @ target).real,
                    residual=residual, residual2=r2,
                    eta=float(np.linalg.norm(residual)),
                    kappa=float(np.linalg.norm(r2) / 2), omp_history=history,
                    domain_converged=bool(np.linalg.norm(residual) <= self.eta_tol))

    def rotate(self, psi, coefficients, pauli_indices, tau):
        """Apply the fitted doubled-space unitary, without rescaling."""
        out = np.asarray(psi, dtype=complex).copy()
        if self.evolution == "pauli_product":
            for a, word in zip(coefficients, pauli_indices):
                theta = tau * a
                out = np.cos(theta) * out - 1j * np.sin(theta) * self.apply_pauli(word, out)
        elif len(coefficients):
            A = np.zeros_like(self.L)
            rows = np.arange(self.vector_dim)
            for a, word in zip(coefficients, pauli_indices):
                gather, phase = self._action(word)
                A[rows, gather] += a * phase
            out = expm(-1j * tau * A) @ out
        return out

    def _choose_tau(self, fit):
        if not self.adaptive:
            return self.tau_fix
        eta, kappa = fit["eta"], fit["kappa"]
        denominator = eta + np.sqrt(eta*eta + 4*kappa*self.error_tol)
        tau = self.tau_max if denominator == 0 else min(self.tau_max, 2*self.error_tol / denominator)
        if tau < self.tau_min:
            raise ValueError("adaptive error estimate requires tau below tau_min; lower tau_min")
        return float(tau)

    def _exact(self, psi, tau):
        # One-entry cache avoids retaining every adaptive propagator.
        if self._propagator_cache is None or self._propagator_cache[0] != tau:
            self._propagator_cache = (tau, expm(self.L * tau))
        return self._propagator_cache[1] @ psi

    def _advance(self, psi, scale, tau, fit):
        exact = self._exact(psi, tau) if self.scale_mode == "exact" or self.record_exact else None
        factor = (float(np.linalg.norm(exact)) if self.scale_mode == "exact" else
                  1 + fit["q"]*tau + fit["q2"]*tau*tau/2)
        if not np.isfinite(factor) or factor <= 0:
            raise FloatingPointError("rescaling factor is not positive and finite; reduce tau")
        rotated = self.rotate(psi, fit["coefficients"], fit["pauli_indices"], tau)
        norm_error = float(abs(np.linalg.norm(rotated) - 1))
        psi_next = rotated / np.linalg.norm(rotated)  # only floating-point unitary drift
        scale_next = scale * factor
        if not np.isfinite(scale_next) or scale_next <= 0:
            raise FloatingPointError("encoded norm overflow/underflow; shorten the simulation")
        vector_next = scale_next * psi_next
        rho = vector_next.reshape((self.dim, self.dim), order="F")
        diag = {key: fit[key] for key in ("q", "q2", "eta", "kappa", "omp_history", "domain_converged")}
        diag.update(tau=float(tau), scale_factor=float(factor),
                    pauli_indices=[list(w) for w in fit["pauli_indices"]],
                    coefficients=fit["coefficients"].tolist(),
                    S=fit["S"].tolist(), b=fit["b"].tolist(),
                    local_error=float(np.linalg.norm(scale*exact-vector_next)) if self.record_exact else None,
                    error_estimate=float(fit["eta"]*tau + fit["kappa"]*tau*tau),
                    unitary_norm_error=norm_error,
                    hermiticity_error=float(np.linalg.norm(rho-rho.conj().T)),
                    # Eigenvalues are diagnostic only; rho is NOT replaced by its Hermitian part.
                    min_eigenvalue=float(np.linalg.eigvalsh((rho+rho.conj().T)/2).min()),
                    trace_real=float(np.trace(rho).real), trace_imag=float(np.trace(rho).imag))
        return psi_next, float(scale_next), diag

    def step(self, psi, scale, tau=None):
        """Return (normalized psi_next, scale_next, diagnostics) for one step."""
        fit = self.fit(psi, scale)
        tau = self._choose_tau(fit) if tau is None else float(tau)
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be positive and finite")
        return self._advance(psi, scale, tau, fit)

    def main(self, path_filename=None, path_filename_errors=None, *, verbose=False, t_final=None):
        """Run independently from rho0; optionally save NPZ arrays and JSONL diagnostics.

        N is a maximum step count. t_final, if supplied, clips the last step;
        reached_t_final reports whether N was sufficient to reach it.
        Calls start afresh, so rerunning a notebook cell does not reuse old state.
        """
        if t_final is not None and (not np.isfinite(t_final) or t_final < 0):
            raise ValueError("t_final must be nonnegative and finite")
        psi, scale = self.psi0.copy(), self.scale0
        times, psis, scales, diagnostics = [0.0], [psi.copy()], [scale], []
        for i in range(self.N):
            if t_final is not None and times[-1] >= t_final:
                break
            fit = self.fit(psi, scale)
            tau = self._choose_tau(fit)
            if t_final is not None:
                tau = min(tau, t_final - times[-1])
            if times[-1] + tau == times[-1]:
                raise FloatingPointError("time step is too small to advance time")
            psi, scale, diag = self._advance(psi, scale, tau, fit)
            diag["t"] = times[-1]
            times.append(times[-1] + tau)
            psis.append(psi.copy())
            scales.append(scale)
            diagnostics.append(diag)
            if verbose and (i == 0 or (i+1) % 100 == 0 or i+1 == self.N):
                print(f"Doubled space {i+1}/{self.N}: t={times[-1]:.6g}, "
                      f"eta={fit['eta']:.3g}, Pauli terms={len(fit['coefficients'])}")
        psis, scales = np.array(psis), np.array(scales)
        vectors = scales[:, None] * psis
        rhos = np.array([v.reshape((self.dim, self.dim), order="F") for v in vectors])
        result = dict(tlist=np.array(times), psis=psis, scales=scales, vecs=vectors,
                      rhos=rhos, diagnostics=diagnostics,
                      reached_t_final=t_final is None or times[-1] >= t_final,
                      metadata=dict(encoding="doubled_space_rank1", physical_qubits=self.n,
                                    circuit_qubits=self.n_qubits, evolution=self.evolution,
                                    scale_mode=self.scale_mode, vectorization="column/F",
                                    eta_tol=self.eta_tol, local_error_tol=self.error_tol,
                                    theory="GITS_v14/main_v1.3.tex"))
        self.result = result
        if path_filename is not None:
            path = Path(path_filename)
            if path.suffix != ".npz":
                raise ValueError("doubled-space state output must use a .npz filename")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{k: result[k] for k in ("tlist", "psis", "scales", "vecs", "rhos")},
                                metadata_json=json.dumps(result["metadata"]),
                                reached_t_final=result["reached_t_final"])
        if path_filename_errors is not None:
            path = Path(path_filename_errors)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as handle:
                for diag in diagnostics:
                    handle.write(json.dumps(diag, allow_nan=False) + "\n")
        return result

    @staticmethod
    def load_result(path_filename, path_filename_errors=None):
        """Read NPZ/JSONL without eval or pickle."""
        with np.load(path_filename, allow_pickle=False) as data:
            result = {k: data[k].copy() for k in ("tlist", "psis", "scales", "vecs", "rhos")}
            result["metadata"] = json.loads(str(data["metadata_json"]))
            result["reached_t_final"] = bool(data["reached_t_final"])
        result["diagnostics"] = []
        if path_filename_errors is not None:
            with Path(path_filename_errors).open(encoding="utf-8") as handle:
                result["diagnostics"] = [json.loads(line) for line in handle if line.strip()]
        return result


# Familiar short class name, local to this independent module.
GITS = GITSDoubledSpace
