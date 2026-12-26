#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analytical collective oscillation probability vs Raffelt--Sigl mean field.

Parallelisation:
  1. TIME and alpha: independent HTCondor processs.
  2. TOTAL SPIN S: ProcessPoolExecutor workers inside each array task.

Important:
  - The S contributions are complex amplitudes and must be summed coherently.
  - The probability is calculated only after summing all partial amplitudes.
  - Set --n-s-chunks equal to request_cpus in the Condor submit file.
  - Results are written directly to the requested EOS directory.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.integrate as integ

from scipy.special import gammaln
from sympy.physics.wigner import clebsch_gordan
from sympy import S as sympy_S


# ============================================================
# Command-line arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="Raffelt-Sigl vs analytical neutrino oscillation calculation"
)

parser.add_argument("--Ne", type=int, required=True,
                    help="Number of initially electron-flavor neutrinos")
parser.add_argument("--Nx", type=int, required=True,
                    help="Number of initially x-flavor neutrinos")
parser.add_argument("--task-id", type=int, required=True,
                    help="HTCondor process ID (zero-based)")
parser.add_argument("--n-s-chunks", type=int, default=1,
                    help="Number of parallel S workers; match request_cpus")
parser.add_argument(
    "--output-dir",
    default="/eos/user/u/urahaman/SWAN_projects/Quantum_F-L_MFT/"
            "single_angle/Large-N/1000+1000/alpha=pi2",
    help="EOS directory in which CSV files are saved",
)

args = parser.parse_args()

Ne = args.Ne
Nx = args.Nx
N = Ne + Nx

if Ne < 1 or Nx < 1:
    raise ValueError("Ne and Nx must be positive integers.")

# Number of workers requested for this Condor job.
# Keep this equal to request_cpus in the Condor submit file.
n_workers = args.n_s_chunks

if n_workers < 1:
    raise ValueError("The number of S workers must be at least one.")


# ============================================================
# Physics and evolution parameters
# ============================================================

E = 1.0
dm2 = 1.0
theta_vac = 0.195

sin_2th = np.sin(2.0 * theta_vac)
cos_2th = np.cos(2.0 * theta_vac)
omega1 = dm2 / (4.0 * E)

bx = omega1 * np.sin(2.0 * theta_vac)
by = 0.0
bz = -omega1 * np.cos(2.0 * theta_vac)

mu = 1.0

# Self-interaction only, as in the supplied script.
use_vacuum = False
use_matter = False

dt = 0.01
T_max = 10.0
sample_every = 25

n_steps_max = int(round(T_max / dt))

# Preserve the time grid in the supplied file.
times = np.linspace(0.0, 0.00024, 100)

# This output directory is specifically for alpha = pi/2.
alpha_cases = [
    (np.pi / 2, r"\pi/2"),
]

# Interaction strength used in the analytical and RS calculations.
J = 1.0

print(f"Using Ne={Ne}, Nx={Nx}, total N={N}")
print(f"Number of sampled times = {len(times)}")
print(f"Number of alpha cases = {len(alpha_cases)}")
print(f"S workers per array task = {n_workers}")
print(f"Total array-task combinations = {len(times) * len(alpha_cases)}")


# ============================================================
# Raffelt--Sigl mean-field solver
# ============================================================

sigma_0 = np.array([[1, 0], [0, 1]], dtype=complex)
sigma_1 = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_3 = np.array([[1, 0], [0, -1]], dtype=complex)


def P_osc_RS(t_table, theta, omega, lam, Jcoupling,
             initial_flavors=None, alpha=None):
    """Raffelt--Sigl two-flavor polarization-vector evolution."""

    n_modes = omega.size

    u = np.array([
        [np.cos(theta), np.sin(theta)],
        [-np.sin(theta), np.cos(theta)]
    ])

    b = 0.5 * np.diag([-1, 1])
    b = u @ b @ u.T
    l = np.diag([1, 0])

    Ee = np.array([0.0, 0.0, 1.0])
    Emu = np.array([0.0, 0.0, -1.0])

    B = np.real(np.array([
        np.trace(b @ sigma_1),
        np.trace(b @ sigma_2),
        np.trace(b @ sigma_3)
    ]))

    L = np.real(np.array([
        np.trace(l @ sigma_1),
        np.trace(l @ sigma_2),
        np.trace(l @ sigma_3)
    ]))

    ini_state = np.where(omega > 0, Ee[:, None], Emu[:, None])

    if initial_flavors is not None:
        initial_flavors = np.asarray(initial_flavors)

        for flavor in initial_flavors:
            if flavor not in ["e", "x", "mu", "a"]:
                raise ValueError(f"Unknown flavor label: {flavor}")
            if flavor == "a" and alpha is None:
                raise ValueError("Flavor label 'a' requires alpha.")

        ini_state[:, initial_flavors == "e"] = Ee[:, None]
        ini_state[:, initial_flavors == "x"] = Emu[:, None]
        ini_state[:, initial_flavors == "mu"] = Emu[:, None]
        ini_state[:, initial_flavors == "a"] = np.array([
            np.sin(2.0 * alpha), 0.0, np.cos(2.0 * alpha)
        ])[:, None]

    def rhs(_t, P_flat):
        PP = np.reshape(P_flat, (n_modes, 3)).T
        res = np.zeros(3 * n_modes)

        for k in range(n_modes):
            H_k = (
                omega[k] * B
                + lam * L
                + Jcoupling * np.sum(PP, axis=1)
            )
            res[3*k:3*k+3] = np.cross(H_k, PP[:, k])

        return res

    return integ.solve_ivp(
        rhs,
        (t_table[0], t_table[-1]),
        ini_state.T.flatten(),
        t_eval=t_table,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )


def run_rs_mean_field(alpha, Ne_local, Nx_local, Jcoupling, t_table,
                      use_vacuum=False, use_matter=False):
    """Run the RS mean-field evolution for the specified initial state."""

    n_modes = Ne_local + Nx_local

    if use_vacuum:
        omega = np.ones(n_modes) * omega1
        theta_rs = theta_vac
    else:
        omega = np.zeros(n_modes)
        theta_rs = 0.0

    lam = 1.0 if use_matter else 0.0
    initial_flavors = np.array(["e"] * Ne_local + ["a"] * Nx_local)

    sol = P_osc_RS(
        t_table,
        theta_rs,
        omega,
        lam,
        Jcoupling,
        initial_flavors=initial_flavors,
        alpha=alpha,
    )

    P = sol.y.reshape(n_modes, 3, -1)
    Pz = P[:, 2, :]
    P_mu = 0.5 * (1.0 - Pz)

    return {
        "sol": sol,
        "P": P,
        "Pz": Pz,
        "P_mu": P_mu,
        "P_e_to_mu_avg": np.mean(P_mu[:Ne_local, :], axis=0),
    }


# ============================================================
# Clebsch--Gordan coefficients
# ============================================================

def cg_coefficient(j1, m1, j2, m2, Jtotal, M):
    """Return <j1,m1; j2,m2 | Jtotal,M> as a float."""

    return float(
        clebsch_gordan(
            sympy_S(j1),
            sympy_S(j2),
            sympy_S(Jtotal),
            sympy_S(m1),
            sympy_S(m2),
            sympy_S(M),
        )
    )


# ============================================================
# Parallelisation over S
# ============================================================

def amplitude_S_chunk(task):
    """
    Calculate the complex transition-amplitude contribution from
    one chunk of S values.

    This function is top-level so it can be called by worker processes.
    """

    (
        S_chunk, j1, j2,
        m1_initial, m2_initial,
        m1_final, m2_final,
        M, lam, t
    ) = task

    amplitude = np.zeros_like(t, dtype=complex)

    for Stotal in S_chunk:
        C_initial = cg_coefficient(
            j1, m1_initial, j2, m2_initial, Stotal, M
        )
        C_final = cg_coefficient(
            j1, m1_final, j2, m2_final, Stotal, M
        )

        coefficient = C_initial * C_final
        E_S = lam * Stotal * (Stotal + 1)

        amplitude += coefficient * np.exp(-1j * E_S * t)

    return amplitude


def parallel_S_amplitude(
    S_values,
    j1, j2,
    m1_initial, m2_initial,
    m1_final, m2_final,
    M, lam, t,
    executor=None,
    n_s_chunks=1,
):
    """
    Sum complex amplitudes over S in parallel.

    Do not calculate probabilities separately for each S: amplitudes
    must be combined coherently before taking the absolute square.
    """

    S_values = np.asarray(S_values)

    if len(S_values) == 0:
        return np.zeros_like(t, dtype=complex)

    n_chunks = min(max(1, n_s_chunks), len(S_values))
    chunks = np.array_split(S_values, n_chunks)

    tasks = [
        (
            chunk, j1, j2,
            m1_initial, m2_initial,
            m1_final, m2_final,
            M, lam, t
        )
        for chunk in chunks
    ]

    if executor is None or len(chunks) == 1:
        partial_amplitudes = map(amplitude_S_chunk, tasks)
    else:
        partial_amplitudes = executor.map(amplitude_S_chunk, tasks)

    total_amplitude = np.zeros_like(t, dtype=complex)

    for partial in partial_amplitudes:
        total_amplitude += partial

    return total_amplitude


# ============================================================
# Analytical collective oscillation probability
# ============================================================

def collective_oscillation_probability(
    N1,
    N2,
    alpha,
    t,
    lam=1.0,
    large_N_correction=True,
    N1_threshold=10,
    N2_threshold=10,
    sector_cutoff=1e-10,
    executor=None,
    n_s_chunks=1,
):
    """
    Collective nu_e -> nu_mu conversion probability.

    The i-sector sum is performed serially within one time task.
    For each (i,j), the coherent sum over total spin S is parallelised.
    """

    if not isinstance(N1, (int, np.integer)):
        raise TypeError("N1 must be an integer.")
    if not isinstance(N2, (int, np.integer)):
        raise TypeError("N2 must be an integer.")
    if N1 < 1 or N2 < 1:
        raise ValueError("N1 and N2 must be positive integers.")

    t = np.asarray(t, dtype=float)

    # Preserve the supplied special-case expression.
    if N2 == 1:
        return (
            4.0 / (N1 + 1)**2
            * np.sin(alpha)**2
            * np.sin(lam * (N1 + 1) * t / 2)**2
        )

    j1 = N1 / 2
    j2 = N2 / 2
    Jmax = j1 + j2

    Nmu = np.zeros_like(t, dtype=float)

    c = np.cos(alpha)
    s = np.sin(alpha)

    p_e = float(np.clip(c**2, 0.0, 1.0))
    p_mu = float(np.clip(s**2, 0.0, 1.0))

    alpha_is_exact_pi_over_2 = (alpha == np.pi / 2)

    if p_mu > 0.0:
        large_N_parameter = N2 * p_e / p_mu
    else:
        large_N_parameter = 0.0

    large_N_system = (
        large_N_correction
        and (
            N1 >= N1_threshold
            or N2 >= N2_threshold
            or large_N_parameter >= 0.01
        )
    )

    # --------------------------------------------------------
    # Exact alpha = pi/2 and not large-N
    # --------------------------------------------------------

    if alpha_is_exact_pi_over_2 and not large_N_system:
        i = N2
        M = Jmax - i

        Smin = max(M, abs(j1 - j2))
        S_values = np.arange(Smin, Jmax + 1, 1)

        for j in range(1, min(i, N1) + 1):
            m1_initial = j1
            m2_initial = j2 - i

            m1_final = j1 - j
            m2_final = j2 - i + j

            amplitude = parallel_S_amplitude(
                S_values,
                j1, j2,
                m1_initial, m2_initial,
                m1_final, m2_final,
                M, lam, t,
                executor=executor,
                n_s_chunks=n_s_chunks,
            )

            Nmu += j * np.abs(amplitude)**2

        return Nmu / N1

    # --------------------------------------------------------
    # Determine the i-sectors to calculate
    # --------------------------------------------------------

    if large_N_system:
        mean_k = N2 * p_e
        sigma_k = np.sqrt(N2 * p_e * p_mu)

        k_min = max(0, int(np.floor(mean_k - 8.0 * sigma_k)))
        k_max = min(N2, int(np.ceil(mean_k + 8.0 * sigma_k)))

        # Retain the pure-nu_mu sector, as in the supplied code.
        k_min = 0

        i_values = [N2 - k for k in range(k_min, k_max + 1)]
    else:
        i_values = range(1, N2 + 1)

    # --------------------------------------------------------
    # Main sector sum
    # --------------------------------------------------------

    for i in i_values:
        if i == 0:
            continue

        if p_e == 0.0:
            if i != N2:
                continue
            weight = 1.0

        elif p_mu == 0.0:
            if i != 0:
                continue
            weight = 1.0

        else:
            log_weight = (
                gammaln(N2 + 1)
                - gammaln(i + 1)
                - gammaln(N2 - i + 1)
                + (N2 - i) * np.log(p_e)
                + i * np.log(p_mu)
            )
            weight = np.exp(log_weight)

        if large_N_system and weight < sector_cutoff:
            continue

        M = Jmax - i
        Smin = max(M, abs(j1 - j2))
        S_values = np.arange(Smin, Jmax + 1, 1)

        for j in range(1, min(i, N1) + 1):
            m1_initial = j1
            m2_initial = j2 - i

            m1_final = j1 - j
            m2_final = j2 - i + j

            amplitude = parallel_S_amplitude(
                S_values,
                j1, j2,
                m1_initial, m2_initial,
                m1_final, m2_final,
                M, lam, t,
                executor=executor,
                n_s_chunks=n_s_chunks,
            )

            P_ij = np.abs(amplitude)**2
            Nmu += weight * j * P_ij

    return Nmu / N1


# ============================================================
# Calculate one (alpha, time) point
# ============================================================

def calculate_one_time_point(alpha, t, executor):
    """Calculate RS and analytical probabilities at one time."""

    if t == 0.0:
        P_rs = 0.0
    else:
        result_rs = run_rs_mean_field(
            alpha=alpha,
            Ne_local=Ne,
            Nx_local=Nx,
            Jcoupling=J,
            t_table=np.array([0.0, t]),
            use_vacuum=use_vacuum,
            use_matter=use_matter,
        )
        P_rs = result_rs["P_e_to_mu_avg"][-1]

    P_analytic = collective_oscillation_probability(
        N1=Ne,
        N2=Nx,
        alpha=alpha,
        t=t,
        lam=J,
        executor=executor,
        n_s_chunks=n_workers,
    )

    return float(t), float(P_rs), float(P_analytic)


# ============================================================
# Main: one HTCondor process = one (alpha, time) point
# ============================================================

def main():
    # HTCondor passes its zero-based $(Process) value as --task-id.
    array_id = args.task_id

    n_times_total = len(times)
    n_alpha_total = len(alpha_cases)
    n_tasks_total = n_times_total * n_alpha_total

    if array_id < 0 or array_id >= n_tasks_total:
        raise RuntimeError(
            f"Invalid HTCondor process ID {array_id}; "
            f"valid IDs are 0 to {n_tasks_total - 1}."
        )

    # With alpha_cases containing only pi/2, task IDs map directly to times.
    alpha_idx = array_id // n_times_total
    time_idx = array_id % n_times_total

    alpha, alpha_label = alpha_cases[alpha_idx]
    t = float(times[time_idx])

    print("\n==============================================")
    print(f"HTCondor process = {array_id}")
    print(f"Alpha index = {alpha_idx}")
    print(f"Alpha = {alpha_label}")
    print(f"Time index = {time_idx}")
    print(f"Time = {t:.10g}")
    print(f"S workers = {n_workers}")
    print("==============================================", flush=True)

    # One pool per Condor job. It is reused for all (i,j) amplitudes
    # in this time point; do not create a new pool inside the S loops.
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        t_value, P_rs_value, P_analytic_value = calculate_one_time_point(
            alpha, t, executor
        )

    df = pd.DataFrame([{
        "time": t_value,
        "alpha": alpha,
        "P_RS": P_rs_value,
        "P_analytic": P_analytic_value,
    }])

    # The EOS directory must be mounted and writable on the execute node.\n    os.makedirs(args.output_dir, exist_ok=True)

    output_filename = os.path.join(
        args.output_dir,
        f"Analytic_vsRS_Ne{Ne}_Nx{Nx}"
        f"_alpha{alpha_idx}"
        f"_t{t:.10f}.csv"
    )

    df.to_csv(output_filename, index=False)

    print("\n==============================================")
    print(f"Task {array_id} completed.")
    print(f"Alpha = {alpha_label}")
    print(f"Time = {t:.10g}")
    print(f"P_RS = {P_rs_value:.12g}")
    print(f"P_analytic = {P_analytic_value:.12g}")
    print(f"Results saved to: {output_filename}")
    print("==============================================", flush=True)


if __name__ == "__main__":
    main()
