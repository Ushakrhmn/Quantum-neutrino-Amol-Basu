#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Time-averaged analytical many-body conversion probability for fixed N1=128.

HTCondor parallelisation:
    One Condor process handles one N2 value from N2_VALUES.
    Each process calculates alpha=pi/2 and alpha=pi/4 independently.

Output:
    One two-column data file per (N2, alpha), containing:
        N2/N1    P_avg
"""

import argparse
import os
import numpy as np
import scipy.integrate as integ
from scipy.special import gammaln
from sympy.physics.wigner import clebsch_gordan
from sympy import S as sympy_S


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Time-averaged analytical MB conversion probability"
)
parser.add_argument(
    "--task-id",
    type=int,
    required=True,
    help="HTCondor process ID (0 to 21)",
)
parser.add_argument(
    "--output-dir",
    default="/eos/user/u/urahaman/SWAN_projects/Quantum_F-L_MFT/single_angle/Time-averaged/",
    help="Directory in which output data files are saved",
)
args = parser.parse_args()


# ---------------------------------------------------------------------
# Physics constants used by the Raffelt--Sigl mean-field solver
# ---------------------------------------------------------------------

E = 1.0
dm2 = 1.0
theta_vac = 0.195
omega1 = dm2 / (4.0 * E)

# ---------------------------------------------------------------------
# Calculation parameters
# ---------------------------------------------------------------------

N1 = 128
N2_VALUES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

ALPHA_CASES = [
    (np.pi / 2, "pi2"),
    (np.pi / 4, "pi4"),
]

T_START = 0.0
T_END = 100.0
N_TIMES = 1000
LAM = 1.0

# ============================================
# CELL 4: Raffelt--Sigl mean-field solver
# ============================================

# Pauli matrices
sigma_0 = np.array([[1, 0],  [0,  1]], dtype=complex)
sigma_1 = np.array([[0, 1],  [1,  0]], dtype=complex)
sigma_2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_3 = np.array([[1, 0],  [0, -1]], dtype=complex)


def P_osc_RS(t_table, theta, omega, lam, J, initial_flavors=None, alpha=None):
    """
    Raffelt--Sigl two-flavor polarization-vector evolution.

    Parameters
    ----------
    t_table : array
        Sampled times.
    theta : float
        Vacuum mixing angle.
    omega : array
        Vacuum frequencies for all modes.
    lam : float
        Matter strength.
    J : array
        Coupling matrix.
    initial_flavors : array
        Entries may be:
            'e'  : |nu_e>
            'x'  : |nu_mu>
            'mu' : |nu_mu>
            'a'  : cos(alpha)|nu_e> + sin(alpha)|nu_mu>
    alpha : float
        Superposition angle for every mode labeled 'a'.
    """
    n_modes = omega.size

    u = np.array([[np.cos(theta), np.sin(theta)],
                  [-np.sin(theta), np.cos(theta)]])
    b = 0.5 * np.diag([-1, 1])
    b = u @ b @ u.T
    l = np.diag([1, 0])

    Ee = np.array([0.0, 0.0,  1.0])
    Emu = np.array([0.0, 0.0, -1.0])

    B = np.real(np.array([np.trace(b @ sigma_1),
                          np.trace(b @ sigma_2),
                          np.trace(b @ sigma_3)]))
    L =  np.real(np.array([np.trace(l @ sigma_1),
                          np.trace(l @ sigma_2),
                          np.trace(l @ sigma_3)]))

    ini_state = np.where(omega > 0, Ee[:, None], Emu[:, None])

    if initial_flavors is not None:
        initial_flavors = np.asarray(initial_flavors)

        for f in initial_flavors:
            if f not in ["e", "x", "mu", "a"]:
                raise ValueError(f"Unknown flavor label: {f}")
            if f == "a" and alpha is None:
                raise ValueError("Flavor label 'a' requires alpha.")

        ini_state[:, initial_flavors == "e"] = Ee[:, None]
        ini_state[:, initial_flavors == "x"] = Emu[:, None]
        ini_state[:, initial_flavors == "mu"] = Emu[:, None]
        ini_state[:, initial_flavors == "a"] = np.array(
            [np.sin(2.0 * alpha), 0.0, np.cos(2.0 * alpha)]
        )[:, None]

    def rhs(t, P_flat):
        """
        dP_k/dt = H_k x P_k,
        H_k = omega_k B + lambda L + sum_j J_kj P_j.
        """
        res = np.zeros(3 * n_modes)
        PP = np.reshape(P_flat, (n_modes, 3)).T
        
        for k in range(n_modes):
            H_k = omega[k] * B + lam * L + J * np.sum(PP, axis=1)
            res[3*k:3*k+3] = np.cross(H_k, PP[:, k])

        return res
    
   # return integ.solve_ivp(
   #     rhs,
   #     (t_table[0], t_table[-1]),
   #     ini_state.T.flatten(),
   #     t_eval=t_table,
   # )
    return integ.solve_ivp(
        rhs,
        (t_table[0], t_table[-1]),
        ini_state.T.flatten(),
        t_eval=t_table,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )

# =====================================================
# CELL 6: RS solver and combined alpha-case runner
# =====================================================

def run_rs_mean_field(alpha, Ne, Nx, J, times,
                      use_vacuum=False, use_matter=False):
    """
    Run the Raffelt--Sigl mean-field evolution for the same initial state.

    Default:
        omega = 0,
        lambda = 0,

    so this solves the self-interaction-only mean-field problem, matching
    the old e1_x15 comparison.
    """
    N = Ne + Nx

    if use_vacuum:
        omega = np.ones(N) * omega1
        theta_rs = theta_vac
    else:
        omega = np.zeros(N)
        theta_rs = 0.0

    lam = 1.0 if use_matter else 0.0

    initial_flavors = np.array(["e"] * Ne + ["a"] * Nx)

    sol = P_osc_RS(
        times,
        theta_rs,
        omega,
        lam,
        J,
        initial_flavors=initial_flavors,
        alpha=alpha,
    )

    P_all = sol.y
    P = P_all.reshape(N, 3, -1)
    Pz = P[:, 2, :]

    # P(nu_mu) = (1 - Pz)/2 for each mode.
    P_mu = 0.5 * (1.0 - Pz)

    return {
        "sol": sol,
        "P": P,
        "Pz": Pz,
        "P_mu": P_mu,
        "P_e_to_mu_avg": np.mean(P_mu[:Ne, :], axis=0),
    }




# ---------------------------------------------------------------------
# Clebsch-Gordan coefficient
# ---------------------------------------------------------------------

def cg_coefficient(j1, m1, j2, m2, J, M):
    """
    Clebsch-Gordan coefficient

        <j1,m1; j2,m2 | J,M>

    using the SymPy convention.
    """
    return float(
        clebsch_gordan(
            sympy_S(j1),
            sympy_S(j2),
            sympy_S(J),
            sympy_S(m1),
            sympy_S(m2),
            sympy_S(M)
        )
    )



def collective_oscillation_probability(
    N1,
    N2,
    alpha,
    t,
    lam=1.0,
    large_N_correction=True,
    N1_threshold=10,
    N2_threshold=10,
    sector_cutoff=1e-10
):
    """
    Collective nu_e -> nu_mu oscillation probability for a two-beam system.

    The function distinguishes between:

        1. The efficient pure-nu_mu approximation for alpha = pi/2
           when the system is not in the large-N regime.

        2. The full sector sum when large-N effects are relevant.

    Parameters
    ----------
    N1 : int
        Number of initial nu_e neutrinos in beam 1.

    N2 : int
        Number of neutrinos in beam 2.

    alpha : float
        Mixing angle appearing in

            |x> = cos(alpha)|e> + sin(alpha)|mu>.

    t : float or array-like
        Evolution time.

    lam : float, optional
        Interaction strength lambda.

    large_N_correction : bool, optional
        If True, activate the large-N treatment.

    N1_threshold : int, optional
        N1 above which the large-N treatment is activated.

    N2_threshold : int, optional
        N2 above which the large-N treatment is activated.

    sector_cutoff : float, optional
        Binomial sectors whose relative weight is smaller than this
        are neglected in the large-N calculation.

    Returns
    -------
    P_emu : float or ndarray
        Conversion probability for one neutrino in beam 1.
    """

    # ============================================================
    # Input checks
    # ============================================================

    if not isinstance(N1, (int, np.integer)):
        raise TypeError("N1 must be an integer.")

    if not isinstance(N2, (int, np.integer)):
        raise TypeError("N2 must be an integer.")

    if N1 < 1 or N2 < 1:
        raise ValueError("N1 and N2 must be positive integers.")

    # ============================================================
    # Spin quantum numbers
    # ============================================================

    j1 = N1 / 2
    j2 = N2 / 2

    Jmax = j1 + j2

    # ============================================================
    # Time array
    # ============================================================

    t = np.asarray(t, dtype=float)

    Nmu = np.zeros_like(t, dtype=float)

    # ============================================================
    # Mixing probabilities
    # ============================================================

    c = np.cos(alpha)
    s = np.sin(alpha)

    p_e = c**2
    p_mu = s**2

    # Remove tiny floating-point excursions
    p_e = np.clip(p_e, 0.0, 1.0)
    p_mu = np.clip(p_mu, 0.0, 1.0)

    # ============================================================
    # Determine whether we are at the exact endpoint
    # ============================================================

    alpha_is_exact_pi_over_2 = (
        alpha == np.pi / 2
    )

    # ============================================================
    # Large-N physics indicator
    #
    # For alpha close to pi/2, the relevant parameter is
    #
    #       N2 * cot^2(alpha)
    #
    # because
    #
    #   W_{N2-1}/W_{N2}
    #       = N2 cot^2(alpha).
    #
    # Large N1 is also treated as a collective regime because
    # the number of allowed conversion channels j grows with N1.
    # ============================================================

    if p_mu > 0:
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

    # ============================================================
    # SPECIAL CASE:
    #
    # EXACT alpha = pi/2 AND NOT large-N
    #
    # Here |x> = |mu> exactly and only i=N2 contributes.
    #
    # This retains your original fast calculation.
    # ============================================================

    if alpha_is_exact_pi_over_2 and not large_N_system:

        i = N2

        M = Jmax - i

        Smin = max(
            M,
            abs(j1 - j2)
        )

        for j in range(1, min(i, N1) + 1):

            m1_initial = j1
            m2_initial = j2 - i

            m1_final = j1 - j
            m2_final = j2 - i + j

            real_part = np.zeros_like(t, dtype=float)
            imag_part = np.zeros_like(t, dtype=float)

            S_values = np.arange(
                Smin,
                Jmax + 1,
                1
            )

            for Stotal in S_values:

                C_initial = cg_coefficient(
                    j1,
                    m1_initial,
                    j2,
                    m2_initial,
                    Stotal,
                    M
                )

                C_final = cg_coefficient(
                    j1,
                    m1_final,
                    j2,
                    m2_final,
                    Stotal,
                    M
                )

                coefficient = C_initial * C_final

                E_S = 2 * lam * Stotal * (Stotal + 1)

                real_part += (
                    coefficient * np.cos(E_S * t)
                )

                imag_part -= (
                    coefficient * np.sin(E_S * t)
                )

            P_ij = real_part**2 + imag_part**2

            Nmu += j * P_ij

        return Nmu / N1

    # ============================================================
    # DETERMINE WHICH i-SECTORS TO CALCULATE
    # ============================================================

    if large_N_system:

        # --------------------------------------------------------
        # Large-N calculation
        #
        # Define
        #
        #       k = N2 - i
        #
        # where k is the number of nu_e components in beam 2.
        #
        # The binomial distribution is concentrated around
        #
        #       k ~ N2 cos^2(alpha).
        # --------------------------------------------------------

        mean_k = N2 * p_e

        sigma_k = np.sqrt(
            N2 * p_e * p_mu
        )

        # --------------------------------------------------------
        # If alpha is extremely close to pi/2, the distribution
        # is concentrated near k=0. Otherwise it can be centered
        # at a nonzero k.
        #
        # Keep several standard deviations around the peak.
        # --------------------------------------------------------

        k_center = int(round(mean_k))

        k_min = max(
            0,
            int(np.floor(mean_k - 8.0 * sigma_k))
        )

        k_max = min(
            N2,
            int(np.ceil(mean_k + 8.0 * sigma_k))
        )

        # Make sure the pure nu_mu sector is included whenever
        # it has nonzero weight.
        k_min = 0

        i_values = [
            N2 - k
            for k in range(k_min, k_max + 1)
        ]

    else:

        # --------------------------------------------------------
        # Ordinary general calculation
        # --------------------------------------------------------

        i_values = range(1, N2 + 1)

    # ============================================================
    # MAIN SECTOR SUM
    # ============================================================

    for i in i_values:

        # --------------------------------------------------------
        # The i=0 sector cannot produce nu_mu neutrinos in beam 1.
        # --------------------------------------------------------

        if i == 0:
            continue

        # --------------------------------------------------------
        # Binomial weight
        #
        #       W_i =
        #       C(N2,i)
        #       (cos^2 alpha)^(N2-i)
        #       (sin^2 alpha)^i
        #
        # Use logarithms for numerical stability.
        # --------------------------------------------------------

        if p_e == 0.0:

            # Exact pure-nu_mu beam-2 state
            if i != N2:
                continue

            weight = 1.0

        elif p_mu == 0.0:

            # Pure nu_e beam-2 state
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

        # --------------------------------------------------------
        # Ignore numerically irrelevant sectors.
        #
        # The relative criterion is used only in the large-N
        # calculation.
        # --------------------------------------------------------

        if large_N_system and weight < sector_cutoff:
            continue

        # --------------------------------------------------------
        # Total magnetic quantum number
        # --------------------------------------------------------

        M = Jmax - i

        # --------------------------------------------------------
        # Allowed total-spin range
        # --------------------------------------------------------

        Smin = max(
            M,
            abs(j1 - j2)
        )

        S_values = np.arange(
            Smin,
            Jmax + 1,
            1
        )

        # --------------------------------------------------------
        # Number of possible conversions in beam 1
        # --------------------------------------------------------

        for j in range(
            1,
            min(i, N1) + 1
        ):

            # Initial product state

            m1_initial = j1
            m2_initial = j2 - i

            # Final product state

            m1_final = j1 - j
            m2_final = j2 - i + j

            # ----------------------------------------------------
            # Transition amplitude
            # ----------------------------------------------------

            real_part = np.zeros_like(
                t,
                dtype=float
            )

            imag_part = np.zeros_like(
                t,
                dtype=float
            )

            # ----------------------------------------------------
            # Sum over total spin S
            # ----------------------------------------------------

            for Stotal in S_values:

                C_initial = cg_coefficient(
                    j1,
                    m1_initial,
                    j2,
                    m2_initial,
                    Stotal,
                    M
                )

                C_final = cg_coefficient(
                    j1,
                    m1_final,
                    j2,
                    m2_final,
                    Stotal,
                    M
                )

                coefficient = (
                    C_initial * C_final
                )

                # Energy eigenvalue

                E_S = (
                    2 * lam
                    * Stotal
                    * (Stotal + 1)
                )

                # e^{-i E_S t}

                real_part += (
                    coefficient
                    * np.cos(E_S * t)
                )

                imag_part -= (
                    coefficient
                    * np.sin(E_S * t)
                )

            # ----------------------------------------------------
            # Transition probability
            # ----------------------------------------------------

            P_ij = (
                real_part**2
                + imag_part**2
            )

            # ----------------------------------------------------
            # Contribution to <N_mu>
            # ----------------------------------------------------

            Nmu += (
                weight
                * j
                * P_ij
            )

    # ============================================================
    # Probability for one neutrino in beam 1
    # ============================================================

    return Nmu / N1

# ---------------------------------------------------------------------
# Time-averaged MB and Raffelt--Sigl mean-field probabilities
# ---------------------------------------------------------------------

def time_averaged_probabilities(
    N1,
    N2,
    alpha,
    t_start=T_START,
    t_end=T_END,
    n_times=N_TIMES,
    lam=LAM,
    large_N_correction=True,
    N1_threshold=10,
    N2_threshold=10,
    sector_cutoff=1e-10,
):
    """
    Calculate time-averaged MB and RS conversion probabilities over
    the same time grid and interval.
    """

    times = np.linspace(t_start, t_end, n_times)

    # Exact analytical many-body probability.
    P_MB_values = collective_oscillation_probability(
        N1=N1,
        N2=N2,
        alpha=alpha,
        t=times,
        lam=lam,
        large_N_correction=large_N_correction,
        N1_threshold=N1_threshold,
        N2_threshold=N2_threshold,
        sector_cutoff=sector_cutoff,
    )

    P_MB_avg = np.trapz(P_MB_values, times) / (t_end - t_start)

    # Raffelt--Sigl mean-field evolution for the same initial state.
    rs_result = run_rs_mean_field(
        alpha=alpha,
        Ne=N1,
        Nx=N2,
        J=lam,
        times=times,
        use_vacuum=False,
        use_matter=False,
    )

    P_RS_values = rs_result["P_e_to_mu_avg"]
    P_RS_avg = np.trapz(P_RS_values, times) / (t_end - t_start)

    return float(P_MB_avg), float(P_RS_avg)


# ---------------------------------------------------------------------
# Main: one HTCondor job per (alpha, N2)
# ---------------------------------------------------------------------

def main():
    n_n2 = len(N2_VALUES)
    n_alpha = len(ALPHA_CASES)
    n_total_tasks = n_n2 * n_alpha

    if not 0 <= args.task_id < n_total_tasks:
        raise ValueError(
            f"Invalid task ID {args.task_id}; expected 0 to {n_total_tasks - 1}."
        )

    # Task IDs 0--10: alpha=pi/2, N2_VALUES in listed order.
    # Task IDs 11--21: alpha=pi/4, N2_VALUES in listed order.
    alpha_idx = args.task_id // n_n2
    n2_idx = args.task_id % n_n2

    alpha, alpha_label = ALPHA_CASES[alpha_idx]
    N2 = N2_VALUES[n2_idx]
    ratio = N2 / N1

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"N1 = {N1}, N2 = {N2}, N2/N1 = {ratio}", flush=True)
    print(f"alpha = {alpha_label} ({alpha:.12g})", flush=True)
    print(
        f"Time interval = [{T_START}, {T_END}], samples = {N_TIMES}",
        flush=True,
    )

    print(
        f"\\nCalculating N1={N1}, N2={N2}, alpha={alpha_label}",
        flush=True,
    )

    P_MB_avg, P_RS_avg = time_averaged_probabilities(
        N1=N1,
        N2=N2,
        alpha=alpha,
        t_start=T_START,
        t_end=T_END,
        n_times=N_TIMES,
        lam=LAM,
    )

    output_filename = os.path.join(
        args.output_dir,
        f"P_avg_N1_{N1}_N2_{N2}_alpha_{alpha_label}.dat",
    )

    # Three columns: N2/N1, time-averaged MB probability,
    # and time-averaged Raffelt--Sigl mean-field probability.
    np.savetxt(
        output_filename,
        np.array([[ratio, P_MB_avg, P_RS_avg]]),
        header="N2_over_N1    P_avg_MB    P_avg_RS",
        fmt=["%.12e", "%.12e", "%.12e"],
    )

    print(f"N2/N1 = {ratio:.12e}", flush=True)
    print(f"P_avg_MB = {P_MB_avg:.12e}", flush=True)
    print(f"P_avg_RS = {P_RS_avg:.12e}", flush=True)
    print(f"Saved: {output_filename}", flush=True)
    print(f"\\nCompleted task {args.task_id} for N2={N2}, alpha={alpha_label}.", flush=True)


if __name__ == "__main__":
    main()
