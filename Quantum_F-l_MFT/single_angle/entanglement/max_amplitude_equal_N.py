#!/usr/bin/env python
# coding: utf-8

# # Quantum_FL_RS_general_Ne_Nx
# 
# Clean generalized notebook for comparing the many-body Qiskit evolution with the Raffelt--Sigl mean-field evolution for
# 
# \[
# N_e\;\nu_e + N_x\;\nu_x(\alpha),
# \qquad
# \nu_x(\alpha)=\cos\alpha\,\nu_e+\sin\alpha\,\nu_\mu .
# \]
# 
# This is the generalized version of the older fixed \(1\nu_e+15\nu_x\) notebook.
# 
# Default choice:
# 
# \[
# N_e=1,\qquad N_x=15.
# \]
# 
# To check \(N_e=2\) later, change only `Ne` in Cell 1.

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integ



# In[2]:


# =============================
# CELL 1: Imports and parameters
# =============================

# -----------------------------
# Particle numbers
# -----------------------------


# -----------------------------
# Physics parameters
# -----------------------------
E = 1.0
dm2 = 1.0
theta_vac = 0.195

sin_2th = np.sin(2.0 * theta_vac)
cos_2th = np.cos(2.0 * theta_vac)
omega1 = dm2 / (4.0 * E)

bx = omega1 * np.sin(2.0 * theta_vac)
by = 0.0
bz = -omega1 * np.cos(2.0 * theta_vac)

# This is the scale used for the dimensionless time axis t*mu.
mu = 1

# -----------------------------
# Evolution choices
# -----------------------------
# Keep these False to match the later cells of the old e1_x15 notebook:
# self-interaction only, with no vacuum and no matter term.
use_vacuum = False
use_matter = False

# -----------------------------
# Time / Trotter / sampling parameters
# -----------------------------
dt = 0.001
T_max = 10 #200.0
sample_every = 2000

n_steps_max = int(round(T_max / dt))
times = np.arange(0, n_steps_max+1 , sample_every) * dt


# -----------------------------
# Alpha cases
# -----------------------------
alpha_cases = [
    (np.pi/2, r"\pi/2"),
    (np.pi/4, r"\pi/4"),
]

#print(f"Using Ne = {Ne}, Nx = {Nx}, total N = {N}")
#print(f"omega1 = {omega1}")
#print(f"mu = omega1 * N = {mu}")
#print(f"Number of sampled times = {len(times)}, T_max = {T_max}, dt = {dt}")
#print(f"Evolution mode: self-interaction only = {not use_vacuum and not use_matter}")


# In[3]:


# =======================================
# CELL 2: Interaction matrix J_ij
# =======================================



#J = interaction_matrix(N, dm2, E)
J=1
#print("J shape =", J.shape)
#print("J min/max =", J.min(), J.max())


# In[ ]:





# ## Figures for different \(\alpha\)
# 
# Each cell below runs one \(\alpha\) case and produces one figure.
# 
# The plotted observable is the average conversion probability of the initially electron-flavor group:
# 
# \[
# \left\langle P(\nu_e\rightarrow \nu_\mu)\right\rangle_{N_e}.
# \]

# In[4]:


import numpy as np
from scipy.special import gammaln
from sympy.physics.wigner import clebsch_gordan
from sympy import S as sympy_S


def entanglement_entropy(
    N1,
    N2,
    t,
    alpha,
    lam=1.0,
    large_N_correction=True,
    N2_threshold=10,
    sector_cutoff=1e-10
):
    """
    Entanglement entropy of beam 1 for

        H = 2 lambda S^2

    with

        E_S = 1 * lambda S(S+1).

    Beam-2 sectors are labelled by

        i = N2/2 - m2

    so that

        m2 = j2 - i.

    The binomial sector weight is

        W_i =
        C(N2,i)
        (cos^2 alpha)^(N2-i)
        (sin^2 alpha)^i.

    Therefore,

        alpha = 0:
            i = 0
            m2 = +j2

        alpha = pi/2:
            i = N2
            m2 = -j2

    This convention is identical to the conversion-probability
    calculation.
    """

    # ============================================================
    # Spin quantum numbers
    # ============================================================

    j1 = N1 / 2
    j2 = N2 / 2

    Jmax = j1 + j2

    # ============================================================
    # Initial-state probabilities
    # ============================================================

    p_e = np.cos(alpha) ** 2
    p_mu = np.sin(alpha) ** 2

    p_e = np.clip(p_e, 0.0, 1.0)
    p_mu = np.clip(p_mu, 0.0, 1.0)

    # ============================================================
    # Exact endpoint checks
    # ============================================================

    alpha_is_exact_zero = np.isclose(
        alpha,
        0.0,
        atol=1e-14
    )

    alpha_is_exact_pi_over_2 = np.isclose(
        alpha,
        np.pi / 2,
        atol=1e-14
    )

    # ============================================================
    # DETERMINE WHICH i-SECTORS TO CALCULATE
    # ============================================================

    if alpha_is_exact_pi_over_2:

        # --------------------------------------------------------
        # Pure nu_mu beam-2 state
        #
        # i = N2
        # m2 = j2 - N2 = -j2
        # --------------------------------------------------------

        i_values = [N2]

    elif alpha_is_exact_zero:

        # --------------------------------------------------------
        # Pure nu_e beam-2 state
        #
        # i = 0
        # m2 = j2
        # --------------------------------------------------------

        i_values = [0]

    elif (
        large_N_correction
        and N2 >= N2_threshold
    ):

        # --------------------------------------------------------
        # Large-N calculation
        #
        # i ~ Binomial(N2, p_mu)
        # --------------------------------------------------------

        mean_i = N2 * p_mu

        sigma_i = np.sqrt(
            N2 * p_mu * p_e
        )

        if sigma_i == 0.0:

            i_min = int(round(mean_i))
            i_max = i_min

        else:

            i_min = max(
                0,
                int(np.floor(
                    mean_i - 8.0 * sigma_i
                ))
            )

            i_max = min(
                N2,
                int(np.ceil(
                    mean_i + 8.0 * sigma_i
                ))
            )

        i_values = range(
            i_min,
            i_max + 1
        )

    else:

        # --------------------------------------------------------
        # Small-N calculation
        #
        # Retain every sector.
        # --------------------------------------------------------

        i_values = range(
            N2 + 1
        )

    # ============================================================
    # Construct c_m for retained sectors
    # ============================================================

    c = {}

    retained_weight = 0.0

    for i in i_values:

        # --------------------------------------------------------
        # Binomial sector weight
        #
        # W_i =
        # C(N2,i)
        # p_e^(N2-i)
        # p_mu^i
        #
        # Evaluate through logarithms for numerical stability.
        # --------------------------------------------------------

        if p_e == 0.0:

            # Pure nu_mu state
            if i != N2:
                continue

            weight = 1.0

        elif p_mu == 0.0:

            # Pure nu_e state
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
        # Apply cutoff only for large-N calculation
        # --------------------------------------------------------

        if (
            large_N_correction
            and N2 >= N2_threshold
            and weight < sector_cutoff
        ):
            continue

        # --------------------------------------------------------
        # Same convention as probability function:
        #
        # m2 = j2 - i
        # --------------------------------------------------------

        m2 = j2 - i

        # --------------------------------------------------------
        # Since
        #
        #     W_i = |c_i|^2
        #
        # and
        #
        #     c_i = (-1)^i sqrt(W_i),
        #
        # construct the coefficient directly from weight.
        #
        # This avoids evaluating sqrt(comb(N2,i)) directly.
        # --------------------------------------------------------

        c[m2] = (
            (-1.0) ** i
            * np.sqrt(weight)
        )

        retained_weight += weight

    # ============================================================
    # Normalize retained state
    # ============================================================

    if retained_weight <= 0.0:
        raise RuntimeError(
            "No initial m-sector survived the sector cutoff."
        )

    norm = np.sqrt(
        retained_weight
    )

    for m2 in c:
        c[m2] /= norm

    m_values = list(
        c.keys()
    )

    # ============================================================
    # Clebsch-Gordan coefficient
    # ============================================================

    def CG(
        j1_,
        m1_,
        j2_,
        m2_,
        S_,
        M_
    ):

        return float(
            clebsch_gordan(
                sympy_S(int(2 * j1_)) / 2,
                sympy_S(int(2 * j2_)) / 2,
                sympy_S(int(2 * S_)) / 2,
                sympy_S(int(2 * m1_)) / 2,
                sympy_S(int(2 * m2_)) / 2,
                sympy_S(int(2 * M_)) / 2
            )
        )

    # ============================================================
    # Energy
    #
    # H = 2 lambda S^2
    #
    # E_S = 2 lambda S(S+1)
    # ============================================================

    def E_S(S):

        return (
            1.0
            * lam
            * S
            * (S + 1)
        )

    # ============================================================
    # Calculate A_{j,m}
    # ============================================================

    A = {}

    for m2 in m_values:

        # --------------------------------------------------------
        # Total magnetic quantum number
        #
        # M = m1 + m2
        #   = j1 + m2
        # --------------------------------------------------------

        M = j1 + m2

        # --------------------------------------------------------
        # Recover i:
        #
        # m2 = j2 - i
        #
        # therefore
        #
        # i = j2 - m2
        # --------------------------------------------------------

        i = int(
            round(j2 - m2)
        )

        # --------------------------------------------------------
        # Maximum number of conversions in beam 1
        # --------------------------------------------------------

        jmax = min(
            i,
            N1
        )

        # --------------------------------------------------------
        # Allowed total-spin range
        # --------------------------------------------------------

        Smin = max(
            M,
            abs(j1 - j2)
        )

        for j in range(
            jmax + 1
        ):

            # ----------------------------------------------------
            # Final magnetic quantum numbers
            #
            # m1 -> j1-j
            # m2 -> m2+j
            #
            # M remains unchanged.
            # ----------------------------------------------------

            m1_final = j1 - j
            m2_final = m2 + j

            amplitude = 0.0j

            # ----------------------------------------------------
            # Sum over total spin S
            # ----------------------------------------------------

            for S in np.arange(
                Smin,
                Jmax + 1,
                1
            ):

                C_initial = CG(
                    j1,
                    j1,
                    j2,
                    m2,
                    S,
                    M
                )

                C_final = CG(
                    j1,
                    m1_final,
                    j2,
                    m2_final,
                    S,
                    M
                )

                amplitude += (
                    C_initial
                    * C_final
                    * np.exp(
                        -1j
                        * E_S(S)
                        * t
                    )
                )

            A[(j, m2)] = amplitude

    # ============================================================
    # Construct reduced density matrix
    #
    # rho_jk =
    #
    # sum_m
    # c_m c*_(m+j-k)
    # A_(j,m) A*_(k,m+j-k)
    #
    # Conservation of M requires
    #
    # m' = m + j - k.
    # ============================================================

    rho1 = np.zeros(
        (N1 + 1, N1 + 1),
        dtype=complex
    )

    for j in range(
        N1 + 1
    ):

        for k in range(
            N1 + 1
        ):

            rho_jk = 0.0j

            for m2 in m_values:

                mp = (
                    m2
                    + j
                    - k
                )

                # ------------------------------------------------
                # m' must be a retained sector
                # ------------------------------------------------

                if mp not in c:
                    continue

                # ------------------------------------------------
                # Required amplitudes
                # ------------------------------------------------

                if (
                    j,
                    m2
                ) not in A:
                    continue

                if (
                    k,
                    mp
                ) not in A:
                    continue

                rho_jk += (
                    c[m2]
                    * np.conjugate(c[mp])
                    * A[(j, m2)]
                    * np.conjugate(
                        A[(k, mp)]
                    )
                )

            rho1[j, k] = rho_jk

    # ============================================================
    # Hermitize against numerical roundoff
    # ============================================================

    rho1 = 0.5 * (
        rho1
        + rho1.conjugate().T
    )

    # ============================================================
    # Eigenvalues
    # ============================================================

    eigvals = np.linalg.eigvalsh(
        rho1
    )

    # Remove tiny numerical negative values
    eigvals = np.clip(
        eigvals,
        0.0,
        None
    )

    # ============================================================
    # Normalize
    # ============================================================

    trace = np.sum(
        eigvals
    )

    if trace <= 0.0:
        raise RuntimeError(
            "Reduced density matrix has zero trace."
        )

    eigvals /= trace

    # ============================================================
    # Von Neumann entropy
    # ============================================================

    nonzero = (
        eigvals > 1e-14
    )

    entropy = -np.sum(
        eigvals[nonzero]
        * np.log(
            eigvals[nonzero]
        )
    )

    return (
        entropy,
        rho1,
        eigvals
    )


# In[ ]:


# ============================================================
# MAXIMUM OSCILLATION AMPLITUDE OF ENTANGLEMENT
# N1 = 1; user-defined N2
# ============================================================

import numpy as np
from scipy.signal import find_peaks
import os
import sys
# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

if len(sys.argv) != 2:
    raise SystemExit("Usage: python3 max_amplitude_equal_N.py N")

N = int(sys.argv[1])
if N < 1:
    raise ValueError("N must be a positive integer.")

# Equal beam populations:
N1 = N
N2 = N

# Time interval in units of lambda^{-1}
t_values = np.linspace(0, 10, 1001)

lam = J

alpha_cases = [
    (np.pi/2, r"$\alpha=\pi/2$"),
    (np.pi/4, r"$\alpha=\pi/4$"),
]

# ------------------------------------------------------------
# Calculate maximum oscillation amplitude for each alpha
# ------------------------------------------------------------

amplitude_data = {}

for alpha, alpha_label in alpha_cases:

    print(f"\nCalculating {alpha_label} for Ne = Nx = N = {N}")

    # Calculate entropy as a function of time
    S_time = []

    for t_scaled in t_values:

        t = t_scaled / lam

        entropy, rho1, eigvals = entanglement_entropy(
            N1=N1,
            N2=N2,
            t=t,
            alpha=alpha,
            lam=lam
        )

        S_time.append(entropy)

    S_time = np.asarray(S_time)

    # Find local maxima and minima
    maxima, _ = find_peaks(S_time)
    minima, _ = find_peaks(-S_time)

    # Combine extrema in chronological order
    extrema = sorted(
        [(idx, "max") for idx in maxima]
        + [(idx, "min") for idx in minima]
    )

    # Calculate half peak-to-trough amplitudes
    # using consecutive extrema of opposite type
    local_amplitudes = []

    for k in range(len(extrema) - 1):

        idx1, type1 = extrema[k]
        idx2, type2 = extrema[k + 1]

        if type1 != type2:

            A = 0.5 * abs(
                S_time[idx2] - S_time[idx1]
            )

            local_amplitudes.append(A)

    # Maximum oscillation amplitude for this N2
    if len(local_amplitudes) > 0:
        A_max = np.max(local_amplitudes)
    else:
        A_max = 0.0

    amplitude_data[alpha_label] = A_max

    print(f"A_max = {A_max:.12e}")


# ============================================================
# Save result for this N2
# ============================================================

output_dir = "/eos/user/u/urahaman/SWAN_projects/Quantum_F-L_MFT/single_angle/entanglement/Ne=Nx=N"

os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    f"max_oscillation_amplitude_Ne=Nx=N_{N}.txt"
)

A_max_alpha_pi2 = amplitude_data[r"$\alpha=\pi/2$"]
A_max_alpha_pi4 = amplitude_data[r"$\alpha=\pi/4$"]

np.savetxt(
    output_file,
    [[N, A_max_alpha_pi2, A_max_alpha_pi4]],
    header="N A_max_alpha_pi2 A_max_alpha_pi4",
    fmt=["%d", "%.12e", "%.12e"]
)

print(f"Data saved to: {output_file}")

