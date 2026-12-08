"""
Ideal GKP States Visualization Script
=====================================
Plots ideal (infinite-energy) time-frequency GKP grid states as Dirac delta combs:
    |\psi_L> = \alpha |0_L> + \beta |1_L>

Examples:
- Logical |0_L>: alpha = 1.0, beta = 0.0 (Only even frequency teeth)
- Logical |1_L>: alpha = 0.0, beta = 1.0 (Only odd frequency teeth)
- Logical |+_L>: alpha = 1/sqrt(2), beta = 1/sqrt(2) (All frequency teeth present)

Author: Andriana Misailidi
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def plot_dirac_comb(ax, positions, heights, color, label=None):
    """Draw ideal Dirac delta peaks as vertical arrows on a zero baseline."""
    ax.axhline(0, color="black", lw=0.9)
    first = True
    for pos, h in zip(positions, heights):
        if np.isclose(h, 0.0):
            continue
        ax.annotate(
            "",
            xy=(pos, h),
            xytext=(pos, 0.0),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.25,head_length=0.45",
                color=color,
                lw=1.6,
                shrinkA=0,
                shrinkB=0,
            ),
            label=label if first else None,
        )
        first = False
    # Add legend proxy if needed
    if label is not None:
        ax.plot([], [], color=color, lw=1.6, marker="^", markersize=5, label=label)


def generate_tf_gkp_plots(
    alpha=1.0 / np.sqrt(2),
    beta=1.0 / np.sqrt(2),
    n_max=5,
    save_path=None,
):
    if save_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        figures_dir = os.path.join(script_dir, "..", "figures")
        save_path = (
            os.path.join(figures_dir, "ideal_states_visualization.png")
            if os.path.isdir(figures_dir)
            else "ideal_states_visualization.png"
        )

    state_label = r"$|+_L\rangle$"

    # Publication-ready LaTeX typography (Computer Modern serif, no bold)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 10.0,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
    })

    # Grid indices
    n_idx = np.arange(-n_max, n_max + 1)
    k_idx = np.arange(-n_max, n_max + 1)

    

    # Ideal comb weights (constant infinite-comb amplitudes -> no envelope)
    freq_weights = np.array([abs(alpha) for n in n_idx])
    time_weights = np.array([abs(alpha + ((-1) ** np.abs(k)) * beta) / np.sqrt(2.0) for k in k_idx])
    #cancles out if a=b

    # Normalize peak arrow height to 1 for visual clarity
    if np.max(freq_weights) > 0:
        freq_weights = freq_weights / np.max(freq_weights)
    if np.max(time_weights) > 0:
        time_weights = time_weights / np.max(time_weights)
    print(f"Frequency weights: {freq_weights}")    
    print(f"Time weights: {time_weights}")
    fig, (ax_f, ax_t) = plt.subplots(1, 2, figsize=(9.5, 3.4), dpi=300)

    # --- Frequency Domain ---
    for n in n_idx:
        ax_f.axvline(n, color="lightgray", ls=":", lw=0.7, alpha=0.5)
    plot_dirac_comb(ax_f, n_idx, freq_weights, color="#1f77b4", label=rf"Ideal {state_label}")
    ax_f.set_xlim(-(n_max + 0.7), n_max + 0.7)
    ax_f.set_ylim(-0.08, 1.25)
    ax_f.set_xticks(n_idx)
    ax_f.set_yticks([0, 1])
    ax_f.set_xlabel(r"Frequency $\omega / \Omega$")
    ax_f.set_ylabel(r"Amplitude $|\tilde{\psi}_{\mathrm{ideal}}(\omega)|$")
    ax_f.grid(True, axis="y", alpha=0.25)
    ax_f.legend(loc="upper right", framealpha=0.9)

    # --- Time Domain ---
    for k in k_idx:
        ax_t.axvline(k, color="lightgray", ls=":", lw=0.7, alpha=0.5)
    plot_dirac_comb(ax_t, k_idx, time_weights, color="#d62728", label=rf"Ideal {state_label}")
    ax_t.set_xlim(-(n_max + 0.7), n_max + 0.7)
    ax_t.set_ylim(-0.08, 1.25)
    ax_t.set_xticks(k_idx)
    ax_t.set_yticks([0, 1])
    ax_t.set_xlabel(r"Arrival time $t / T$")
    ax_t.set_ylabel(r"Amplitude $|\psi_{\mathrm{ideal}}(t)|$")
    ax_t.grid(True, axis="y", alpha=0.25)
    ax_t.legend(loc="upper right", framealpha=0.9)

    if os.path.dirname(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    pdf_path = save_path.replace(".png", ".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ideal GKP plot to:\n  - {os.path.abspath(save_path)}\n  - {os.path.abspath(pdf_path)}")


if __name__ == "__main__":
    generate_tf_gkp_plots(alpha=1.0 / np.sqrt(2), beta=1.0 / np.sqrt(2))
