"""
Time-Frequency GKP Quantum Error Correction (CV-QEC) Dynamic Animation
=====================================================================
YAML Config-Driven Version:
Reads physical and simulation parameters from `qec_params.yaml`.

Models the ensemble-averaged open-system evolution (centered at t=0, omega=0):
  1. Clean Physical TF-GKP State: sigma_0, sigma_t0 = 1/kappa, tau_env = 1/sigma_0
  2. Incoherent Noise Channel E(rho):
       - Spectral broadening: sigma_new = sqrt(sigma_0^2 + 2*sigma_w^2)
       - Temporal broadening: sigma_t_new = sqrt(sigma_t0^2 + 2*sigma_t^2)
       - Off-diagonal dephasing: exp(-0.5 * sigma_t_eff^2 * (n-m)^2 * Omega^2)
       - Zero net mean shift (zero-mean Gaussian p(tau, mu))
  3. Round 1 (Frequency Correction):
       - Re-narrowed teeth: 1/sigma_eff^2 = 1/sigma_0^2 + 1/sigma_a^2 (< sigma_0)
       - Expanded time envelope: tau_env_r1 = 1/sigma_eff
       - Timing-jitter dephasing still present
  4. Round 2 (Time Correction):
       - Re-narrowed pulses: 1/sigma_t_eff^2 = 1/sigma_t0^2 + 1/sigma_a_t^2 (< sigma_t0)
       - Purity and Wigner negativity restored

Note: This animation is an illustrative stage-to-stage visualization;
physically, Rounds 1 and 2 are discrete projective steps.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from plot_qec_stages import load_config


def create_qec_animation(config_file="qec_params.yaml", output_gif=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    figures_dir = os.path.join(script_dir, "..", "figures")
    if output_gif is None:
        output_gif = (
            os.path.join(figures_dir, "qec_process_animation_exact_wigner.gif")
            if os.path.isdir(figures_dir)
            else "qec_process_animation_exact_wigner.gif"
        )

    cfg = load_config(config_file)
    print(f"Loaded parameters from: {config_file}")

    Omega = 2.0 * np.pi
    T = np.pi / Omega

    # Clean state parameters
    clean_cfg = cfg.get("clean_state", {})
    sigma_0 = clean_cfg.get("sigma_0", 0.4)
    kappa = clean_cfg.get("kappa", 20.0)
    sigma_t0 = 1.0 / kappa
    T_env0 = 1.0 / sigma_0

    # Channel noise parameters (zero-mean Gaussian ensemble -> broadening & dephasing)
    noise_cfg = cfg.get("optical_channel_noise", {})
    sigma_w_noise = noise_cfg.get("sigma_w_noise", 0.5)
    sigma_t_noise = noise_cfg.get("sigma_t_noise", 0.1)

    # Broadened widths from Gaussian convolution: sqrt(sigma^2 + 2*sigma_noise^2)
    sigma_w_max = np.sqrt(sigma_0**2 + 2.0 * sigma_w_noise**2)
    sigma_t_max = np.sqrt(sigma_t0**2 + 2.0 * sigma_t_noise**2)

    # Clean local ancilla parameters
    anc_cfg = cfg.get("ancilla_parameters", {})
    sigma_a_w = anc_cfg.get("sigma_a_w", 0.35)
    sigma_a_t = anc_cfg.get("sigma_a_t", 0.1)

    # Post-Round 1 & Round 2 re-narrowed widths
    sigma_w_final = np.sqrt((sigma_0**2 * sigma_a_w**2) / (sigma_0**2 + sigma_a_w**2))
    sigma_t_final = np.sqrt((sigma_t0**2 * sigma_a_t**2) / (sigma_t0**2 + sigma_a_t**2))
    T_env_final = 1.0 / sigma_w_final

    anim_cfg = cfg.get("animation", {})
    fps = anim_cfg.get("fps", 15)
    dpi = anim_cfg.get("dpi", 90)
    n_frames = anim_cfg.get("total_frames", 140)

    plot_cfg = cfg.get("plotting", {})
    n_freq = int(np.ceil(2.2 * kappa / Omega))
    n_time = int(np.ceil(2.5 * T_env0 / T))
    n_teeth = max(n_freq, n_time)
    print("teeth: ", n_teeth)

    w_factor = plot_cfg.get("w_range_factor", 2.2 * (kappa / Omega))
    t_factor = plot_cfg.get("t_range_factor", 1.6 * (T_env0 / T))

    w_pts = np.linspace(-w_factor * Omega, w_factor * Omega, 800)
    t_pts = np.linspace(-t_factor * T, t_factor * T, 800)

    res_wign = plot_cfg.get("wigner_resolution", 220)
    wigner_factor_t = plot_cfg.get("wigner_factor_t", plot_cfg.get("wigner_factor", 8.0))
    wigner_factor_w = plot_cfg.get("wigner_factor_w", plot_cfg.get("w_range_factor", 4.2))
    t_wign = np.linspace(-wigner_factor_t * T, wigner_factor_t * T, res_wign)
    w_wign = np.linspace(-wigner_factor_w * Omega, wigner_factor_w * Omega, res_wign)
    T_mesh, W_mesh = np.meshgrid(t_wign, w_wign)

    def get_frame_state(frame):
        def smooth(p):
            return 0.5 * (1.0 - np.cos(np.pi * np.clip(p, 0.0, 1.0)))

        # Ensemble-averaged channel is centered at (tau=0, mu=0)
        mu = 0.0
        tau = 0.0

        if frame <= 15:
            stage_name = "Stage 1: Clean Physical TF-GKP State"
            step_desc = r"Pure input: sharp teeth $\sigma_0$, short pulses $\sigma_{t,0}$, deep Wigner negativity ($\mathcal{P}=1$)"
            sig_w = sigma_0
            sig_t = sigma_t0
            T_env = T_env0
            active_color = "#1f77b4"

        elif frame <= 42:
            p = smooth((frame - 15) / 27.0)
            stage_name = "Incoherent Optical Fiber Channel $\\mathcal{E}(\\hat{\\rho})$"
            step_desc = f"Spectral & temporal broadening + jitter dephasing ({int(p*100)}%)"
            sig_w = sigma_0 + p * (sigma_w_max - sigma_0)
            sig_t = sigma_t0 + p * (sigma_t_max - sigma_t0)
            T_env = T_env0
            active_color = "#d62728"

        elif frame <= 55:
            stage_name = "Stage 2: Corrupted Mixed State"
            step_desc = r"Broadened widths ($\sigma_{\mathrm{new}}, \sigma_{t,\mathrm{new}}$), damped coherences ($\mathcal{P} < 1$)"
            sig_w = sigma_w_max
            sig_t = sigma_t_max
            T_env = T_env0
            active_color = "#d62728"

        elif frame <= 82:
            p = smooth((frame - 55) / 27.0)
            stage_name = "Round 1: Frequency Error Correction"
            step_desc = f"SUM gate + frequency ancilla filtering, teeth re-narrowing ({int(p*100)}%)"
            sig_w = sigma_w_max - p * (sigma_w_max - sigma_w_final)
            sig_t = sigma_t_max
            T_env = T_env0 + p * (T_env_final - T_env0)
            active_color = "#9467bd"

        elif frame <= 95:
            stage_name = "Stage 3: Post-Round 1 (Frequency Restored)"
            step_desc = r"$\sigma_{\mathrm{eff}} < \sigma_0$, envelope expanded ($\tau_{\mathrm{env}} = 1/\sigma_{\mathrm{eff}}$), time jitter awaits Round 2"
            sig_w = sigma_w_final
            sig_t = sigma_t_max
            T_env = T_env_final
            active_color = "#9467bd"

        elif frame <= 122:
            p = smooth((frame - 95) / 27.0)
            stage_name = "Round 2: Time Error Correction"
            step_desc = f"SUM gate + temporal ancilla filtering, pulses re-narrowing ({int(p*100)}%)"
            sig_w = sigma_w_final
            sig_t = sigma_t_max - p * (sigma_t_max - sigma_t_final)
            T_env = T_env_final
            active_color = "#2ca02c"

        else:
            stage_name = "Stage 4: Restored & Purified TF-GKP State"
            step_desc = r"Both widths below initial ($\sigma_{\mathrm{eff}} < \sigma_0$, $\sigma_{t,\mathrm{eff}} < \sigma_{t,0}$), Wigner negativity & $\mathcal{P}\to 1$ restored"
            sig_w = sigma_w_final
            sig_t = sigma_t_final
            T_env = T_env_final
            active_color = "#2ca02c"

        return {
            "stage_name": stage_name,
            "step_desc": step_desc,
            "mu": mu,
            "tau": tau,
            "sig_w": sig_w,
            "sig_t": sig_t,
            "T_env": T_env,
            "color": active_color,
        }

    # Publication-ready typography: LaTeX Computer Modern serif, normal weight
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 10.0,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
    })

    fig = plt.figure(figsize=(15, 5.2), dpi=dpi)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.2], wspace=0.28)

    ax_f = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_w = fig.add_subplot(gs[0, 2])
    fig.patch.set_facecolor("#ffffff")

    def compute_exact_wigner(T_mesh, W_mesh, tau, mu, sigma_w, sigma_t, T_env, kappa, Omega, n_teeth=6):
        """
        Closed-form chronocyclic Wigner function W(t, omega):

            W(t, w) = exp(-(t-tau)^2 / T_env^2)
                    * sum_{n,m} c_n c_m* exp(-((w - mu - (n+m)/2 * Omega)^2) / sigma_w^2)
                                        * exp(-0.5 * sigma_t^2 * (n-m)^2 * Omega^2)
                                        * exp(-i * (n-m)*Omega * (t - tau))
        """
        W = np.zeros_like(T_mesh, dtype=complex)
        teeth = range(-n_teeth, n_teeth + 1)
        t_rel = T_mesh - tau

        for n in teeth:
            for m in teeth:
                c_n = (1.0 / np.sqrt(2.0)) * np.exp(-((n * Omega)**2) / (2.0 * kappa**2))
                c_m = (1.0 / np.sqrt(2.0)) * np.exp(-((m * Omega)**2) / (2.0 * kappa**2))
                w_center = 0.5 * (n + m) * Omega + mu
                delta_w = (n - m) * Omega
                dephasing = np.exp(-0.5 * (sigma_t**2) * (delta_w**2))
                freq_peak = np.exp(-((W_mesh - w_center)**2) / (sigma_w**2))
                fringe = np.exp(-1j * delta_w * t_rel)
                W += c_n * np.conj(c_m) * dephasing * freq_peak * fringe

        env_t = np.exp(-(t_rel**2) / (T_env**2))
        return np.real(W) * env_t

    line_w, = ax_f.plot([], [], lw=2.0)
    line_env_w, = ax_f.plot([], [], ls=":", color="darkorange", lw=1.5, label=r"Envelope $\kappa$")
    ax_f.axvline(0, color="gray", ls="--", alpha=0.45)
    for n in range(-3, 4):
        ax_f.axvline(n, color="lightgray", ls=":", alpha=0.3)
    ax_f.set_xlim(-w_factor, w_factor)
    ax_f.set_ylim(-0.05, 1.15)
    ax_f.set_xlabel(r"Detuning frequency $\omega / \Omega$", fontsize=10.5)
    ax_f.set_ylabel(r"Intensity $|\tilde{\psi}(\omega)|^2$", fontsize=10.5)
    ax_f.set_title(r"Frequency Spectrum $|\tilde{\psi}(\omega)|^2$", fontsize=10.5)
    ax_f.grid(True, alpha=0.25)
    ax_f.legend(loc="upper right", framealpha=0.9, fontsize=9)

    line_t, = ax_t.plot([], [], lw=2.0)
    line_env_t, = ax_t.plot([], [], ls=":", color="darkorange", lw=1.5, label=r"Envelope $\tau_{\mathrm{env}}$")
    ax_t.axvline(0, color="gray", ls="--", alpha=0.45)
    for k in range(-3, 4):
        ax_t.axvline(k, color="lightgray", ls=":", alpha=0.3)
    ax_t.set_xlim(-t_factor, t_factor)
    ax_t.set_ylim(-0.05, 1.15)
    ax_t.set_xlabel(r"Arrival time $t / T$", fontsize=10.5)
    ax_t.set_ylabel(r"Intensity $|\psi(t)|^2$", fontsize=10.5)
    ax_t.set_title(r"Time Pulse Train $|\psi(t)|^2$", fontsize=10.5)
    ax_t.grid(True, alpha=0.25)
    ax_t.legend(loc="upper right", framealpha=0.9, fontsize=9)

    W_init = compute_exact_wigner(T_mesh, W_mesh, 0.0, 0.0, sigma_0, sigma_t0, T_env0, kappa, Omega, n_teeth=n_teeth)
    vmax0 = np.max(np.abs(W_init))
    extent = [-wigner_factor_t, wigner_factor_t, -wigner_factor_w, wigner_factor_w]
    im_wign = ax_w.imshow(
        W_init, extent=extent, origin="lower", cmap="RdBu_r",
        vmin=-vmax0, vmax=vmax0, interpolation="bilinear", aspect="auto",
    )

    ax_w.axhline(0, color="black", ls="--", lw=0.8, alpha=0.4)
    ax_w.axvline(0, color="black", ls="--", lw=0.8, alpha=0.4)
    for k in [-1, 1]:
        ax_w.axvline(k, color="gray", ls=":", lw=0.7, alpha=0.4)
        ax_w.axhline(k, color="gray", ls=":", lw=0.7, alpha=0.4)
    ax_w.set_xlim(-wigner_factor_t, wigner_factor_t)
    ax_w.set_ylim(-wigner_factor_w, wigner_factor_w)
    ax_w.set_xlabel(r"Arrival time $t / T$", fontsize=10.5)
    ax_w.set_ylabel(r"Detuning frequency $\omega / \Omega$", fontsize=10.5)
    ax_w.set_title(r"Wigner Function $W(t, \omega)$", fontsize=10.5)

    cbar = fig.colorbar(im_wign, ax=ax_w, fraction=0.046, pad=0.04)
    cbar.set_label(r"$W(t, \omega)$", fontsize=9.5)

    title_text = fig.suptitle("", fontsize=12, y=0.99)
    sub_text = fig.text(0.5, 0.92, "", ha="center", fontsize=10.0, fontstyle="italic", color="#333333")

    metrics_box = dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.9)
    badge_f = ax_f.text(0.04, 0.80, "", transform=ax_f.transAxes, fontsize=9.0, bbox=metrics_box)
    badge_t = ax_t.text(0.04, 0.80, "", transform=ax_t.transAxes, fontsize=9.0, bbox=metrics_box)

    def update(frame):
        st = get_frame_state(frame)

        I_w = np.zeros_like(w_pts)
        for n in range(-n_teeth, n_teeth + 1):
            center = n * Omega + st["mu"]
            env = np.exp(-(center**2) / (kappa**2))
            I_w += env * np.exp(-((w_pts - center)**2) / (st["sig_w"]**2))
        I_w /= np.max(I_w)

        line_w.set_data(w_pts / Omega, I_w)
        line_w.set_color(st["color"])
        env_f = np.exp(-(w_pts**2) / (kappa**2))
        line_env_w.set_data(w_pts / Omega, env_f)
        badge_f.set_text(
            r"$\sigma_\omega$: " + f"{st['sig_w']:.3f}\n"
            + r"$\kappa$: " + f"{kappa:.1f}"
        )

        I_t = np.zeros_like(t_pts)
        for k in range(-n_teeth, n_teeth + 1):
            center = k * T + st["tau"]
            env = np.exp(-(center**2) / (st["T_env"]**2))
            I_t += env * np.exp(-((t_pts - center)**2) / (st["sig_t"]**2))
        I_t /= np.max(I_t)

        line_t.set_data(t_pts / T, I_t)
        line_t.set_color(st["color"])
        env_t = np.exp(-(t_pts**2) / (st["T_env"]**2))
        line_env_t.set_data(t_pts / T, env_t)
        badge_t.set_text(
            r"$\sigma_t$: " + f"{st['sig_t']:.3f}\n"
            + r"$\tau_{\mathrm{env}}$: " + f"{st['T_env']:.2f}"
        )

        W = compute_exact_wigner(
            T_mesh, W_mesh, st["tau"], st["mu"],
            st["sig_w"], st["sig_t"], st["T_env"],
            kappa, Omega, n_teeth=n_teeth,
        )
        im_wign.set_data(W)

        title_text.set_text(st["stage_name"])
        title_text.set_color(st["color"])
        sub_text.set_text(st["step_desc"])

        return line_w, line_t, im_wign

    if os.path.dirname(output_gif):
        os.makedirs(os.path.dirname(output_gif), exist_ok=True)

    print(f"Generating {n_frames} frames of QEC animation from '{config_file}'...")
    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)

    print(f"Saving animation to {output_gif} via Pillow...")
    writer = animation.PillowWriter(fps=fps, metadata=dict(artist="Andriana Misailidi"))
    anim.save(output_gif, writer=writer)
    plt.close(fig)
    print(f"Animation saved successfully: {output_gif} ({os.path.getsize(output_gif) / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    create_qec_animation()
