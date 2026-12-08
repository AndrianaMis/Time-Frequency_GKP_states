"""
Optical Fiber Noise Channel Schematic (Python / Matplotlib)
=========================================================
Visualizes the open-system noise channel E(rho) using the fiber spool icon:
    Clean Input (rho_1)  --->  [ Fiber Coil: E(rho) ]  --->  Noisy Output (rho_noisy)

Reads parameters from qec_params.yaml and saves both PNG and PDF to TFstates/figures/.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from plot_qec_stages import load_config, spectral_intensity, get_env


def plot_noise_channel(
    config_file="qec_params.yaml",
    fiber_img_path=None,
    save_path=None,
):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    figures_dir = os.path.join(script_dir, "..", "figures")

    if fiber_img_path is None:
        fiber_img_path = os.path.join(figures_dir, "fiber_coil.png")
    if save_path is None:
        save_path = (
            os.path.join(figures_dir, "noise_channel_schematic.png")
            if os.path.isdir(figures_dir)
            else "noise_channel_schematic.png"
        )

    cfg = load_config(config_file)
    noise_cfg = cfg.get("optical_channel_noise", {})
    clean_cfg = cfg.get("clean_state", {})

    '''WHAT I NEED FOR FREQ'''
    Omega = 2.0 * np.pi
    sigma_0 = clean_cfg.get("sigma_0", 0.4)#πλατοσ στην συχνοτητα
    kappa = clean_cfg.get("kappa", 20.0) #ενωελοπε στην συχνοττα
    sigma_w_noise = noise_cfg.get("sigma_w_noise", 1.5) 
    # Broadened spectral width from Gaussian convolution: sqrt(sigma_0^2 + 2*sigma_w^2)
    sigma_new = np.sqrt(sigma_0**2 + 2.0 * sigma_w_noise**2)

    '''What i need for time'''
    T=np.pi / Omega
    sigma_t_noise = noise_cfg.get("sigma_t_noise", 0.1) #poso kqnei broqdening
    sigma_t0=1/kappa #πλατοσ στον χρονο
    T_env=1/sigma_0 #ενβελοπε στον χρονο 
    sigma_new_t=np.sqrt(sigma_t0**2 + 2.0 * sigma_t_noise**2)



    plot_cfg = cfg.get("plotting", {})
    w_factor = plot_cfg.get("w_range_factor", 6.8)
    t_factor = plot_cfg.get("t_range_factor", 1.6 * (T_env / T)) 
    res_1d = plot_cfg.get("resolution_1d", 1500)

    n_freq = int(np.ceil(2.2 * kappa / Omega))
    n_time = int(np.ceil(2.5 * T_env / T)) 
    n_teeth = max(n_freq, n_time) 

    w_pts = np.linspace(-w_factor * Omega, w_factor * Omega, res_1d)
    t_pts = np.linspace(-t_factor * T, t_factor * T, res_1d)


    I_clean = spectral_intensity(w_pts, Omega, 0.0, kappa, sigma_0, n_teeth)
    I_noisy = spectral_intensity(w_pts, Omega, 0.0, kappa, sigma_new, n_teeth)
    env_f = get_env(w_pts, kappa)


    I_cleant=spectral_intensity(t_pts, T, 0, T_env, sigma_t0, n_teeth)
    I_noisyt=spectral_intensity(t_pts, T, 0, T_env, sigma_new_t, n_teeth)
    env_t=get_env(t_pts, T_env)

    # Publication-ready LaTeX typography (Computer Modern serif, no bold)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
    })

    # fig, (ax_in, ax_mid, ax_out) = plt.subplots(
    #     1, 3,
    #     figsize=(11.5, 3.6),
    #     dpi=300,
    #     gridspec_kw={"width_ratios": [1.25, 0.95, 1.25], "wspace": 0.12},
    # )
    fig = plt.figure(figsize=(12, 5.5), dpi=300)
    gs = fig.add_gridspec(4, 3, width_ratios=[1.25, 0.9, 1.25], wspace=0.14, hspace=0.95)
    ax_in    = fig.add_subplot(gs[0:2, 0])
    ax_in_t  = fig.add_subplot(gs[2:4, 0])
    ax_mid   = fig.add_subplot(gs[1:3, 1])  # centered middle half
    ax_out   = fig.add_subplot(gs[0:2, 2])
    ax_out_t = fig.add_subplot(gs[2:4, 2])

    # --- 1. Left Panel: Clean Input ---
    ax_in.plot(w_pts / Omega, I_clean, color="#1f77b4", lw=1.6, label=r"Clean ($\sigma_0$)")
    ax_in.plot(w_pts / Omega, env_f, color="darkorange", ls=":", lw=1.3, label=r"Envelope $\kappa$")
    ax_in.set_xlim(-w_factor, w_factor)
    ax_in.set_ylim(-0.05, 1.15)
    ax_in.set_xlabel(r"Frequency detuning $\omega / \Omega$")
    ax_in.set_ylabel(r"Intensity $|\tilde{\psi}(\omega)|^2$")
    ax_in.set_title(r"Clean input $\hat{\rho}_1 = |\psi_d\rangle\langle\psi_d|$", pad=6)
    ax_in.grid(True, alpha=0.25)
    ax_in.legend(loc="upper right", framealpha=0.9)


    ax_in_t.plot(t_pts / T, I_cleant, color="#1f77b4", lw=1.6, label=r"Clean ($\sigma_{t,0}$)")
    ax_in_t.plot(t_pts / T, env_t, color="darkorange", ls=":", lw=1.3, label=r"Envelope $T_{\mathrm{env}}$")
    ax_in_t.set_xlim(-t_factor, t_factor)
    ax_in_t.set_ylim(-0.05, 1.15)
    ax_in_t.set_xlabel(r"Arrival time $t / T$")
    ax_in_t.set_ylabel(r"Intensity $|\psi(t)|^2$")
    ax_in_t.grid(True, alpha=0.25)
    ax_in_t.legend(loc="upper right", framealpha=0.9)

    # --- 2. Middle Panel: Fiber Coil PNG + Channel Operator ---
    fiber_img = mpimg.imread(fiber_img_path)
    h, w = fiber_img.shape[:2]
    ax_mid.imshow(fiber_img, alpha=0.88)
    ax_mid.set_xlim(-0.35 * w, 1.35 * w)
    ax_mid.set_ylim(1.45 * h, -0.45 * h)
    ax_mid.axis("off")

    # Arrows aligned with the horizontal fiber stubs at the vertical center (y = 0.5)
    ax_mid.annotate(
        "", xy=(0.18, 0.50), xytext=(-0.02, 0.50),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#222222"),
    )
    ax_mid.annotate(
        "", xy=(1.02, 0.50), xytext=(0.82, 0.50),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#222222"),
    )

    ax_mid.text(
        0.5, 0.96,
        r"Optical fiber channel $\mathcal{E}(\hat{\rho})$",
        ha="center", va="top", transform=ax_mid.transAxes, fontsize=10.0,
    )
    ax_mid.text(
        0.5, 0.24,
        r"$p(\tau,\mu) = G(\tau;\sigma_t^2)\,G(\mu;\sigma_\omega^2)$" + "\n"
        + r"$\sigma_{\mathrm{new}} = \sqrt{\sigma_0^2 + 2\sigma_\omega^2},\;\; \sigma_{\mathrm{new},t} = \sqrt{\sigma_{t,0}^2 + 2\sigma_t^2}$" + "\n"
        + r"Dephasing: $e^{-\frac{1}{2}\sigma_t^2(n-m)^2\Omega^2}$",
        ha="center", va="top", transform=ax_mid.transAxes, fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.95),
    )

    # --- 3. Right Panel: Noisy Output (symmetric right-side y-axis) ---
   # ax_out.plot(w_pts / Omega, I_clean, color="gray", ls="--", lw=1.1, alpha=0.65, label=r"Input ($\sigma_0$)")
    ax_out.plot(w_pts / Omega, I_noisy, color="#d62728", lw=1.6, label=r"Noisy ($\sigma_{\mathrm{new}}$)")
    ax_out.plot(w_pts / Omega, env_f, color="darkorange", ls=":", lw=1.3, label=r"Envelope $\kappa$")
    ax_out.set_xlim(-w_factor, w_factor)
    ax_out.set_ylim(-0.05, 1.15)
    ax_out.yaxis.tick_right()
    ax_out.yaxis.set_label_position("right")
    ax_out.set_xlabel(r"Frequency detuning $\omega / \Omega$")
    ax_out.set_ylabel(r"Intensity $\langle\omega|\hat{\rho}^{\mathrm{noisy}}|\omega\rangle$")
    ax_out.set_title(r"Noisy output $\hat{\rho}^{\mathrm{noisy}}$", pad=6)
    ax_out.grid(True, alpha=0.25)
    ax_out.legend(loc="upper right", framealpha=0.9)


    ax_out_t.plot(t_pts / T, I_noisyt, color="#d62728", lw=1.6, label=r"Noisy ($\sigma_{\mathrm{new},t}$)")
    ax_out_t.plot(t_pts / T, env_t, color="darkorange", ls=":", lw=1.3, label=r"Envelope $T_{\mathrm{env}}$")
    ax_out_t.set_xlim(-t_factor, t_factor)
    ax_out_t.set_ylim(-0.05, 1.15)
    ax_out_t.yaxis.tick_right()
    ax_out_t.yaxis.set_label_position("right")
    ax_out_t.set_xlabel(r"Arrival time $t / T$")
    ax_out_t.set_ylabel(r"Intensity $\langle t|\hat{\rho}^{\mathrm{noisy}}|t\rangle$")
    ax_out_t.grid(True, alpha=0.25)
    ax_out_t.legend(loc="upper right", framealpha=0.9)


    if os.path.dirname(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    pdf_path = save_path.replace(".png", ".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved noise channel figure to:\n  - {os.path.abspath(save_path)}\n  - {os.path.abspath(pdf_path)}")


if __name__ == "__main__":
    plot_noise_channel()
