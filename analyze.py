"""
analyze.py — Kydd Security Dilemma ABM
=======================================
Reads batchrun_results.csv and produces four figures, one per treatment
parameter, each showing trust_trap_rate vs n_expansionists.

Run with:
    python analyze.py

Output (saved in the same folder):
    fig1_contagion_alpha.png  — trust trap vs expansionists, lines = alpha levels
    fig2_epsilon_bar.png      — trust trap vs expansionists, lines = epsilon levels
    fig3_phi_scale.png        — trust trap vs expansionists, lines = phi_scale levels
    fig4_all_combined.png     — 2x2 grid of all three plus cooperation rate
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Load and average over seeds ───────────────────────────────────────────
df = pd.read_csv("batchrun_results.csv")

GROUP_COLS = ["n_expansionists", "contagion_alpha", "epsilon_bar", "phi_scale"]
averaged = (
    df
    .groupby(GROUP_COLS)
    .mean(numeric_only=True)
    .reset_index()
)

# ── Shared plot style ─────────────────────────────────────────────────────
COLORS = ["#1d6fa4", "#1a9850", "#d73027", "#e07b00", "#6a3d9a"]

def style_ax(ax, title, xlabel="Number of Expansionists", ylabel="Trust Trap Rate"):
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.7)


# ── Figure 1: Contagion alpha sweep ──────────────────────────────────────
# Fix epsilon and phi at their middle values, vary alpha
fig, ax = plt.subplots(figsize=(8, 5))
subset = averaged[
    (averaged.epsilon_bar == 0.25) &
    (averaged.phi_scale   == 0.5)
]
for i, (alpha, grp) in enumerate(subset.groupby("contagion_alpha")):
    ax.plot(grp["n_expansionists"], grp["trust_trap_rate"],
            label=f"α = {alpha}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "Trust Trap vs Expansionists — varying Contagion α\n"
             "(ε = 0.25, φ scale = 0.5)")
plt.tight_layout()
plt.savefig("fig1_contagion_alpha.png", dpi=150)
plt.close()
print("Saved fig1_contagion_alpha.png")


# ── Figure 2: Epsilon sweep ───────────────────────────────────────────────
# Fix alpha and phi at their middle values, vary epsilon
fig, ax = plt.subplots(figsize=(8, 5))
subset = averaged[
    (averaged.contagion_alpha == 0.2) &
    (averaged.phi_scale       == 0.5)
]
for i, (eps, grp) in enumerate(subset.groupby("epsilon_bar")):
    ax.plot(grp["n_expansionists"], grp["trust_trap_rate"],
            label=f"ε = {eps}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "Trust Trap vs Expansionists — varying Signal Error ε\n"
             "(α = 0.2, φ scale = 0.5)")
plt.tight_layout()
plt.savefig("fig2_epsilon_bar.png", dpi=150)
plt.close()
print("Saved fig2_epsilon_bar.png")


# ── Figure 3: Phi scale sweep ─────────────────────────────────────────────
# Fix alpha and epsilon at their middle values, vary phi
fig, ax = plt.subplots(figsize=(8, 5))
subset = averaged[
    (averaged.contagion_alpha == 0.2) &
    (averaged.epsilon_bar     == 0.25)
]
for i, (phi, grp) in enumerate(subset.groupby("phi_scale")):
    ax.plot(grp["n_expansionists"], grp["trust_trap_rate"],
            label=f"φ scale = {phi}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "Trust Trap vs Expansionists — varying Offense Advantage φ\n"
             "(α = 0.2, ε = 0.25)")
plt.tight_layout()
plt.savefig("fig3_phi_scale.png", dpi=150)
plt.close()
print("Saved fig3_phi_scale.png")


# ── Figure 4: 2x2 combined summary ───────────────────────────────────────
fig = plt.figure(figsize=(13, 9))
fig.suptitle("Kydd Security Dilemma ABM — Batch Run Results",
             fontsize=13, fontweight="bold")
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

# Panel A — alpha sweep (trust trap)
ax = fig.add_subplot(gs[0, 0])
subset = averaged[(averaged.epsilon_bar == 0.25) & (averaged.phi_scale == 0.5)]
for i, (alpha, grp) in enumerate(subset.groupby("contagion_alpha")):
    ax.plot(grp["n_expansionists"], grp["trust_trap_rate"],
            label=f"α={alpha}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "A · Contagion α  (ε=0.25, φ=0.5)")

# Panel B — epsilon sweep (trust trap)
ax = fig.add_subplot(gs[0, 1])
subset = averaged[(averaged.contagion_alpha == 0.2) & (averaged.phi_scale == 0.5)]
for i, (eps, grp) in enumerate(subset.groupby("epsilon_bar")):
    ax.plot(grp["n_expansionists"], grp["trust_trap_rate"],
            label=f"ε={eps}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "B · Signal Error ε  (α=0.2, φ=0.5)")

# Panel C — phi sweep (trust trap)
ax = fig.add_subplot(gs[1, 0])
subset = averaged[(averaged.contagion_alpha == 0.2) & (averaged.epsilon_bar == 0.25)]
for i, (phi, grp) in enumerate(subset.groupby("phi_scale")):
    ax.plot(grp["n_expansionists"], grp["trust_trap_rate"],
            label=f"φ={phi}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "C · Offense Advantage φ  (α=0.2, ε=0.25)")

# Panel D — alpha sweep (cooperation rate)
ax = fig.add_subplot(gs[1, 1])
subset = averaged[(averaged.epsilon_bar == 0.25) & (averaged.phi_scale == 0.5)]
for i, (alpha, grp) in enumerate(subset.groupby("contagion_alpha")):
    ax.plot(grp["n_expansionists"], grp["delta_t"],
            label=f"α={alpha}", lw=2, color=COLORS[i % len(COLORS)])
style_ax(ax, "D · S Cooperation Rate δ  (ε=0.25, φ=0.5)",
         ylabel="S Cooperation Rate")

plt.savefig("fig4_all_combined.png", dpi=150)
plt.close()
print("Saved fig4_all_combined.png")

print("\nDone. Open the .png files in your Attempt 2 folder.")
