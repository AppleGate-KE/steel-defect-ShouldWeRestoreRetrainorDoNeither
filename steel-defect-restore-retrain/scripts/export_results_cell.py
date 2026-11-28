# ---- Cell 8: EXPORT -- text report of every table, publication-quality figures (PNG 600 dpi + PDF + SVG), one zip ----
# Works from the files already saved in /kaggle/working, so it also runs after a kernel restart. Safe to re-run.
import shutil, zipfile, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

WORK = Path("/kaggle/working"); FIG = WORK / "figures"; FIG.mkdir(exist_ok=True)
ORDER = ["noise_s8", "noise_s16", "noise_s32", "illum_a095", "shadow", "gain_0.3", "comb_shadow_s8", "comb_gain03_s4"]
LABEL = {"noise_s8": "σ = 8", "noise_s16": "σ = 16", "noise_s32": "σ = 32", "illum_a095": "smooth\nfield", "shadow": "hard\nshadow",
         "gain_0.3": "gain 0.3", "comb_shadow_s8": "shadow\n+ σ=8", "comb_gain03_s4": "gain 0.3\n+ σ=4"}
MLABEL = {"identity": "unrestored", "gauss": "Gaussian", "bilateral": "bilateral", "nlm": "NLM", "lms": "LMS/NLMS", "norm": "auto-contrast",
          "flatfield": "flat-field", "homomorphic": "homomorphic", "clahe": "CLAHE", "enh_only": "enhance only", "nlm_only": "NLM only",
          "den-enh": "denoise→enhance", "enh-den": "enhance→denoise"}

def rd(name, **kw):
    f = WORK / name
    return pd.read_csv(f, **kw) if f.exists() else None

# ------------------------------------------------------------------ 1. text report ------------------------------------------------------------------
T04b, P1, P2, P3 = rd("restoration_on_clean_strength.csv"), rd("table_P1.csv"), rd("table_P2.csv"), rd("table_P3_vs_P2.csv")
HT, FA = rd("table_harm_check.csv"), rd("fidelity_vs_accuracy.csv")
SH, PC = rd("predicted_class_share.csv", index_col=0), rd("per_class_recall.csv", index_col=0)
n_clean, n_p3 = len(list((WORK / "cls").glob("clean_f*_s*.npz"))), len(list((WORK / "cls").glob("p3_*_f*_s*.npz")))

# 04b verification line (re-run only if the 04b functions are still in this session)
ver = "Notebook 04b verification: not re-run here (04b functions are not in this session) -- copy the printed line from 04b Cell 3."
if all(k in globals() for k in ("build", "PARAMS")):
    try:
        bad = []
        for cond, d in PARAMS.items():
            dm = np.load(WORK / "final" / f"{cond}.npy", mmap_mode="r")
            for method in d:
                if method == "identity": continue
                ref = np.load(WORK / "restored" / f"{cond}__{method.replace('>', '-')}.npy", mmap_mode="r"); fn = build(cond, method)
                diff = max(int(np.abs(fn(np.asarray(dm[i])).astype(int) - ref[i].astype(int)).max()) for i in range(25))
                if diff > 1: bad.append((cond, method, diff))
        ver = "verification passed: every rebuilt method reproduces its restored/ array (checked on the first 25 images)" if not bad else f"VERIFICATION FAILED: {bad}"
    except Exception as e:
        ver = f"verification could not be re-run here: {e!r}"

# correlation lines (recomputed from the saved tables)
def rho(a, b):
    r, p = spearmanr(a, b); return f"rho={r:+.2f} (p={p:.3f})"
corr = []
if FA is not None:
    groups = [("all methods", FA), ("excl. gain_0.3 (aligned metrics are blind to global gain)", FA[FA.cond != "gain_0.3"])]
    groups += [(f, FA[FA.family == f]) for f in FA.family.unique() if (FA.family == f).sum() >= 4]
    for name, sub in groups:
        corr.append(f"{name:58s} n={len(sub):2d} | dPSNR vs dAcc: {rho(sub.dPSNR, sub.dAcc)} | dSSIM vs dAcc: {rho(sub.dSSIM, sub.dAcc)}")
    if HT is not None:
        J2 = FA.assign(m2=FA.method.str.replace(">", "-")).merge(HT.rename(columns={"method": "m2", "condition": "cond"})[["cond", "m2", "cost_of_transform_pp"]], on=["cond", "m2"])
        corr.append(f"cost of the transform on CLEAN images vs accuracy gain (n={len(J2)}): {rho(J2.cost_of_transform_pp, J2.dAcc)}   [strongly negative = the transform itself explains the harm]")
try:                                           # image level: per-image PSNR gain vs per-image correctness gain
    idx = pd.read_csv(WORK / "index.csv"); y = idx.y.values.astype(int); rows = []
    for f in sorted((WORK / "cls").glob("clean_f*_s*.npz")):
        z = np.load(f); te = z["te"]
        for k in z.files:
            if k.startswith("pred__"): rows.append(pd.DataFrame(dict(test=k[6:], img=te, ok=(z[k].astype(int) == y[te]).astype(float))))
    IMGc = pd.concat(rows).groupby(["test", "img"]).ok.mean().rename("ok").reset_index()
    PI = pd.read_csv(WORK / "pixel_metrics_per_image.csv"); PI["test"] = PI.cond + "__" + PI.method.str.replace(">", "-")
    PI = PI.merge(IMGc, on=["test", "img"]); b0 = PI[PI.method == "identity"][["cond", "img", "PSNR", "ok"]].rename(columns={"PSNR": "PSNR0", "ok": "ok0"})
    PI = PI[PI.method != "identity"].merge(b0, on=["cond", "img"])
    r, p = spearmanr(PI.PSNR - PI.PSNR0, PI.ok - PI.ok0)
    corr.append(f"image level (pooled, n={len(PI)}): rho(dPSNR, d correctness) = {r:+.3f} (p={p:.2g}; optimistic, the same images repeat across methods)")
except Exception as e:
    corr.append(f"image-level correlation skipped: {e!r}")

L = [f"RESULTS REPORT  |  generated {time.strftime('%Y-%m-%d %H:%M')}  |  clean-trained models: {n_clean}  |  P3 models: {n_p3}"]
def section(title, body):
    L.extend(["", "=" * 110, title, "=" * 110, body])
def tab(df, index=False, nd=2):
    return "(not found: run the notebook cell that creates it)" if df is None else df.round(nd).to_string(index=index)
section("NOTEBOOK 04b: VERIFICATION", ver)
section("NOTEBOOK 04b: how strongly each tuned restoration alters an already-clean image (PSNR vs clean; lower = stronger change)", tab(T04b))
section("P1: clean-trained model on degraded images", tab(P1, nd=4))
section("P2: clean-trained model, restoration at test time (delta in pp vs the unrestored degraded images; Holm-adjusted within each condition)", tab(P2.drop(columns="p") if P2 is not None else None, nd=4))
section("P3 (retrain on degraded) versus the best P2 restoration", tab(P3, nd=3))
section("HARM CHECK: accuracy of the clean-trained model on CLEAN images after each tuned restoration", tab(HT, nd=1))
section("SHARE OF IMAGES PREDICTED AS EACH CLASS (%), every test set (a sink class takes far more than 16.7%)", tab(SH, index=True, nd=1))
section("PER-CLASS RECALL (%), every test set", tab(PC, index=True, nd=1))
section("RQ2: does pixel fidelity predict classification recovery? (Spearman)", "\n".join(corr) if corr else "(fidelity_vs_accuracy.csv not found)")
(WORK / "results_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("saved", WORK / "results_report.txt", f"({len(L)} lines)")

# ------------------------------------------------------------------ 2. figures (IEEE column widths, vector + 600 dpi) ------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path"})
SURF, GRID, AXIS, INK, INK2, MUTED = "#fcfcfb", "#e1e0d9", "#c3c2b7", "#0b0b0b", "#52514e", "#898781"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]               # validated categorical slots 1-4, fixed order
FAMS = {"Noise": ["noise_s8", "noise_s16", "noise_s32"], "Illumination / exposure": ["illum_a095", "shadow", "gain_0.3"], "Combined": ["comb_shadow_s8", "comb_gain03_s4"]}
METH = {"Noise": ["gauss", "bilateral", "nlm", "lms"], "Illumination / exposure": ["norm", "flatfield", "homomorphic", "clahe"], "Combined": ["enh_only", "nlm_only", "den-enh", "enh-den"]}

def style(ax, xgrid=False):
    ax.set_facecolor(SURF)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, width=0.6, length=2.5); ax.grid(axis="y", color=GRID, lw=0.5)
    if xgrid: ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)

def save(fig, name):
    for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("svg", {})):
        fig.savefig(FIG / f"{name}.{ext}", facecolor=SURF, bbox_inches="tight", pad_inches=0.03, **kw)
    shutil.copy(FIG / f"{name}.png", WORK / f"{name}.png")          # the root-level PNG is now the 600 dpi version
    plt.show(); plt.close(fig)
    print("saved", name, "-> figures/ (PNG 600 dpi, PDF, SVG)")

if P2 is not None:
    P2i = P2.set_index(["condition", "method"])
    acc_of = lambda c, m: P2i.acc.get((c, m), np.nan); sd_of = lambda c, m: P2i.acc_sd.get((c, m), np.nan)
    P3i = P3.set_index("condition") if P3 is not None else None

    # Figure A: P2 accuracy, double-column width
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.2), gridspec_kw=dict(width_ratios=[3, 3, 2.4])); fig.patch.set_facecolor(SURF)
    for ax, (fam, cl) in zip(axes, FAMS.items()):
        style(ax); tests = ["(unrestored)"] + METH[fam]; cols = [MUTED] + SLOT[:len(METH[fam])]; w = 0.8 / len(tests)
        for j, (m, c) in enumerate(zip(tests, cols)):
            ax.bar(np.arange(len(cl)) + (j - (len(tests) - 1) / 2) * w, [acc_of(cd, m) for cd in cl], width=w * 0.84, color=c,
                   yerr=[sd_of(cd, m) for cd in cl], error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.2), label="unrestored" if m == "(unrestored)" else MLABEL[m])
        if P3i is not None:
            ax.scatter(np.arange(len(cl)), [P3i.P3_retrained.get(cd, np.nan) for cd in cl], marker="D", s=16, color=INK, edgecolor=SURF, linewidth=0.7, zorder=5, label="retrained (P3)")
        ax.set_xticks(np.arange(len(cl))); ax.set_xticklabels([LABEL[c] for c in cl]); ax.set_ylim(0, 104)
        ax.set_title(fam, loc="left", color=INK); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, handlelength=0.9, columnspacing=0.6, handletextpad=0.4, fontsize=6, labelcolor=INK2)
    axes[0].set_ylabel("test accuracy (%)", color=INK2)
    plt.tight_layout(w_pad=1.2); save(fig, "fig_P2_accuracy")

if FA is not None and len(FA):
    # Figure B: fidelity gain vs accuracy gain, single-column width (gain-0.3 points hollow: aligned PSNR cannot see a global gain)
    FAMNAME = {"noise": "Noise", "illum": "Illumination / exposure", "comb": "Combined"}
    fig, ax = plt.subplots(figsize=(3.5, 3.0)); fig.patch.set_facecolor(SURF); style(ax, xgrid=True)
    for fam, col in zip(FAMNAME, SLOT[:3]):
        s = FA[FA.family == fam]; hol = (s.cond == "gain_0.3").values
        ax.scatter(s.dPSNR[~hol], s.dAcc[~hol], s=26, color=col, edgecolor=SURF, linewidth=0.8, label=FAMNAME[fam], zorder=3)
        ax.scatter(s.dPSNR[hol], s.dAcc[hol], s=26, facecolor="none", edgecolor=col, linewidth=1.1, zorder=3)
    ax.scatter([], [], s=26, facecolor="none", edgecolor=INK2, linewidth=1.1, label="gain 0.3 (aligned PSNR is blind to gain)")
    ax.axhline(0, color=AXIS, lw=0.8); ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("pixel-fidelity gain: aligned PSNR (dB)", color=INK2); ax.set_ylabel("accuracy gain vs unrestored (pp)", color=INK2)
    ax.legend(frameon=False, labelcolor=INK2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.3, columnspacing=1.0, fontsize=6)
    plt.tight_layout(); save(fig, "fig_fidelity_vs_accuracy")

    # Figure C: accuracy vs restoration latency for the noise conditions, double-column width
    nz = [c for c in FAMS["Noise"] if c in set(FA.cond)]
    if nz and P2 is not None:
        fig, axes = plt.subplots(1, len(nz), figsize=(7.16, 2.5), sharey=True); fig.patch.set_facecolor(SURF); axes = np.atleast_1d(axes)
        for ax, cd in zip(axes, nz):
            style(ax, xgrid=True); ax.set_xscale("log")
            for m, col in zip(METH["Noise"], SLOT):
                r = FA[(FA.cond == cd) & (FA.method == m)]
                if len(r): ax.scatter(r.ms_per_img, r.acc, s=30, color=col, edgecolor=SURF, linewidth=0.8, label=MLABEL[m], zorder=3)
            ax.axhline(acc_of(cd, "(unrestored)"), color=MUTED, lw=1.0, ls="--", label="unrestored")
            ax.set_title(LABEL[cd], loc="left", color=INK)
        axes[0].set_ylabel("accuracy (%)", color=INK2); axes[-1].legend(frameon=False, labelcolor=INK2, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.supxlabel("restoration time (ms / image, 1 CPU thread; log scale)", color=INK2, fontsize=7.5)
        plt.tight_layout(); save(fig, "fig_accuracy_vs_latency")

# Figure D: pixel-by-pixel difference maps (needs Notebook 04's session variables; skipped otherwise)
if all(k in globals() for k in ("BEST", "clean", "deg", "pix_metrics", "align", "df")):
    def diff_export(cond, methods, i, name):
        n = len(methods) + 1
        fig, ax = plt.subplots(2, n, figsize=(7.16, 2.9), gridspec_kw=dict(wspace=0.04, hspace=0.34)); fig.patch.set_facecolor(SURF)
        ax[0, 0].imshow(clean[i], cmap="gray", vmin=0, vmax=255); ax[0, 0].set_title("clean", fontsize=6.5, color=INK)
        im = ax[1, 0].imshow(np.abs(deg[cond][i].astype(float) - clean[i]), cmap="magma", vmin=0, vmax=60); ax[1, 0].set_title("|degraded − clean|", fontsize=6, color=INK2)
        for c, m in enumerate(methods, start=1):
            r = BEST[cond][m]["fn"](deg[cond][i]); pm = pix_metrics(r, clean[i])
            ax[0, c].imshow(r, cmap="gray", vmin=0, vmax=255); ax[0, c].set_title(f"{MLABEL.get(m.replace('>', '-'), m)}\n{pm['PSNR']:.1f} dB · SSIM {pm['SSIM']:.2f}", fontsize=6, color=INK)
            ax[1, c].imshow(np.abs(align(r, clean[i]) - clean[i]), cmap="magma", vmin=0, vmax=60); ax[1, c].set_title("|aligned − clean|", fontsize=6, color=INK2)
        for a in ax.ravel(): a.axis("off")
        fig.subplots_adjust(left=0.01, right=0.93, top=0.86, bottom=0.04)
        cax = fig.add_axes([0.945, 0.06, 0.012, 0.36]); cb = fig.colorbar(im, cax=cax); cb.set_label("abs. error (gray levels)", fontsize=6, color=INK2); cb.ax.tick_params(labelsize=6, colors=INK2)
        save(fig, name)
    pick = lambda cls: df.index[df.label == cls][3]
    diff_export("noise_s16", ["identity", "gauss", "bilateral", "nlm", "lms"], pick("In"), "fig_diff_noise_s16")
    diff_export("shadow", ["identity", "norm", "flatfield", "homomorphic", "clahe"], pick("Sc"), "fig_diff_shadow")
    diff_export("comb_gain03_s4", ["identity", "nlm_only", "enh_only", "den>enh", "enh>den"], pick("In"), "fig_diff_comb_gain03_s4")
else:
    print("difference-map figures skipped (Notebook 04's variables are not in this session); the earlier diff_*.png files are still in /kaggle/working")

# ------------------------------------------------------------------ 3. one zip with everything small (weights and image arrays excluded) ------------------------------------------------------------------
keep = ["results_report.txt", "table_P1.csv", "table_P2.csv", "table_P3_vs_P2.csv", "table_harm_check.csv", "per_class_recall.csv", "predicted_class_share.csv",
        "fidelity_vs_accuracy.csv", "pixel_metrics.csv", "pixel_metrics_per_image.csv", "restoration_params.json", "restoration_on_clean_strength.csv", "lms_kernels.npz",
        "degradation_verification.csv", "pilot_summary.csv", "illum_stress_P1.csv"] + [p.name for p in WORK.glob("diff_*.png")]
with zipfile.ZipFile(WORK / "results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for nme in keep:
        if (WORK / nme).exists(): z.write(WORK / nme, nme)
    for f in sorted(FIG.glob("*")): z.write(f, f"figures/{f.name}")
    for f in sorted((WORK / "cls").glob("*.npz")): z.write(f, f"cls/{f.name}")          # per-image predictions: enough to redo every analysis
z_mb = (WORK / "results_bundle.zip").stat().st_size / 1e6
print(f"\nsaved results_bundle.zip ({z_mb:.1f} MB). Download it from the notebook's Output panel (/kaggle/working).")
print("figures:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))
