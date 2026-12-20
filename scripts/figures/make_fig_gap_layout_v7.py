# ---- release note -------------------------------------------------------------------
# Inputs: derived CSVs under results/ (paths below are relative to the repository root), and for some
# figures the run folders on Drive: set AUDIT_BASE to the Drive folder that contains runs/.
# Output folder: set FIG_OUT (default: the current folder). See docs/FIGURES.md.
# ---------------------------------------------------------------------------------------
"""Figure 2 (v7): the model gap depends on the protocol, and the MedGemma-specific layout gain appears only on the
test sets MedGemma was trained on. Replaces fig_protocol_v6 and fig_layout_exposure_v6 (same numbers, one row per dataset).
Numbers (unchanged from the v6 scripts): Table 2 (first-token gaps, both layouts), results_log 2.1/2.2 (report's prompt:
SLAKE closed questions, MedXpertQA step-by-step), pathvqa_report_lenient (500 items, Y/N accepted, post hoc), MedGemma
report (published), results_log A2 and section 9 (layout x model, image-clustered CI, cluster sign-flip)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_common import *
from decimal import Decimal, ROUND_HALF_UP
def f1(v):
    r = Decimal(str(v)).quantize(Decimal("0.1"), ROUND_HALF_UP)
    return "0.0" if r == 0 else ("+" if r > 0 else "−") + str(abs(r))

# panel a: MedGemma minus Gemma 3 by protocol: q first, image first, report's prompt (generated), published
GAP = {"VQA-RAD": (4.4, 16.3, None, None), "SLAKE": (7.6, 18.3, 26.0, 34.6),
       "PMC-VQA": (-2.35, -1.95, None, None), "OmniMedVQA": (12.0, 13.0, None, None),
       "PathVQA": (-0.2, 0.2, 11.8, None), "MedXpertQA": (1.75, 4.0, 1.75, 2.1)}
# panels b, c: MG gain, G3 gain, layout x model, lo, hi, detected
LAY = {"VQA-RAD": (12.35, 0.40, 11.95, 4.0, 20.0, True), "SLAKE": (10.70, 0.00, 10.70, 6.1, 15.5, True),
       "PMC-VQA": (5.85, 5.45, 0.40, -2.3, 3.1, False), "OmniMedVQA": (5.25, 4.25, 1.00, -4.3, 6.25, False),
       "PathVQA": (-2.77, -3.15, 0.39, -1.35, 2.18, False), "MedXpertQA": (0.55, -1.70, 2.25, 0.1, 4.35, False)}
DET = "#8a2462"                                   # "detected" colour, as in the DiD figure
GROUPS = [("In MedGemma's training data", ["VQA-RAD", "SLAKE"]), ("Partly in MedGemma's training data, or unknown", ["PMC-VQA", "OmniMedVQA"]),
          ("Not in MedGemma's training data", ["PathVQA", "MedXpertQA"])]
PROT = [("question first", "o", "white"), ("image first", "o", INK), ("report's prompt", "D", "#8c8c8c"), ("published", "s", "white")]

C = Canvas(432, 199)
AX0, AX1, AL, AH = 104, 196, -5, 37
BX0, BX1, BL, BH = 222, 300, -5, 15
CX0, CX1, CL, CH_ = 330, 404, -5, 22
xa = lambda v: AX0 + (v - AL) / (AH - AL) * (AX1 - AX0)
xb = lambda v: BX0 + (v - BL) / (BH - BL) * (BX1 - BX0)
xc = lambda v: CX0 + (v - CL) / (CH_ - CL) * (CX1 - CX0)
C.btitle(AX0 - 4, 10, "a)  Gap between the models")
C.text(AX0 - 4, 20, "MedGemma − Gemma 3 (points)", fontsize=FS - 0.3)
C.btitle(BX0 - 4, 10, "b)  Gain from image first")
e = C.order_icon(BX0 - 3, 14.5, "QI", sc=0.8); C.text(e + 2, 20, "→", fontsize=FS - 0.3); e = C.order_icon(e + 10, 14.5, "IQ", sc=0.8)
C.text(e + 3, 20, "(points)", fontsize=FS - 0.3)
C.btitle(CX0 - 4, 10, "c)  MedGemma-specific gain")
C.text(CX0 - 4, 20, "b) MedGemma − b) Gemma 3", fontsize=FS - 0.3)

y = 31; top = y
for gname, names in GROUPS:
    C.text(2, y + 3, gname, fontsize=FS - 0.3, color="#6b6b6b", style="italic")
    C.ax.plot([2, 428], [y + 5, y + 5], color="#d9d9d9", lw=0.5, zorder=0)
    y += 8
    for n in names:
        C.dataset_label(4, y, n, s=14)
        yc = y + 7
        # a: one dot per protocol on a thin range line
        vals = [v for v in GAP[n] if v is not None]
        C.ax.plot([xa(min(vals)), xa(max(vals))], [yc, yc], color="#bdbdbd", lw=1.6, zorder=1, solid_capstyle="round")
        for v, (lab, mk, fc) in zip(GAP[n], PROT):
            if v is None: continue
            C.ax.plot([xa(v)], [yc], marker=mk, ms=3.9 if mk != "D" else 3.4, color=fc, markeredgecolor=INK, mew=0.7, zorder=3)
        lo, hi = min(vals), max(vals)
        C.text(xa(hi) + 4, yc + 2, f"{f1(lo)} to {f1(hi)}" if len(vals) > 1 else f1(hi), fontsize=FS - 0.6, color="#4a4a4a")
        # b: two bars from zero
        mg, g3, it, clo, chi, det = LAY[n]
        for j, (v, col) in enumerate([(mg, MG), (g3, G3)]):
            yy = y + 1.8 + j * 5.8
            C.ax.add_patch(Rectangle((min(xb(0), xb(v)), yy), abs(xb(v) - xb(0)), 4.6, facecolor=col, edgecolor="none"))
            C.text(xb(v) + (2 if v >= 0 else -2), yy + 3.9, f1(v), ha="left" if v >= 0 else "right", fontsize=FS - 0.6)
        # c: estimate and CI
        C.ax.plot([xc(clo), xc(chi)], [yc, yc], color=DET if det else "#8a8984", lw=0.9)
        C.ax.plot([xc(it)], [yc], marker="o", ms=4.0, color=DET if det else "white", markeredgecolor=DET if det else "#8a8984", mew=0.9, zorder=4)
        C.text(xc(chi) + 3, yc + 2, f1(it) + ("" if det else " †"), fontsize=FS - 0.6)
        y += 17
    y += 1
bot = y
for f, x0, x1, ticks in [(xa, AX0, AX1, (0, 10, 20, 30)), (xb, BX0, BX1, (-5, 0, 5, 10, 15)), (xc, CX0, CX1, (0, 10, 20))]:
    C.ax.plot([f(0), f(0)], [top + 5, bot], color="#9a9a9a", lw=0.5, zorder=0)
    C.ax.plot([x0, x1], [bot, bot], color=EDGE, lw=0.45)
    for t in ticks:
        C.ax.plot([f(t), f(t)], [bot, bot + 2], color=EDGE, lw=0.45)
        C.text(f(t), bot + 8.5, (f"+{t}" if t > 0 else f"−{-t}") if t else "0", ha="center", fontsize=FS - 0.6)
# legends under each panel
ly = bot + 19
x = AX0 - 4
for lab, mk, fc in PROT:
    C.ax.plot([x + 2], [ly - 2], marker=mk, ms=3.9 if mk != "D" else 3.4, color=fc, markeredgecolor=INK, mew=0.7)
    t = C.text(x + 6, ly, lab, fontsize=FS - 0.6)
    x += 6 + len(lab) * 2.55 + 6
    if lab == "image first": x = AX0 - 4; ly += 8
ly = bot + 19
C.ax.add_patch(Rectangle((BX0, ly - 4.3), 8, 4.6, facecolor=MG, edgecolor="none")); C.text(BX0 + 11, ly, "MedGemma", fontsize=FS - 0.6)
C.ax.add_patch(Rectangle((BX0, ly + 3.7), 8, 4.6, facecolor=G3, edgecolor="none")); C.text(BX0 + 11, ly + 8, "Gemma 3", fontsize=FS - 0.6)
C.ax.plot([CX0 + 2], [ly - 2], marker="o", ms=4.0, color=DET, markeredgecolor=DET); C.text(CX0 + 7, ly, "detected", fontsize=FS - 0.6)
C.ax.plot([CX0 + 2], [ly + 6], marker="o", ms=4.0, color="white", markeredgecolor="#8a8984", mew=0.9); C.text(CX0 + 7, ly + 8, "not detected †", fontsize=FS - 0.6)
assert ly + 12 <= C.H, ly
C.save(os.environ.get("FIG_OUT", "."), "fig_gap_layout_v7")
print("saved; bottom", ly + 8, "of", C.H)
