"""Draw the model-consistent schematic used as 3Schematic.jpg/pdf.

The output is kept at 4:3 because the manuscript places this image in a
400 pt x 300 pt box. Labels are positioned away from arrows and state boxes
so that they remain readable after journal-size reduction.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("outputs") / "figures"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 7.5))
fig.subplots_adjust(left=0.025, right=0.985, bottom=0.03, top=0.98)
ax.set_xlim(0, 12)
ax.set_ylim(0, 9)
ax.axis("off")

boxes = {
    "P": (0.85, 1.55, 2.45, 1.45, "Phytoplankton\n$P(t)$", "#dfeff2"),
    "Z": (8.05, 1.55, 2.45, 1.45, "Zooplankton\n$Z(t)$", "#f7e7cf"),
    "F": (4.25, 5.45, 2.45, 1.45, "Fish\n$F(t)$", "#ece3f4"),
    "A": (8.85, 5.45, 2.45, 1.45, "Additional food\n$A$", "#eeeeef"),
}
for x, y, w, h, txt, fc in boxes.values():
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.035",
        facecolor=fc, edgecolor="0.32", linewidth=1.05,
    )
    ax.add_patch(patch)
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=15)

arrow_kw = dict(arrowstyle="-|>", mutation_scale=16, lw=1.45, color="#486775")

# Phytoplankton --> zooplankton.
ax.add_patch(FancyArrowPatch((3.34, 2.28), (8.00, 2.28), **arrow_kw))
ax.text(5.67, 2.82, r"Grazer gain: $b_2PZ/q(P)$", ha="center", fontsize=12.5)
ax.text(5.67, 1.67, r"Prey loss: $b_1PZ/q(P)$", ha="center", fontsize=12.5)

# Zooplankton --> fish. The two labels describe the same trophic transfer.
ax.add_patch(FancyArrowPatch((8.78, 3.05), (6.36, 5.42), **arrow_kw))
ax.text(9.12, 4.55, r"Fish gain: $b_4hZF/(D+Z)$", ha="center", fontsize=11.7)
ax.text(9.12, 4.05, r"Grazer loss: $b_3hZF/(D+Z)$", ha="center", fontsize=11.7)

# Additional food --> fish.
ax.add_patch(FancyArrowPatch((8.80, 6.17), (6.75, 6.17), **arrow_kw))
ax.text(7.78, 6.78, r"Fish gain from food: $b_4haF/(D+Z)$", ha="center", fontsize=10.7)

# External growth/loss terms.
ax.add_patch(FancyArrowPatch((2.08, 4.02), (2.08, 3.06), **arrow_kw))
ax.text(2.08, 4.78, "Net logistic growth", ha="center", fontsize=12.4)
ax.text(2.08, 4.38, r"$s(T)P(1-P/L)$", ha="center", fontsize=12.4)

ax.add_patch(FancyArrowPatch((9.28, 1.50), (9.28, 0.72), **arrow_kw))
ax.text(9.28, 0.34, r"Loss: $m_1(T)Z+d(T)Z^2$", ha="center", fontsize=12.0)

ax.add_patch(FancyArrowPatch((5.48, 6.94), (5.48, 7.78), **arrow_kw))
ax.text(5.48, 8.18, r"Loss: $m_2(T)F$", ha="center", fontsize=12.4)

# Compact notation key.
ax.text(
    0.08, 0.10,
    r"$q(P)=\beta P^2+\gamma$" "\n"
    r"$D=\delta+\alpha\phi A,\quad a=\phi A$" "\n"
    r"$h=1-S(T)$",
    ha="left", va="bottom", fontsize=11.8,
)

for ext in ("jpg", "pdf"):
    kwargs = {}
    if ext == "jpg":
        kwargs.update(dpi=400, pil_kwargs={"quality": 97})
    fig.savefig(OUT / f"3Schematic.{ext}", **kwargs)
plt.close(fig)
