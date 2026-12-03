import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent.parent
PW, PH = 594.0, 841.0
TW, TH = 297.0, 210.0
M = 6.0
COLS, ROWS = 2, 4
CW, CH = TW - 2 * M, TH - 2 * M
S = min(COLS * CW / PW, ROWS * CH / PH)
W0, H0 = CW / S, CH / S
OX = (COLS * W0 - PW) / 2
OY = (ROWS * H0 - PH) / 2
BP = 72 / 25.4


def marks():
    out = []
    for x in (M, TW - M):
        for y0 in (0.0, TH - M + 2):
            out.append(rf"\put({x:.2f},{y0:.2f}){{\line(0,1){{{M - 2:.2f}}}}}")
    for y in (M, TH - M):
        for x0 in (0.0, TW - M + 2):
            out.append(rf"\put({x0:.2f},{y:.2f}){{\line(1,0){{{M - 2:.2f}}}}}")
    return "\n".join(out)


pages = []
for r in range(ROWS):
    for c in range(COLS):
        x0 = c * W0 - OX
        y0 = (ROWS - 1 - r) * H0 - OY
        vp = " ".join(f"{v * BP:.3f}" for v in (x0, y0, x0 + W0, y0 + H0))
        pages.append(rf"""\noindent\begin{{picture}}({TW},{TH})
\put({M},{M}){{\includegraphics[viewport={vp},clip,width={CW}mm]{{poster_a1.pdf}}}}
\linethickness{{0.2pt}}
{marks()}
\put({TW / 2},{2}){{\makebox(0,0){{\tiny\color{{gray}} row {r + 1}/{ROWS}, column {c + 1}/{COLS}: trim along the marks}}}}
\end{{picture}}""")

tex = r"""\documentclass{article}
\usepackage[a4paper,landscape,margin=0mm]{geometry}
\usepackage{graphicx}
\usepackage{xcolor}
\pagestyle{empty}
\setlength{\unitlength}{1mm}
\setlength{\topskip}{0pt}
\setlength{\parindent}{0pt}
\vfuzz=2pt
\begin{document}
""" + "\n\\newpage\n".join(pages) + "\n\\end{document}\n"

build = HERE / "build"
build.mkdir(exist_ok=True)
(build / "poster_tiles.tex").write_text(tex)
subprocess.run(["pdflatex", "-interaction=nonstopmode", "poster_tiles.tex"], cwd=build, check=True,
               stdout=subprocess.DEVNULL, env={**__import__("os").environ, "TEXINPUTS": f"{HERE}:"})
(HERE / "poster-8-pages.pdf").write_bytes((build / "poster_tiles.pdf").read_bytes())
print(f"scale {S:.4f}, final size {PW * S:.0f} x {PH * S:.0f} mm")
