"""Build the project status report PDF (traffic-uq).

Usage: python build_report.py <traffic-uq root with results/> <output.pdf>
Equations are rendered with matplotlib mathtext; layout with reportlab.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
FIG = ROOT / "results" / "figures"

# ---------- fonts and styles ----------
FD = "/usr/share/fonts/truetype/liberation/"
pdfmetrics.registerFont(TTFont("DV", FD + "LiberationSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FD + "LiberationSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FD + "LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", FD + "LiberationSans-BoldItalic.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily

registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

NAVY = colors.HexColor("#1d3557")
BLUE = colors.HexColor("#2a6fdb")
INK = colors.HexColor("#222222")
GREY = colors.HexColor("#666666")
TINT = colors.HexColor("#eef3fb")
WARN = colors.HexColor("#fff6e5")
GOOD = colors.HexColor("#eaf6ec")
RULE = colors.HexColor("#c9d3e3")

body = ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=14, textColor=INK, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=11, textColor=GREY)
cell = ParagraphStyle("cell", parent=body, fontSize=8.3, leading=11, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B", textColor=colors.white)
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=16, leading=20, textColor=NAVY, spaceBefore=6, spaceAfter=8)
h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=12, leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=5)
h3 = ParagraphStyle("h3", fontName="DV-B", fontSize=10.2, leading=14, textColor=BLUE, spaceBefore=6, spaceAfter=3)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
caption = ParagraphStyle("cap", parent=small, alignment=TA_CENTER, spaceAfter=8)
title = ParagraphStyle("title", fontName="DV-B", fontSize=24, leading=30, textColor=NAVY, spaceAfter=10)
subtitle = ParagraphStyle("sub", fontName="DV", fontSize=12.5, leading=18, textColor=GREY, spaceAfter=18)

W = A4[0] - 2 * 20 * mm   # text width


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items, s=bullet):
    return [Paragraph(i, s, bulletText="•") for i in items]


def box(flow, bg=TINT, border=BLUE):
    t = Table([[flow]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.6, border),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


def table(rows, widths, header=True, zebra=True):
    data = [[c if not isinstance(c, str) else Paragraph(c, cellb if (header and i == 0) else cell)
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f5f7fb")))
    t.setStyle(TableStyle(st))
    return t


def eq(tex, size=13, note=None):
    """Render a display equation (matplotlib mathtext) as an image flowable, centred."""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=size, color="#1a1a1a")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, format="png", bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    buf.seek(0)
    from PIL import Image as PILImage
    w, h = PILImage.open(buf).size
    buf.seek(0)
    img = Image(buf, width=w * 72 / 300, height=h * 72 / 300)
    parts = [[img]]
    if note:
        parts.append([Paragraph(note, caption)])
    t = Table(parts, colWidths=[W])
    t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def fig(path, width_frac=1.0, cap=None):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    ww = W * width_frac
    out = [Image(str(path), width=ww, height=ww * h / w)]
    if cap:
        out.append(Paragraph(cap, caption))
    return KeepTogether(out)


def on_page(c, doc):
    c.saveState()
    c.setFont("DV", 7.5)
    c.setFillColor(GREY)
    c.drawString(20 * mm, 10 * mm, "Probabilistic traffic forecasting on LargeST San Diego · status report · 4 Dec 2026")
    c.drawRightString(A4[0] - 20 * mm, 10 * mm, f"{doc.page}")
    c.restoreState()


S = []

# ======================= Title =======================
S += [Spacer(1, 30 * mm),
      P("Do Traffic Forecasts Stay Honest?", title),
      P("Probabilistic spatio-temporal forecasting on LargeST San Diego, 2017–2021:<br/>"
        "project explanation, mathematics, progress and next steps", subtitle),
      box(P("<b>Status on 4 December 2026, 15:20 IST.</b> The data pipeline, all four model families, the "
            "calibration methods and the test suite are built and tested on Kaggle. A timing run has measured the "
            "GPU cost. The first full Graph WaveNet trainings are running on Kaggle now. <b>No final accuracy or "
            "calibration results exist yet</b>; every number in this report is either a data fact, a timing "
            "measurement, or explicitly labelled as a sanity check.")),
      Spacer(1, 8 * mm),
      table([["Section", "What it answers"],
             ["1  The project", "What are we doing and why does it matter?"],
             ["2  The data", "What is LargeST San Diego and what did we find in it?"],
             ["3  The mathematics", "How do the models, the intervals and the honesty checks work?"],
             ["4  What has been done", "Every step so far, where it ran and how long it took"],
             ["5  Results so far", "Data facts, timing, tests (no model results yet)"],
             ["6  Running now and next", "The GPU schedule and the CPU jobs waiting to launch"],
             ["7  What we expect", "Hypotheses the experiments will confirm or reject"],
             ["8  Problems and fixes", "Known issues, what we did, what is still open"],
             ["9  Credits and sources", "Whose work we reuse"]], [0.32, 0.68]),
      PageBreak()]

# ======================= 1 =======================
S += [P("1  What this project does", h1),
      P("We predict how many vehicles will pass each of <b>716 road sensors in San Diego</b> over the next "
        "15 minutes to 3 hours. Instead of one number, every forecast is a <b>range with a stated confidence</b>, "
        "for example “between 820 and 1,040 vehicles, 90% confident”. Then we check, month by month across "
        "five years, whether that confidence is <b>honest</b>: does the truth really fall inside a 90% range "
        "about 90% of the time?"),
      box(P("<b>Analogy.</b> A weather app that says “70% chance of rain” is only useful if it rains on about 70% "
            "of such days. We test whether a traffic model's “90% sure” is still true years after the model was "
            "built — including after COVID-19 cut San Diego traffic almost in half in April 2020.")),
      Spacer(1, 4),
      P("Three questions drive the work:", h3)]
S += bullets(["<b>Q1 Does honesty last?</b> A model calibrated in 2017: is it still calibrated in 2018, 2019, "
              "2020 and 2021? How fast does it decay, for which sensors, at which horizon?",
              "<b>Q2 What is the cheapest repair?</b> No repair, a one-off correction, an automatic online "
              "correction, fine-tuning, or full retraining — and what does each cost in range width and compute?",
              "<b>Q3 Is the graph neural network worth it?</b> Compared with a simpler neural network (STID) and "
              "with gradient-boosted trees (LightGBM), on accuracy, honesty and compute."])
S += [P("What is new here, and what is not", h3),
      P("The building blocks are published: the LargeST dataset (NeurIPS 2023), graph neural networks for traffic, "
        "quantile outputs, and conformal prediction. What we could not find is a careful multi-year test of whether "
        "the <i>confidence ranges</i> stay honest on LargeST, done with realistic delayed feedback (a 60-minute "
        "forecast is only checked 60 minutes later). That study is the main contribution. A small new method — "
        "letting neighbouring sensors share their calibration errors — is tested as a hypothesis and will only be "
        "claimed if it helps and if full-text checks of the closest papers (CONTINA 2025, SCALE ICML 2026) confirm "
        "they do not already do it."),
      PageBreak()]

# ======================= 2 =======================
S += [P("2  The data: LargeST, San Diego", h1),
      P("LargeST (Liu et al., NeurIPS 2023) contains traffic flow from 8,600 California highway sensors for "
        "2017–2021, recorded every 5 minutes, plus sensor metadata and a road-distance network. We use the "
        "San Diego district (District 11): <b>716 sensors</b>. The raw download was 36.8 GB."),
      table([["Fact", "Value"],
             ["Sensors", "716 (all mainline), District 11"],
             ["Time step used", "15 min (mean of three 5-min values, as LargeST does) → 175,296 steps over 5 years"],
             ["Unit", "vehicles per 5 min, averaged over each 15-min step"],
             ["Road network", "716 × 716 weighted adjacency, 17,319 directed edges, median 20 neighbours"],
             ["Stable panel", "633 sensors with <5% missing in every year"],
             ["Licence", "data CC BY-NC 4.0 (study use with credit; not redistributed); code MIT"]], [0.25, 0.75]),
      Spacer(1, 6),
      fig(FIG / "d1_monthly_mean_flow.png", 1.0,
          "Figure 1. Monthly mean flow on the stable 633-sensor panel. Traffic fell 48% from April 2019 (258) to "
          "April 2020 (133), recovered partly by October 2020, dipped again in winter 2020–21, and was near 2019 "
          "levels by mid-2021."),
      table([["Year", "Missing %", "Sensors with no data", "Median flow", "Note"],
             ["2017", "2.7", "11", "222", ""],
             ["2018", "1.4", "8", "223", ""],
             ["2019", "2.2", "0", "220", "sensors start switching off from Aug"],
             ["2020", "4.1", "19", "166", "COVID-19: −48% in April"],
             ["2021", "6.0", "43", "201", "43 sensors dark by end of year"]], [0.1, 0.13, 0.22, 0.15, 0.4]),
      Spacer(1, 6),
      fig(FIG / "d1_missing_heatmap.png", 0.8,
          "Figure 2. Missing data comes in blocks: whole sensors switch off and stay off, not random gaps. "
          "This is itself a year-to-year change, so results are reported on all sensors and on the stable panel."),
      Spacer(1, 4)]

# ======================= 3 =======================
S += [P("3  The mathematics", h1),
      P("This section stays at the level of Andrew Ng's Machine Learning course: supervised learning, cost "
        "functions, gradient descent, neural networks and evaluation. Each idea gets the formula, then a "
        "sentence of plain meaning."),
      P("3.1  The learning problem", h2),
      P("Each training example is one moment in time. The input <b>x</b> is the last 12 steps (3 hours) of flow at "
        "all 716 sensors, plus the time of day and day of week. The target <b>y</b> is the next 12 steps at every "
        "sensor. As in the course, inputs are <b>feature-scaled</b> with the training mean and standard deviation:"),
      eq(r"z = \dfrac{x-\mu}{\sigma}, \qquad \mu \approx 252,\ \ \sigma \approx 183 \ \ \mathrm{(training\ data)}"),
      P("Training samples: 29,161 for one year (E1, E2) and 99,241 for three years (E4). Missing values are "
        "skipped in every loss and metric rather than filled with zero."),
      P("3.2  From one number to a range: the pinball (quantile) loss", h2),
      P("A normal regression model minimises squared error and predicts the mean. To predict a range, we predict "
        "<b>quantiles</b>: the value the truth stays below a fraction τ of the time. The model is trained with the "
        "<b>pinball loss</b>, where u = y − ŷ is the error:"),
      eq(r"\rho_\tau(u) = \max\left(\tau\,u,\ (\tau-1)\,u\right), \qquad "
         r"J(\theta)=\dfrac{1}{m}\sum_{i=1}^{m}\ \dfrac{1}{7}\sum_{\tau}\rho_\tau\!\left(y^{(i)}-\hat y_\tau^{(i)}\right)"),
      P("For τ = 0.9, under-predicting costs 0.9 per unit and over-predicting 0.1, so the best prediction is the "
        "value the truth exceeds only 10% of the time. For τ = 0.5 it is ordinary absolute error, giving the median. "
        "Every model predicts 7 quantiles, τ = {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95}. The 5% and 95% "
        "quantiles form a <b>90% range</b>; 10% and 90% form an <b>80% range</b>."),
      P("<b>Keeping quantiles in order.</b> The 90% quantile must never fall below the 75%. The network outputs a "
        "median and positive gaps, built with the softplus function, which is always positive:"),
      eq(r"\hat y_{0.75} = \hat y_{0.5} + g_1,\quad \hat y_{0.90} = \hat y_{0.75} + g_2,\ \ldots \qquad "
         r"g_k = \log\!\left(1+e^{a_k}\right) > 0"),
      P("Parameters are learned by <b>gradient descent</b> (the Adam variant), exactly as in the course:"),
      eq(r"\theta := \theta - \alpha\,\dfrac{\partial J(\theta)}{\partial \theta}"),
      P("Training stops early when the validation loss has not improved for 10 epochs (at most 50 epochs), "
        "a standard guard against over-fitting."),
      P("3.3  The four models", h2),
      P("<b>(a) Seasonal-naive baseline.</b> Forecast = the value at the same time last week. Its range comes from "
        "the spread of its past errors. Every model must beat it."),
      P("<b>(b) LightGBM-quantile (gradient-boosted trees).</b> A sum of many small decision trees, each new tree "
        "fitted to correct the errors of the ones before it (gradient descent in “function space”):"),
      eq(r"F_M(x) = \sum_{m=1}^{M} \eta\, f_m(x), \qquad f_m \approx -\dfrac{\partial\, \rho_\tau(y, F_{m-1}(x))}{\partial F_{m-1}(x)}"),
      P("Features: recent lags, time of day, day of week, and the average recent flow of each sensor's road "
        "neighbours — so the trees also see the graph, just not through a neural network."),
      P("<b>(c) STID (Shao et al., CIKM 2022): a neural network with “identity” embeddings.</b> Each sensor, each "
        "time-of-day slot (96 per day) and each weekday gets a learned vector of 32 numbers — similar to learned "
        "features. These are joined with an encoding of the last 3 hours and passed through 3 fully-connected "
        "layers with ReLU and a residual (skip) connection:"),
      eq(r"h \leftarrow h + W_2\,\mathrm{ReLU}(W_1 h + b_1) + b_2"),
      P("STID never looks at the road network explicitly; it learns what each sensor is like from its embedding."),
      P("<b>(d) Graph WaveNet (Wu et al., IJCAI 2019): the graph neural network.</b> It mixes two ideas. "
        "<i>Graph convolution</i> lets each sensor take a weighted average of its neighbours' features, which is "
        "just a matrix multiplication with the normalised adjacency matrix A:"),
      eq(r"H' = \sum_{k=0}^{K} A^{k}\,H\,W_k \qquad (A^k\ \mathrm{reaches\ neighbours\ }k\ \mathrm{roads\ away})"),
      P("It also learns an extra “adaptive” adjacency from two embedding matrices, so it can discover links the "
        "road map misses:"),
      eq(r"A_{\mathrm{adp}} = \mathrm{softmax}\!\left(\mathrm{ReLU}\!\left(E_1 E_2^{\top}\right)\right)"),
      P("<i>Dilated convolutions over time</i> look at 1, 2, 4, … steps back, covering 3 hours cheaply. "
        "In our version the output layer gives 7 quantiles per sensor and horizon (Section 3.2)."),
      P("3.4  Measuring honesty: coverage and width", h2),
      P("For a range [l, u] at nominal level 1 − α (α = 0.1 for a 90% range), over n forecasts:"),
      eq(r"\mathrm{Coverage}=\dfrac{1}{n}\sum_{i=1}^{n}\mathbf{1}\![\,l_i\leq y_i\leq u_i\,],\qquad "
         r"\mathrm{Width}=\dfrac{1}{n}\sum_{i=1}^{n}(u_i-l_i)"),
      P("<b>Honest</b> (calibrated) means coverage ≈ 90%. Below 90% the model is over-confident; above 90% it is "
        "honest but wastes width. A good forecaster is honest <i>and</i> narrow. The <b>Winkler score</b> combines "
        "both, adding a penalty when the truth falls outside:"),
      eq(r"\mathrm{Winkler} = (u-l) + \dfrac{2}{\alpha}(l-y)\,\mathbf{1}[y<l] + \dfrac{2}{\alpha}(y-u)\,\mathbf{1}[y>u]"),
      P("Point accuracy of the median uses the usual MAE and RMSE. <b>CRPS</b> scores the whole set of quantiles "
        "at once; we approximate it by the average pinball loss over the 7 quantiles (lower is better)."),
      eq(r"\mathrm{MAE}=\dfrac{1}{n}\sum|y_i-\hat y_i|,\qquad \mathrm{RMSE}=\sqrt{\dfrac{1}{n}\sum (y_i-\hat y_i)^2}"),
      P("3.5  Making ranges honest: conformal prediction", h2),
      P("Trained quantiles are often not exactly honest. <b>Split conformal prediction</b> (here the CQR form of "
        "Romano et al., 2019) fixes this with a held-out <b>calibration</b> month. For each calibration forecast "
        "we measure how far the truth fell outside the range (negative if inside):"),
      eq(r"s_i = \max\!\left(\,l_i - y_i,\ \ y_i - u_i\,\right)"),
      P("We sort the n scores and take the k-th smallest, with k = (n+1)(1−α) rounded up, as a correction c, then widen (or shrink, if c "
        "is negative) every future range by c on both sides:"),
      eq(r"[\,l - c,\ \ u + c\,], \qquad c = s_{(\lceil (n+1)(1-\alpha)\rceil)}"),
      P("<b>Guarantee:</b> if future data behave like the calibration data (statistically “exchangeable”), "
        "coverage is at least 1 − α. Traffic drift breaks this assumption, which is exactly what we measure. "
        "The correction is computed per sensor (“node”) or once for all sensors (“global”)."),
      P("3.6  Online correction: Adaptive Conformal Inference (ACI)", h2),
      P("ACI (Gibbs &amp; Candès, 2021) keeps adjusting the working miscoverage level α<sub>t</sub> like a "
        "thermostat. If the last range missed (err = 1), it lowers α<sub>t</sub> (wider ranges); if it covered "
        "(err = 0), it raises α<sub>t</sub> slightly (narrower ranges):"),
      eq(r"\alpha_{t+1} = \alpha_t + \gamma\,\left(\alpha - \mathrm{err}_{t-h}\right),\qquad "
         r"\mathrm{err}=\mathbf{1}[\,y\notin[l,u]\,],\ \ \gamma = 0.005"),
      P("This is a gradient-descent step on the pinball loss of α<sub>t</sub>. Note the index <b>t − h</b>: for a "
        "forecast h steps ahead, we only learn whether it was right h steps later. Many papers use err<sub>t</sub> "
        "(instant feedback), which is optimistic; we always use the delayed version. Long-run average coverage "
        "converges to 1 − α even when the data drift."),
      P("Two related methods are included: <b>quantile tracking</b> (Angelopoulos, Candès &amp; Tibshirani, 2023), "
        "which updates the correction c directly, c ← c + η(err − α); and <b>DtACI</b> (Gibbs &amp; Candès, 2022), "
        "which runs ACI with 8 learning rates γ and weights them by recent performance — our stand-in for the "
        "per-region adaptive method of CONTINA (2025)."),
      P("3.7  Our hypothesis: graph-pooled ACI", h2),
      P("Per-sensor ACI adapts to each sensor but is noisy (one sensor gives little evidence). Global ACI is stable "
        "but treats all sensors alike. We let each sensor's feedback mix its own error, its neighbours' errors "
        "(weights P from the row-normalised road adjacency) and the network average:"),
      eq(r"e_i = (1-\lambda_n-\lambda_g)\,\mathrm{err}_i + \lambda_n \sum_j P_{ij}\,\mathrm{err}_j + "
         r"\lambda_g\,\overline{\mathrm{err}},\qquad \lambda_n=0.3,\ \lambda_g=0.1"),
      P("then apply the ACI update with e<sub>i</sub> in place of err. λ<sub>n</sub> = λ<sub>g</sub> = 0 recovers "
        "per-sensor ACI; λ<sub>g</sub> = 1 recovers global ACI. <b>Expected benefit:</b> fewer sensors with badly "
        "off coverage, at the same average width. This is a hypothesis, not yet a result."),
      PageBreak()]

# ======================= 4 =======================
S += [P("4  What has been done", h1),
      P("All modelling runs on Kaggle (free GPU and CPU). The Mac (M2, 8 GB RAM) only builds the dataset, "
        "pushes notebooks with the Kaggle command-line tool, downloads results to the T7 Shield SSD, and "
        "updates GitHub. Code and data are uploaded to Kaggle as two <b>private</b> datasets, and every run "
        "records the exact code version (git commit) it used."),
      table([["Step", "What was done", "Where", "Time"],
             ["P0", "Literature review and plan", "cloud", "—"],
             ["D0", "Repo cloned to SSD, Python environment, GitHub and Kaggle access", "Mac", "—"],
             ["D1", "Downloaded LargeST (36.8 GB), inspected all 5 years for San Diego", "Mac",
              "12 min download, ~2 min analysis"],
             ["D2", "Built the 15-min San Diego dataset, loader, E1/E2/E4 splits; 2019 matches LargeST's own "
                    "processing exactly", "Mac", "45 s build"],
             ["K1", "First Kaggle check: unit tests 10/10, tiny training of both neural models", "Kaggle CPU",
              "8 min"],
             ["K2", "GPU timing run: speed alone vs two runs in parallel, fp16 vs fp32", "Kaggle T4 ×2",
              "48.5 min, 0.82 GPU-h"],
             ["K3", "Job-queue launcher tested (one queue per GPU)", "Kaggle CPU", "~10 min"],
             ["K4", "Metrics, all conformal methods, seasonal-naive and LightGBM pipelines: 29/29 tests, "
                    "end-to-end smoke run", "Kaggle CPU", "11 s tests, 80 s pipeline"],
             ["S4", "<b>Running:</b> Graph WaveNet E4, seeds 0 and 1 in parallel", "Kaggle T4 ×2", "≤ 10.9 h"],
             ["S1", "<b>Queued:</b> Graph WaveNet E1, seeds 0 and 1", "Kaggle T4 ×2", "≤ 3.5 h"]],
            [0.07, 0.58, 0.15, 0.2]),
      P("The experiments", h2),
      table([["ID", "Train on", "Calibrate on", "Test on", "Question"],
             ["E1  slow decay", "2017 Jan–Oct", "Dec 2017", "every month 2018–2021", "How fast does honesty fade?"],
             ["E2  COVID shock", "2019 Jan–Oct", "Dec 2019", "2020–2021", "What happens after a sudden break?"],
             ["E3  repairs", "as E1, E2", "as E1, E2", "as E1, E2",
              "Which repair is enough: none, conformal (5 kinds), fine-tune monthly, retrain yearly?"],
             ["E4  more history", "2017 Jan – 2019 Oct", "Dec 2019", "2020–2021", "Does more past data help?"]],
            [0.16, 0.17, 0.14, 0.2, 0.33]),
      P("Validation is always November of the last training year. Each sample uses 12 steps in and 12 steps out; "
        "results are reported at 15, 30, 60 and 180 minutes ahead. Neural models use 3 random seeds.", small),
      P("Models built", h2),
      table([["Model", "Type", "Code origin", "Status"],
             ["Seasonal-naive", "rule: same time last week", "ours", "built, tested"],
             ["LightGBM-quantile", "gradient-boosted trees + neighbour features", "ours (LightGBM library)",
              "built, smoke-tested"],
             ["STID-quantile", "MLP with sensor/time embeddings", "BasicTS (Apache-2.0) + our quantile head",
              "built, timed"],
             ["Graph WaveNet-quantile", "graph neural network", "nnzhan/Graph-WaveNet (MIT) + our quantile head",
              "built, timed, training now"],
             ["Conformal methods", "split CQR, ACI (global/per-sensor), graph-pooled ACI, DtACI, quantile "
                                   "tracking; all with delayed feedback", "ours", "built, 29 tests pass"]],
            [0.2, 0.3, 0.3, 0.2]),
      PageBreak()]

# ======================= 5 =======================
S += [P("5  Results so far", h1),
      box(P("<b>Read this first.</b> No model has finished a full training yet, so there are <b>no accuracy or "
            "calibration results</b>. What exists: facts about the data (Section 2), measured compute costs, and "
            "passed tests. The two small numbers marked “sanity check” below must not be quoted as results."),
          WARN, colors.HexColor("#d9a441")),
      P("5.1  Compute cost (K2 timing run, Kaggle 2 × Tesla T4, mixed precision)", h2),
      table([["Model", "Mode", "Seconds per epoch", "GPU memory", "Predict 4-year test"],
             ["Graph WaveNet", "alone", "227", "6.0 GB", "477 s"],
             ["Graph WaveNet", "alone, full precision (fp32)", "533", "10.8 GB", "—"],
             ["Graph WaveNet", "two runs in parallel", "234 / 214", "6.0 GB each", "—"],
             ["STID", "alone", "53", "1.6 GB", "123 s"],
             ["STID", "two runs in parallel", "53 / 49", "1.6 GB each", "—"]],
            [0.2, 0.3, 0.18, 0.15, 0.17]),
      Spacer(1, 4)]
S += bullets(["<b>Two runs in parallel cost no speed</b> (Graph WaveNet +3%, STID 0%), so “T4 ×2” doubles throughput.",
              "<b>Kaggle charges per session hour, not per GPU:</b> 48.5 minutes → 0.82 quota hours.",
              "Mixed precision (fp16) is <b>2.3× faster</b> than fp32 with similar loss, so all runs use it.",
              "<b>STID is 4.4× cheaper per epoch than Graph WaveNet.</b> If it matches GWNet's accuracy, that answers Q3.",
              "Sanity check only (2 epochs): validation MAE at 60 min 22.5 (GWNet) vs 18.6 (STID); raw 90% coverage "
              "0.85–0.93."])
S += [P("5.2  Tests", h2)]
S += bullets(["<b>29/29 unit tests pass on Kaggle</b>: data loading and splits, metrics checked against hand-computed "
              "values and against scikit-learn's pinball loss, and all conformal methods.",
              "<b>Synthetic drift test</b> (where the right answer is known): after the noise variance doubles, "
              "static split conformal under-covers, while ACI (global and per-sensor), graph-pooled ACI, DtACI and "
              "quantile tracking return to the 80% target within ±4 points, with feedback delays of 1 and 4 steps.",
              "Sanity check only (4 days of January 2018): the seasonal-naive raw 90% range covered 62.6% at "
              "15 min; after conformal correction 84–87%. This shows the pipeline works end to end, not how "
              "the methods compare."])
S += [P("5.3  What the data already tell us", h2)]
S += bullets(["The COVID-19 break is large and abrupt (−48% in a month), then recovers in two waves: a hard test "
              "for any calibration method.",
              "Sensor outages grow over the years (0 dark sensors in 2019, 43 by end of 2021). Coverage must be "
              "reported on the stable 633-sensor panel too, or sensor dropout will be mistaken for model drift.",
              "December, used as the calibration month, is atypical: about 5% lower flow than training months "
              "plus holidays. This may bias static conformal correction (see Section 8)."])
S += [PageBreak()]

# ======================= 6 =======================
S += [P("6  Running now and next", h1),
      P("The approved GPU plan uses at most 50 epochs with early stopping after 10 epochs without improvement. "
        "Each Kaggle session runs two trainings, one per GPU. Hours are worst case (every run reaches 50 epochs)."),
      table([["Session", "GPU 0", "GPU 1", "Hours (worst case)", "Status"],
             ["S4", "GWNet E4 seed 0", "GWNet E4 seed 1", "10.9", "running"],
             ["S1", "GWNet E1 seed 0", "GWNet E1 seed 1", "3.5", "queued"],
             ["S2", "GWNet E1 seed 2", "GWNet E2 seed 0", "3.5", "next"],
             ["S3", "GWNet E2 seed 1", "GWNet E2 seed 2", "3.4", "next"],
             ["S5", "GWNet E4 seed 2", "STID E4 seeds 0→1→2", "10.9", "next"],
             ["S6", "STID E1 seeds 0→2", "STID E1 seed 1", "1.6", "next"],
             ["S7", "STID E2 seeds 0→1", "STID E2 seed 2", "1.6", "next"],
             ["S8 (E3)", "GWNet retrain on 2018", "GWNet retrain on 2020", "3.4", "later"],
             ["S9 (E3)", "STID retrain 2018 → fine-tune E1", "STID retrain 2020 → fine-tune E2", "1.1", "later"],
             ["S10 (E3)", "GWNet monthly fine-tune E1 (47 months)", "GWNet monthly fine-tune E2 (23)", "1.6", "later"]],
            [0.11, 0.28, 0.28, 0.16, 0.17]),
      Spacer(1, 4),
      table([["Experiment", "GPU hours (worst case)"],
             ["E1 (GWNet + STID, 3 seeds)", "9.3"], ["E2 (GWNet + STID, 3 seeds)", "6.3"],
             ["E4 (GWNet + STID, 3 seeds)", "21.8"], ["E3 neural parts (1 seed)", "6.1"],
             ["<b>Total</b>", "<b>41.3</b> (early stopping should bring it to about 28–35)"]], [0.5, 0.5]),
      Spacer(1, 4)]
S += bullets(["<b>Quota fit:</b> S4 uses this week's otherwise-expiring hours. Next week (5–11 Dec) needs about "
              "28.8 of the 30 free hours; S10 may move to the week after. <b>No GPU purchase needed</b> on this plan.",
              "<b>CPU jobs ready to launch (no GPU quota):</b> C1 seasonal-naive for E1, E2, E4; C2–C4 LightGBM "
              "for E1, E2, E4. Each also runs all conformal methods and the scorer.",
              "<b>After training:</b> download about 70 GB of forecasts to the SSD, score every model × repair "
              "method × month × sensor, make the figures and fill the results table on GitHub."])
S += [P("The analysis plan", h2)]
S += bullets(["Monthly coverage curves 2018–2021 for each model and repair method, at 15/30/60/180 min.",
              "Per-sensor coverage: the share of sensors more than 5 points below the 90% target.",
              "Coverage by hour of day and by congestion level (rush hour vs night).",
              "Accuracy, CRPS and Winkler score against cost (training and prediction time).",
              "Confidence intervals by block bootstrap over days, so small differences are not over-read."])
S += [PageBreak()]

# ======================= 7 =======================
S += [P("7  What we expect", h1),
      P("These are hypotheses based on the literature and the data, stated in advance so the results can confirm "
        "or reject them. None is a finding yet."),
      table([["#", "Expectation", "Why we expect it", "How we will check"],
             ["H1", "Static conformal ranges drift away from 90% coverage over the years, slowly in 2018–19 and "
                    "sharply in 2020.", "The calibration data stop resembling the test data; the April 2020 drop "
                                        "is −48%.", "Monthly coverage curves, E1 and E2"],
             ["H2", "Online methods (ACI, quantile tracking, DtACI) keep average coverage near 90% through 2020.",
              "They are designed to track drift; our synthetic test already shows this.",
              "Same curves, compared with static CQR"],
             ["H3", "Per-sensor coverage spreads out even when the average looks fine.",
              "Sensors drift differently (outages, road works, local demand).",
              "Share of sensors >5 points under target"],
             ["H4", "Graph-pooled ACI reduces that spread at equal width compared with per-sensor ACI.",
              "Neighbours share drift; pooling adds evidence and reduces noise.",
              "Per-sensor spread and width; the hypothesis fails if no gain"],
             ["H5", "STID matches Graph WaveNet on accuracy and calibration at about 4× less compute.",
              "STID and SimST papers report parity; STID's validation loss was already lower after 2 epochs.",
              "MAE/CRPS/coverage vs GPU time"],
             ["H6", "LightGBM is competitive at 15–30 min but weaker at 3 h.",
              "Short horizons depend mostly on recent lags.", "Metrics by horizon"],
             ["H7", "More history (E4) helps accuracy but not necessarily calibration after 2020.",
              "Older data are further from post-COVID traffic.", "E4 vs E2 on 2020–21"],
             ["H8", "Delayed feedback makes online methods react later than published instant-feedback results suggest.",
              "A 60-min forecast is checked 4 steps late.", "Delay = h vs delay = 1 runs"]],
            [0.05, 0.33, 0.33, 0.29]),
      PageBreak()]

# ======================= 8 =======================
S += [P("8  Problems found and how we handle them", h1),
      table([["Problem", "Effect", "Fix / status"],
             ["LargeST's own pipeline fills missing values with 0", "Missing and true zero flow look the same; "
              "losses and metrics are biased", "<b>Fixed:</b> we keep an explicit missing mask; missing values are "
                                               "skipped in losses and metrics"],
             ["Sensors switch off for good (43 by 2021)", "Dropout can look like calibration drift",
              "<b>Handled:</b> report on all sensors and on the stable 633-sensor panel, and record sensor counts per month"],
             ["Calibration month is December (holidays, −5% flow)", "Static conformal correction may be biased",
              "<b>Open, planned test:</b> calibrate on Nov+Dec vs Dec only in E3"],
             ["Detector cap: value 999 appears (73–214 times a year)", "Rare outliers", "Kept, documented; rare (&lt;3 in a million)"],
             ["Daylight-saving hour: spring-forward hour empty", "12 missing timestamps a year", "Treated as missing; documented"],
             ["LargeST's training script uses removed pandas features and a single-period 60/20/20 split",
              "Cannot express multi-year experiments", "<b>Fixed:</b> our own loader and splits, checked equal to LargeST for 2019"],
             ["Mac has 8 GB RAM; a local test stalled in swap", "Cannot train locally",
              "<b>Fixed:</b> all runs on Kaggle (33.7 GB RAM, 2 GPUs)"],
             ["Slow first read of data on Kaggle CPU sessions (4–5 min)", "Wasted time per run",
              "<b>Fixed:</b> notebooks copy data to local disk once (5.9 s on GPU sessions)"],
             ["E4 Graph WaveNet runs take ~10.9 h; Kaggle sessions end at 12 h", "A run could be killed before saving",
              "<b>Fixed:</b> time guard stops training at 630 min and still writes forecasts"],
             ["Kaggle output limit 20.9 GB; forecasts are large (5.6 GB per run)", "Sessions could fail at the end",
              "<b>Fixed:</b> forecasts stored as float16 for 4 horizons; sessions planned under the limit"],
             ["Worst case 41.3 GPU hours vs 30 free per week", "Could delay results by a week",
              "<b>Handled:</b> early stopping and using this week's spare hours; no purchase needed so far"],
             ["Fewer epochs than LargeST (50/10 vs 100/30)", "Accuracy may be slightly below the LargeST paper",
              "<b>Open:</b> state clearly in the report; the LargeST protocol would need ~70–80 GPU hours"],
             ["DtACI stands in for CONTINA; CONTINA's code is not used", "Comparison with CONTINA is approximate",
              "<b>Open:</b> label it as our approximation; optionally run CONTINA's released code later"],
             ["Closest papers (SCALE, CONTINA) read only as abstracts", "Novelty of graph-pooled ACI unverified",
              "<b>Open:</b> read full texts before any novelty claim"],
             ["Kaggle limit on simultaneous GPU sessions unknown", "Schedule may run slower", "Being tested: S1 queued while S4 runs"]],
            [0.33, 0.3, 0.37]),
      PageBreak()]

# ======================= 9 =======================
S += [P("9  Credits and sources", h1),
      table([["Reused work", "What we use", "Licence"],
             ["LargeST (Liu et al., NeurIPS 2023), github.com/liuxu77/LargeST",
              "Dataset, sensor network, processing conventions", "data CC BY-NC 4.0; code MIT"],
             ["Graph WaveNet (Wu et al., IJCAI 2019), github.com/nnzhan/Graph-WaveNet", "Model code", "MIT"],
             ["STID (Shao et al., CIKM 2022) via BasicTS, github.com/GestaltCogTeam/BasicTS", "Model code", "Apache-2.0"],
             ["LightGBM (Ke et al., NeurIPS 2017)", "Quantile gradient boosting", "MIT"],
             ["MAPIE, scikit-learn-contrib", "Reference for conformal methods", "BSD-3"]],
            [0.5, 0.3, 0.2]),
      Spacer(1, 6),
      P("Method references", h3)]
S += bullets(["Romano, Patterson, Candès (2019). Conformalized Quantile Regression. NeurIPS.",
              "Gibbs, Candès (2021). Adaptive Conformal Inference Under Distribution Shift. NeurIPS.",
              "Gibbs, Candès (2022). Conformal Inference for Online Prediction with Arbitrary Distribution Shifts (DtACI).",
              "Angelopoulos, Candès, Tibshirani (2023). Conformal PID Control for Time Series Prediction.",
              "Yang et al. (2025). CONTINA: Confidence Interval for Traffic Demand Prediction with Coverage Guarantee. arXiv 2504.13961.",
              "Guo et al. (2026). Delving into Non-Exchangeability for Conformal Prediction in Graph-Structured "
              "Multivariate Time Series (SCALE). ICML.",
              "Andrew Ng, Machine Learning course (Coursera / Stanford): notation for cost functions and gradient descent."])
S += [Spacer(1, 6),
      P("Project files: private GitHub repo, branch claude/jolly-euler-5o566y, folder traffic-uq/. "
        "Progress: docs/STATUS.md; full log: docs/EXPERIMENT_LOG.md; GPU plan: docs/03_gpu_schedule.md. "
        "All numbers in Sections 2, 4, 5 and 6 come from those files as of 4 Dec 2026, 15:20 IST.", small)]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                        bottomMargin=18 * mm, title="Do Traffic Forecasts Stay Honest? Status report",
                        author="traffic-uq project")
doc.build(S, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
