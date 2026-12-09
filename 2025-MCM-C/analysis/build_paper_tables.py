"""Generate the forecast tables and first-medal chart from the model outputs."""

import csv
import json
import math
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "output" / "model"
GENERATED = ROOT / "paper" / "generated"


def read_csv(name):
    with (MODEL / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_tex(name, lines):
    (GENERATED / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex(text):
    escaped = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_",
        "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return text.translate(str.maketrans(escaped))


def estimate(entry, medal_type, digits):
    mean = float(entry[f"{medal_type}_mean"])
    low = int(entry[f"{medal_type}_low90"])
    high = int(entry[f"{medal_type}_high90"])
    return f"{mean:.{digits}f} [{low}, {high}]"


def probability(entry):
    return f"{float(entry['P_any_medal']):.1%}".replace("%", r"\%")


def table_row(*cells):
    return " & ".join(cells) + r" \\"


def top_forecasts(forecasts):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{2028 forecasts for the twelve delegations with the highest expected gold counts.}",
        r"\label{tab:top-forecast}",
        r"\begin{tabular}{lrrll}",
        r"\toprule",
        r"Delegation & \multicolumn{2}{c}{Paris 2024} & \multicolumn{2}{c}{Los Angeles 2028} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        table_row("", "Gold", "Total", "Gold [90\\% PI]", "Total [90\\% PI]"),
        r"\midrule",
    ]
    for entry in forecasts[:12]:
        lines.append(table_row(
            latex(entry["Country"]), entry["Gold_2024"], entry["Total_2024"],
            estimate(entry, "Gold", 1), estimate(entry, "Total", 1),
        ))
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("top_forecast_table.tex", lines)


def first_medal_table(forecasts):
    candidates = [row for row in forecasts if row["Never_medaled"].lower() == "true"]
    candidates.sort(key=lambda row: float(row["P_any_medal"]), reverse=True)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Eight delegations with the highest estimated first-medal probabilities.}",
        r"\label{tab:first-medal-odds}",
        r"\begin{tabular}{llr}",
        r"\toprule",
        table_row("NOC", "Delegation", r"$P(\text{first medal})$"),
        r"\midrule",
    ]
    for entry in candidates[:8]:
        lines.append(table_row(latex(entry["NOC"]), latex(entry["Country"]), probability(entry)))
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex("first_medal_table.tex", lines)


def compact_table(forecasts):
    lines = [
        r"\begin{minipage}[t]{0.49\linewidth}",
        r"\centering",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        table_row("NOC", "Gold [PI]", "Total [PI]", "$P_1$"),
        r"\midrule",
    ]
    for entry in forecasts:
        first = probability(entry) if entry["Never_medaled"].lower() == "true" else "--"
        lines.append(table_row(
            latex(entry["NOC"]), estimate(entry, "Gold", 2), estimate(entry, "Total", 2), first,
        ))
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{minipage}%"])
    return lines


def forecast_appendix(forecasts):
    entries = sorted(forecasts, key=lambda row: row["NOC"])
    lines = [
        r"\clearpage",
        r"\section{Forecasts by Delegation}",
        r"\label{app:forecasts}",
        r"Gold and total entries give the mean and the central 90\% prediction interval (PI).",
        r"$P_1$ is the first-medal probability for a delegation without a previous medal.",
        r"\par\medskip",
    ]
    for start in range(0, len(entries), 68):
        if start:
            lines.extend([r"\clearpage", r"\subsection*{Forecasts by Delegation (continued)}"])
        lines.append(r"\noindent")
        lines.extend(compact_table(entries[start:start + 34]))
        if start + 34 < len(entries):
            lines.append(r"\hfill")
            lines.extend(compact_table(entries[start + 34:start + 68]))
        lines.append(r"\par")
    write_tex("forecast_appendix.tex", lines)


def first_medal_figure(first):
    probabilities = {int(count): float(p) for count, p in first["distribution"].items()}
    lo, hi = first["interval"]
    counts = range(max(probabilities) + 1)
    width, height = 450, 199
    left, bottom, plot_width, plot_height = 43, 41, 394, 149
    bar_spacing = plot_width / len(counts)
    ceil_probability = math.ceil(20 * max(probabilities.values())) / 20
    chart_font = "ForecastSans"
    font_path = Path(reportlab.__file__).resolve().parent / "fonts" / "Vera.ttf"
    pdfmetrics.registerFont(TTFont(chart_font, str(font_path)))
    pdf = canvas.Canvas(str(GENERATED / "first_medal_count.pdf"), pagesize=(width, height),
                        invariant=1, initialFontName=chart_font)
    pdf.setTitle("Simulated first-medal delegation counts")
    pdf.setFont(chart_font, 9)
    for index in range(6):
        y = bottom + plot_height * index / 5
        pdf.setStrokeColor(HexColor("#D5DFE6"))
        pdf.setLineWidth(0.5)
        pdf.line(left, y, left + plot_width, y)
        pdf.setFillColor(HexColor("#314151"))
        pdf.drawRightString(left - 5, y - 3, f"{ceil_probability * index / 5:.0%}")

    for count in counts:
        p = probabilities.get(count, 0.0)
        x = left + (count + 0.5) * bar_spacing
        bar_height = plot_height * p / ceil_probability
        pdf.setFillColor(HexColor("#205B78" if lo <= count <= hi else "#9EACB6"))
        pdf.rect(x - bar_spacing * 0.34, bottom, bar_spacing * 0.68, bar_height, stroke=0, fill=1)
        pdf.setFillColor(HexColor("#233644"))
        if len(counts) <= 18 or count % 2 == 0:
            pdf.drawCentredString(x, bottom - 15, str(count))
        if p >= 0.09:
            pdf.drawCentredString(x, bottom + bar_height + 4, f"{p:.1%}")

    pdf.setStrokeColor(HexColor("#314151"))
    pdf.setLineWidth(0.8)
    pdf.line(left, bottom, left + plot_width, bottom)
    pdf.saveState()
    pdf.translate(11, bottom + plot_height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "Probability")
    pdf.restoreState()
    pdf.drawCentredString(left + plot_width / 2, 9, "Delegations winning their first medal")
    pdf.save()

    write_tex("first_medal_figure.tex", [
        r"\begin{figure}[!htb]",
        r"\centering",
        r"\includegraphics[width=0.79\linewidth]{generated/first_medal_count.pdf}",
        r"\caption{Predictive distribution of the number of first-medal delegations.",
        r"Dark bars indicate the central 90\% prediction interval.}",
        r"\label{fig:first-medal-count}",
        r"\end{figure}",
    ])


def main():
    GENERATED.mkdir(exist_ok=True)
    forecasts = read_csv("medal_table_2028.csv")
    forecasts.sort(key=lambda row: (-float(row["Gold_mean"]), -float(row["Total_mean"]), row["NOC"]))
    with (MODEL / "results.json").open(encoding="utf-8-sig") as source:
        results = json.load(source)
    top_forecasts(forecasts)
    first_medal_table(forecasts)
    forecast_appendix(forecasts)
    first_medal_figure(results["first"])
    print(f"Generated forecast tables for {len(forecasts)} delegations and a first-medal chart.")


if __name__ == "__main__":
    main()
