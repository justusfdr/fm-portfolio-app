"""PDF factsheet of the scenario shown on the page: one or two A4 pages, drawn with fpdf2.

Nothing is calculated differently here. The figures come from the results the page already has
(backtest.evaluate_scenario, plan.simulate_plan) and are worded and formatted with explain.py,
the functions the page uses, so the factsheet reads exactly like the page.

The PDF uses the core font Helvetica in the Windows-1252 encoding, so no font file is needed and
the euro sign renders. That encoding has no typographic minus (U+2212, which explain.py uses), so
the minus is printed as an en dash, which has the width of a digit in Helvetica (see pdf_text).
The charts are drawn with lines and rectangles; there is no image or chart library involved.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass

import pandas as pd
from fpdf import FPDF

import backtest as bt
import explain as ex
import plan as sp
import strategy

STATIC, MARKET = "static", "market"
STAGES = {"build": "Up to 50", "sixty": "At 60", "retired": "From 65"}    # as on the page (app.STAGES)

# Colours of the prospectus, as in style.css and charts.py
BRAND, BRAND_TINT, BRAND_LINE = "#223A6B", "#E3E7FB", "#B9C2FF"
INK, INK_2, INK_3 = "#0F1A2A", "#3D4A5C", "#647083"
LINE, LINE_2, PANEL = "#D8DEE4", "#C3CAD3", "#EEF1F5"
POS = "#13733B"
STRATEGY_COLOR = "#2A4BDE"
SERIES_COLOR = {MARKET: "#F47230", STATIC: "#00B894"}      # orange is MSCI World, green the 75/25 mix

PAGE_W, PAGE_H, MARGIN = 210.0, 297.0, 14.0
WIDTH = PAGE_W - 2 * MARGIN
FOOTER_TOP = PAGE_H - 17.0
FONT = "Helvetica"
BASELINE = 0.316                      # baseline below the top of a line, in mm per point of font size
PAGES = 2                             # the factsheet always has two pages
EURO_GAP = 0.15                       # extra room after a euro sign, in font sizes (see _Document.width)

DATA_SOURCES = ("Data: MSCI World price index, gold future and EUR/USD from Yahoo Finance; Bund 10Y yield and "
                "3-month euro rate from FRED; euro government yields from the ECB Data Portal. Monthly, in euros.")
FOOTER_SOURCES = ("Data: Yahoo Finance (MSCI World, gold, EUR/USD), FRED (Bund 10Y, 3-month euro rate), "
                  "ECB Data Portal (euro government yields); monthly, in euros.")
DISCLAIMER = ("Backtest, not a forecast; past performance is not a reliable indicator of future results. "
              "Before fund costs and taxes. A university project, not investment advice.")


@dataclass
class SavingsPlan:
    """The savings plan as the Savings plan tab shows it.

    results         plan.VARIANTS key -> result of plan.simulate_plan (the tab's `results`)
    name            the plan chosen, e.g. "Plan B: 200 € rising to 500 €" or "Own plan"
    schedule        the amounts in words (explain.schedule_text), shown under the name
    assumption      the return assumption in words, as in the tab's chart heading
    """
    results: dict
    name: str
    start_age: int
    retirement_age: int
    end_age: int
    safety: int
    start_capital: float = 0.0
    schedule: str = ""
    assumption: str = ""


# --------------------------------------------------------------------------
# Text: the page's wording and formats, made printable
# --------------------------------------------------------------------------

_REPLACE = {"−": "–",          # typographic minus -> en dash (not in Windows-1252)
            " ": " ", " ": " ", "≈": "~", "→": "->", "▲": "+", "▼": "-"}


def pdf_text(text: str) -> str:
    """Text as it is printed: tags removed, the minus as an en dash, nothing outside Windows-1252."""
    text = re.sub(r"<[^>]+>", "", str(text))
    for old, new in _REPLACE.items():
        text = text.replace(old, new)
    return text.encode("cp1252", errors="replace").decode("cp1252")


def glide_path(s: dict) -> list[tuple[float, float]]:
    """The glide path of a set of settings; the share from 65 never exceeds the share at 60 (as app.glide_path)."""
    (age0, share0), (age1, _), (age2, _) = strategy.GLIDE_PATH
    return [(age0, share0), (age1, s["at60"] / 100), (age2, min(s["at65"], s["at60"]) / 100)]


def filter_text(s: dict) -> str:
    return "Off" if s["keep"] >= 100 else f"{s['months']} months · cut to {s['keep']}% of base"


def stage_text(s: dict) -> str:
    return f"{STAGES[s['stage']]} · base {glide_path(s)[list(STAGES).index(s['stage'])][1]:.0%}"


def changed_settings(settings: dict, prospectus: dict) -> list[str]:
    """Keys of the settings that differ from the prospectus (as app.changes)."""
    norm = lambda key, value: tuple(value) if key == "period" else value
    return [key for key, value in prospectus.items() if norm(key, settings[key]) != norm(key, value)]


def scenario_facts(settings: dict, prospectus: dict) -> list[tuple[str, str, bool, str]]:
    """(label, value, changed, what the prospectus had) for each setting, as in the page header."""
    changes = changed_settings(settings, prospectus)
    short = {key: names[1] for key, names in strategy.BENCHMARKS.items()}
    stage_changed = stage_text(settings) != stage_text(prospectus)
    period, was_period = tuple(settings["period"]), tuple(prospectus["period"])
    return [
        ("Period", f"{period[0]} – {period[1]}", "period" in changes, f"was {was_period[0]} – {was_period[1]}"),
        ("Life stage", stage_text(settings), stage_changed or "at60" in changes or "at65" in changes,
         f"was {stage_text(prospectus)}" if stage_changed else
         f"glide path was 100 / {prospectus['at60']} / {prospectus['at65']}%"),
        ("Trend filter", filter_text(settings), filter_text(settings) != filter_text(prospectus),
         f"was {filter_text(prospectus)}"),
        ("Tolerance band", f"{settings['band']} pp", "band" in changes, f"was {prospectus['band']} pp"),
        ("Cost per trade", f"{settings['cost']} bps", "cost" in changes, f"was {prospectus['cost']} bps"),
        ("Benchmark", short[settings["benchmark"]], "benchmark" in changes, f"was {short[prospectus['benchmark']]}"),
    ]


def lowest_point(ratio: float) -> str:
    """The lowest value against the money paid in, as the distance below it (as on the Savings plan tab)."""
    if ratio is None or math.isnan(ratio):
        return "–"
    if ratio >= 1:
        return "never below"
    shown = ex.percent(1 - ratio, 0)
    return "less than 1% below" if shown == "0%" else f"{shown} below"


def key_figure_rows(scenario: dict, benchmark: str, amount: float,
                    prospectus_scenario: dict | None = None, prospectus_benchmark: str | None = None
                    ) -> list[tuple[str, list[str], str]]:
    """(measure, [strategy, (prospectus,) chosen benchmark, other benchmark], note) as printed.

    Cells are formatted as in the page's Performance table: a benchmark measured against itself
    shows "–", its beta "1.00"; relative measures of the other benchmark are against the chosen one.
    """
    other = STATIC if benchmark == MARKET else MARKET
    short = {key: names[1] for key, names in strategy.BENCHMARKS.items()}
    in_text = {STATIC: f"the {short[STATIC]}", MARKET: short[MARKET]}
    columns = [(scenario, "strategy", benchmark)]
    if prospectus_scenario is not None:
        columns.append((prospectus_scenario, "strategy", prospectus_benchmark or benchmark))
    columns += [(scenario, benchmark, benchmark), (scenario, other, benchmark)]

    def metric(key: str, fmt):
        return [fmt(result["metrics"][name][key]) for result, name, _ in columns]

    def relative(key: str, fmt, itself: str = "–"):
        return [itself if name == against else fmt(result["relative"][against][name][key])
                for result, name, against in columns]

    def end_value(result: dict, name: str) -> str:
        return ex.euros(amount * bt.growth_of_one(result["series"][name]).iloc[-1])

    m, rel = scenario["metrics"]["strategy"], scenario["relative"][benchmark]["strategy"]
    episode = bt.drawdown_episode(scenario["series"]["strategy"])
    notes = ex.measure_notes(m, rel, in_text[benchmark], f"{episode['trough']:%b %Y}")
    pct, num = ex.percent, ex.number
    p_value = rel["Alpha p-value"]
    return [
        (f"Growth of {ex.euros(amount)}", [end_value(result, name) for result, name, _ in columns],
         f"Value at the end of {scenario['run'].index[-1]:%B %Y}, after trading costs."),
        ("Average return p.a.", metric("Average return", pct), notes["Average return p.a."]),
        ("Compound growth p.a.", metric("Compound growth", pct), notes["Compound growth p.a."]),
        ("Volatility p.a.", metric("Volatility", pct), notes["Volatility p.a."]),
        ("Sharpe ratio", metric("Sharpe ratio", num), notes["Sharpe ratio"]),
        ("Alpha p.a.", relative("Alpha", pct), notes["Alpha p.a."]),
        ("Alpha t-statistic", relative("Alpha t-statistic", num),
         f"Newey-West; p-value {num(p_value, 3)}" + (", one test of several." if ex.significant(p_value)
                                                     else ", not significant.")),
        ("Beta", relative("Beta", num, itself="1.00"), notes["Beta"]),
        ("Information ratio", relative("Information ratio", num), notes["Information ratio"]),
        ("Tracking error p.a.", relative("Tracking error", pct), notes["Tracking error p.a."]),
        ("Maximum drawdown", metric("Maximum drawdown", pct), notes["Maximum drawdown"]),
        ("Worst 12 months", metric("Worst 12 months", pct), notes["Worst 12 months"]),
    ]


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------

def _rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round axis values (steps of 1, 2, 2.5 or 5 times a power of ten) covering low..high."""
    span = max(high - low, 1e-9)
    raw = span / count
    power = 10 ** math.floor(math.log10(raw))
    step = min((s * power for s in (1, 2, 2.5, 5, 10) if s * power >= raw - 1e-12), default=10 * power)
    ticks, value = [], math.floor(low / step) * step
    while value <= high + step * 0.5:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _money_tick(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    if value >= 1e3:
        return f"{value / 1e3:,.0f}k"
    return f"{value:,.0f}"


class _Document(FPDF):
    def __init__(self, footer_note: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.core_fonts_encoding = "windows-1252"
        self.set_auto_page_break(False)
        self.set_margins(MARGIN, MARGIN, MARGIN)
        self.footer_note = footer_note

    # -- small drawing helpers
    def color(self, text: str | None = None, fill: str | None = None, draw: str | None = None):
        if text:
            self.set_text_color(*_rgb(text))
        if fill:
            self.set_fill_color(*_rgb(fill))
        if draw:
            self.set_draw_color(*_rgb(draw))

    def font(self, size: float, style: str = "", color: str = INK):
        self.set_font(FONT, style, size)
        self.color(text=color)

    # -- text. Every piece of text goes through width() and _draw(): after each euro sign they leave
    #    EURO_GAP of the font size free, because macOS Preview draws the euro of the core font Helvetica
    #    wider than its standard width and would otherwise let it touch the next character.
    def width(self, text: str) -> float:
        text = pdf_text(text)
        return self.get_string_width(text) + text.count("€") * EURO_GAP * self.font_size

    def _draw(self, x: float, baseline: float, text: str) -> float:
        """Draw one line of (already printable) text from x; returns the x after it."""
        parts = text.split("€")
        for i, part in enumerate(parts):
            piece = part + ("€" if i < len(parts) - 1 else "")
            if piece:
                self.text(x, baseline, piece)
                x += self.get_string_width(piece) + (EURO_GAP * self.font_size if piece.endswith("€") else 0.0)
        return x

    def write_at(self, x: float, y: float, text: str, size: float, style: str = "", color: str = INK,
                 align: str = "L", width: float = 0.0, link: str = "") -> float:
        """One line of text whose top is at y; align R and C place it inside `width` from x. Returns its right end."""
        self.font(size, style, color)
        text = pdf_text(text)
        w = self.width(text)
        if align == "R":
            x = x + width - w
        elif align == "C":
            x = x + (width - w) / 2
        end = self._draw(x, y + size * BASELINE, text)
        if link:
            self.link(x, y, w, size * 0.42, link)
        return end

    def paragraph(self, x: float, y: float, width: float, text: str | list[tuple[str, str, str]], size: float,
                  style: str = "", color: str = INK, line: float | None = None) -> float:
        """Text wrapped at `width`, left-aligned, from y; returns the y below it.

        `text` is a string, or a list of runs (text, style, colour) set one after another.
        """
        runs = [(text, style, color)] if isinstance(text, str) else text
        words = [(word, run_style, run_color) for run_text, run_style, run_color in runs
                 for word in pdf_text(run_text).split()]
        line = line or size * 0.47
        lines, current, used = [], [], 0.0
        for word, word_style, word_color in words:
            self.font(size, word_style)
            gap = self.get_string_width(" ") if current else 0.0
            w = self.width(word)
            if current and used + gap + w > width:
                lines.append(current)
                current, used, gap = [], 0.0, 0.0
            current.append((word, word_style, word_color))
            used += gap + w
        if current:
            lines.append(current)
        for n, words_in_line in enumerate(lines):
            cursor, baseline = x, y + n * line + size * BASELINE
            groups = []                                # neighbouring words of the same style drawn together
            for word, word_style, word_color in words_in_line:
                if groups and groups[-1][1:] == (word_style, word_color):
                    groups[-1][0] += " " + word
                else:
                    groups.append([(" " if groups else "") + word, word_style, word_color])
            for piece, piece_style, piece_color in groups:
                self.font(size, piece_style, piece_color)
                cursor = self._draw(cursor, baseline, piece)
        return y + len(lines) * line

    def hline(self, y: float, x0: float = MARGIN, x1: float = PAGE_W - MARGIN, color: str = LINE, width=0.2):
        self.color(draw=color)
        self.set_line_width(width)
        self.line(x0, y, x1, y)

    def heading(self, y: float, title: str, note: str = "") -> float:
        self.write_at(MARGIN, y, title, 10.5, "B", INK)
        if note:
            self.write_at(MARGIN, y + 0.6, note, 7, "", INK_3, align="R", width=WIDTH)
        return y + 6.0

    def footer(self):
        self.hline(FOOTER_TOP, color=LINE_2)
        y = FOOTER_TOP + 1.8
        self.write_at(MARGIN, y, DISCLAIMER, 6.4, "", INK_2)
        self.write_at(MARGIN, y + 3.4, FOOTER_SOURCES, 6.4, "", INK_3)
        end = self.write_at(MARGIN, y + 6.8, f"{strategy.NAME} · {self.footer_note} · ", 6.4, "", INK_3)
        self.write_at(end, y + 6.8, f"Code: {strategy.REPO_URL}", 6.4, "", BRAND, link=strategy.REPO_URL)
        self.write_at(MARGIN, y + 6.8, f"Page {self.page_no()} of {PAGES}", 6.4, "", INK_3, align="R", width=WIDTH)


def build_factsheet(scenario: dict, *, settings: dict, prospectus: dict, amount: float = 10_000,
                    prospectus_scenario: dict | None = None, savings_plan: SavingsPlan | None = None,
                    generated: dt.date | None = None, app_url: str = "", data_note: str = "") -> bytes:
    """The factsheet of one scenario as PDF bytes (A4, at most two pages).

    scenario             backtest.evaluate_scenario(...) for the settings shown (the page's `run`)
    settings             the page's settings: stage, months, keep, band, cost, period (pair of month labels
                         such as "Oct 2006"), benchmark, at60, at65 (the page's `settings`)
    prospectus           the same keys with the prospectus values (the page's `PROSPECTUS`)
    amount               the amount invested at the start (sidebar), for the growth chart
    prospectus_scenario  evaluate_scenario for the prospectus settings (the page's `base`); with a changed
                         scenario it adds a "Prospectus" column and, over the same period, a dashed line
    savings_plan         the Savings plan tab's results, or None to leave the savings plan out
    generated            date printed as "generated" (default: today)
    app_url              link to the deployed app, printed in the footer if given
    data_note            one line on the market data used, e.g. which saved copy
    """
    generated = generated or dt.date.today()
    changes = changed_settings(settings, prospectus)
    facts = scenario_facts(settings, prospectus)
    bench = settings["benchmark"]
    other = STATIC if bench == MARKET else MARKET
    short = {key: names[1] for key, names in strategy.BENCHMARKS.items()}
    in_text = {STATIC: f"the {short[STATIC]}", MARKET: short[MARKET]}
    series, sim = scenario["series"], scenario["run"]
    m, b = scenario["metrics"]["strategy"], scenario["metrics"][bench]
    period_text = f"{settings['period'][0]} – {settings['period'][1]}"
    base = prospectus_scenario if changes else None

    footer_note = f"{strategy.GROUP_NAME} · {strategy.COURSE} · generated {generated:%d %B %Y}"
    if app_url:
        footer_note += f" · app: {app_url}"
    pdf = _Document(footer_note)
    pdf.set_title(f"{strategy.NAME} - factsheet")
    pdf.set_author(f"{strategy.GROUP_NAME}, {strategy.COURSE}")
    pdf.set_creator("factsheet.py (fpdf2)")
    pdf.set_creation_date(dt.datetime.combine(generated, dt.time(12), tzinfo=dt.timezone.utc))
    pdf.add_page()

    # ---------------------------------------------------------------- header band
    pdf.color(fill=BRAND)
    pdf.rect(0, 0, PAGE_W, 27, style="F")
    pdf.write_at(MARGIN, 6.5, strategy.NAME, 18, "B", "#FFFFFF")
    ident = "Backtest · four building blocks · " + strategy.CURRENCY + " · monthly data"
    pdf.write_at(MARGIN, 15.0, ident, 7.5, "", BRAND_LINE)
    pdf.write_at(MARGIN, 19.6, ex.tagline(settings["months"], settings["keep"]), 8.6, "", "#FFFFFF")
    right = PAGE_W - MARGIN - 70
    pdf.set_char_spacing(0.8)
    pdf.write_at(right, 6.8, "FACTSHEET", 7, "B", BRAND_LINE, align="R", width=70)
    pdf.set_char_spacing(0)
    pdf.write_at(right, 11.4, f"{strategy.GROUP_NAME} · {strategy.COURSE}", 7.5, "", "#FFFFFF", align="R", width=70)
    pdf.write_at(right, 15.0, f"Generated {generated:%d %B %Y}", 7.5, "", BRAND_LINE, align="R", width=70)

    # ---------------------------------------------------------------- badge and settings
    y = 31.0
    if changes:
        badge = f"Custom scenario · {ex.count(len(changes), 'change')}"
        fill, border, dot, ink = BRAND_TINT, BRAND_LINE, BRAND, BRAND
    else:
        badge, fill, border, dot, ink = "Prospectus settings", "#FFFFFF", LINE_2, POS, INK
    pdf.font(8, "B")
    badge_w = pdf.width(badge) + 9
    pdf.color(fill=fill, draw=border)
    pdf.set_line_width(0.25)
    pdf.rect(MARGIN, y, badge_w, 6.2, style="DF", round_corners=True, corner_radius=1.2)
    pdf.color(fill=dot)
    pdf.circle(MARGIN + 3.3, y + 3.1, 1.0, style="F")
    pdf.write_at(MARGIN + 5.6, y + 1.45, badge, 8, "B", ink)
    note = ("Changed settings show the prospectus value underneath." if changes else
            "The settings of the investor prospectus.")
    pdf.write_at(MARGIN + badge_w + 3, y + 1.7, note, 7, "", INK_3)

    y += 8.8
    weights = [1.25, 1.2, 1.35, 0.95, 0.9, 0.85]
    widths = [WIDTH * w / sum(weights) for w in weights]
    pdf.hline(y, color=LINE_2)
    pdf.hline(y + 14.0, color=LINE_2)
    x = MARGIN
    for (label, value, changed, was), w in zip(facts, widths):
        if x > MARGIN:
            pdf.color(draw=LINE)
            pdf.set_line_width(0.2)
            pdf.line(x, y + 1.5, x, y + 12.5)
        pad = 0 if x == MARGIN else 2.6
        pdf.set_char_spacing(0.5)
        pdf.write_at(x + pad, y + 2.0, label.upper(), 5.8, "B", INK_3)
        pdf.set_char_spacing(0)
        pdf.write_at(x + pad, y + 5.4, value, 8.4, "B" if changed else "", BRAND if changed else INK)
        if changed:
            pdf.write_at(x + pad, y + 9.3, was, 6.3, "", BRAND)
        x += w
    y += 18.0

    # ---------------------------------------------------------------- the answer
    headline, detail = ex.verdict(m, b, in_text[bench])
    wealth = bt.growth_of_one(series)
    growth = {key: scenario["metrics"][key]["Compound growth"] for key in series}
    start_label = f"{sim.index[0] - pd.offsets.MonthEnd(1):%B %Y}"
    line1, line2 = ex.money_sentences(amount=amount, start=start_label, end=f"{sim.index[-1]:%B %Y}",
                                      values={key: amount * wealth[key].iloc[-1] for key in series}, growth=growth,
                                      names={STATIC: short[STATIC], MARKET: short[MARKET]})
    y = pdf.paragraph(MARGIN, y, WIDTH, headline, 11.5, "B", INK, line=5.4)
    y = pdf.paragraph(MARGIN, y + 1.0, WIDTH, f"{detail} {line1} {line2}", 8.4, "", INK_2, line=4.0)

    # ---------------------------------------------------------------- key figures
    y += 4.0
    y = pdf.heading(y, "Key figures", f"{period_text} · {len(sim)} monthly returns · after trading costs · "
                                      f"against {strategy.BENCHMARKS[bench][0]}")
    rows = key_figure_rows(scenario, bench, amount, base, prospectus["benchmark"])
    header = [("Strategy", "this scenario" if changes else "prospectus settings")]
    if base is not None:
        header.append(("Prospectus", f"against {short[prospectus['benchmark']]}"))
    header += [(short[bench], "chosen benchmark"), (short[other], "second benchmark")]
    label_w, value_w = (37.0, 21.5) if len(header) == 3 else (34.0, 19.5)
    note_w = WIDTH - label_w - value_w * len(header)
    row_h = 4.55
    # header row
    pdf.color(fill=PANEL)
    pdf.rect(MARGIN, y, WIDTH, 8.2, style="F")
    pdf.write_at(MARGIN + 1.5, y + 2.9, "Measure", 7, "B", INK_2)
    for i, (name, sub) in enumerate(header):
        x = MARGIN + label_w + i * value_w
        pdf.write_at(x, y + 1.4, name, 7, "B", BRAND if i == 0 else INK_2, align="R", width=value_w - 1.5)
        pdf.write_at(x, y + 4.6, sub, 5.6, "", INK_3, align="R", width=value_w - 1.5)
    pdf.write_at(MARGIN + label_w + len(header) * value_w + 3, y + 2.9, "What it means", 7, "B", INK_2)
    y += 8.2
    top = y
    pdf.color(fill=BRAND_TINT)
    pdf.rect(MARGIN + label_w, top, value_w, row_h * len(rows), style="F")
    for label, values, note in rows:
        pdf.write_at(MARGIN + 1.5, y + 1.2, label, 7.4, "", INK)
        for i, value in enumerate(values):
            pdf.write_at(MARGIN + label_w + i * value_w, y + 1.2, value, 7.4, "B" if i == 0 else "",
                         BRAND if i == 0 else INK, align="R", width=value_w - 1.5)
        size = 6.3
        pdf.font(size)
        while pdf.width(note) > note_w - 4 and size > 5.4:
            size -= 0.1
            pdf.font(size)
        pdf.write_at(MARGIN + label_w + len(header) * value_w + 3, y + 1.4, note, size, "", INK_3)
        y += row_h
        pdf.hline(y, color=LINE, width=0.15)
    if changes and base is not None:
        same = base["run"].index.equals(sim.index)
        foot = ("The prospectus column shows the prospectus settings" + ("" if same else " over the prospectus period")
                + f", measured against {in_text[prospectus['benchmark']]}.")
    else:
        foot = (f"Average return is arithmetic (12 × the mean monthly return). Risk-free rate: 3-month euro rate, "
                f"{ex.percent(scenario['rf_average'])} a year on average. Differences are calculated before rounding.")
    y = pdf.paragraph(MARGIN, y + 1.2, WIDTH, foot, 6.4, "", INK_3, line=3.0)

    # ---------------------------------------------------------------- growth chart and equity share
    y += 4.0
    title = f"Growth of a one-off {ex.euros(amount)}"
    y = pdf.heading(y, title, f"After trading costs, before fund costs and taxes · {period_text}")
    lines = {strategy.NAME: (wealth["strategy"] * amount, STRATEGY_COLOR, 0.55, False),
             short[bench]: (wealth[bench] * amount, SERIES_COLOR[bench], 0.4, False),
             short[other]: (wealth[other] * amount, SERIES_COLOR[other], 0.3, False)}
    if base is not None and base["run"].index.equals(sim.index) and not base["run"]["net"].equals(sim["net"]):
        lines["Prospectus settings"] = (bt.growth_of_one(base["series"]["strategy"]) * amount, STRATEGY_COLOR, 0.4, True)
    y = _legend(pdf, y, lines)
    share_h = 12.0
    chart_bottom = FOOTER_TOP - 4.0 - share_h - 10.5
    _growth_chart(pdf, MARGIN, y + 1.0, WIDTH, chart_bottom - y - 1.0, lines)
    trading = scenario["trading"]
    stat = (f"average {ex.percent(trading['average_equity_share'], 0)} · trend down in "
            f"{ex.percent(trading['share_of_months_trend_down'], 0)} of the months · "
            f"{ex.count(trading['trades'], 'trade')}")
    _share_strip(pdf, MARGIN, chart_bottom + 2.0, WIDTH, share_h, sim["equity_share"], stat)

    # ---------------------------------------------------------------- page 2: savings plan, rule, data
    pdf.add_page()
    y = MARGIN
    pdf.write_at(MARGIN, y, strategy.NAME, 8, "B", BRAND)
    pdf.write_at(MARGIN, y, f"{'Custom scenario' if changes else 'Prospectus settings'} · {period_text}", 7,
                 "", INK_3, align="R", width=WIDTH)
    pdf.hline(y + 5.0, color=LINE_2)
    y += 9.0
    if savings_plan is not None:
        y = _plan_section(pdf, y, savings_plan)
        y += 6.0
    y = _rule_section(pdf, y, settings, trading, scenario)
    y += 6.0
    _data_section(pdf, y, data_note)
    return bytes(pdf.output())


# --------------------------------------------------------------------------
# Parts of the document
# --------------------------------------------------------------------------

def _legend(pdf: _Document, y: float, lines: dict) -> float:
    x = MARGIN
    for name, (values, color, width, dashed) in lines.items():
        pdf.color(draw=color)
        pdf.set_line_width(0.6 if not dashed else 0.45)
        if dashed:
            pdf.set_dash_pattern(dash=1.0, gap=0.7)
        pdf.line(x, y + 1.9, x + 5, y + 1.9)
        pdf.set_dash_pattern()
        x = pdf.write_at(x + 6.5, y + 0.4, f"{name}  ", 7.2, "", INK_2)
        x = pdf.write_at(x, y + 0.4, ex.euros(values.iloc[-1]), 7.2, "B", INK) + 6
    return y + 4.5


def _growth_chart(pdf: _Document, x0: float, y0: float, width: float, height: float, lines: dict):
    """Lines of wealth over time with a left value axis, year labels and an end label per line."""
    axis_w, label_w = 9.0, 19.0
    left, right = x0 + axis_w, x0 + width - label_w
    top, bottom = y0 + 2.0, y0 + height - 5.0
    frame = pd.DataFrame({name: values for name, (values, *_) in lines.items()})
    high = float(frame.max().max()) * 1.04             # zero-based, as on the page; room above the highest line
    ticks = [tick for tick in _nice_ticks(0.0, high) if tick <= high]
    n = len(frame) - 1
    xs = [left + (right - left) * i / max(n, 1) for i in range(n + 1)]
    to_y = lambda v: bottom - (bottom - top) * float(v) / high

    for tick in ticks:                                  # grid and value labels
        yy = to_y(tick)
        pdf.hline(yy, left, right, color=LINE if tick else LINE_2, width=0.15 if tick else 0.25)
        pdf.write_at(x0, yy - 1.2, _money_tick(tick), 6.3, "", INK_3, align="R", width=axis_w - 1.5)

    years = sorted({d.year for d in frame.index[1:]})
    step = 1 if len(years) <= 11 else 2 if len(years) <= 22 else 5
    for i, day in enumerate(frame.index):              # a label at each (n-th) turn of the year
        if day.month == 12 and i < n and (day.year + 1) % step == 0:
            xx = xs[i]
            pdf.color(draw=LINE_2)
            pdf.set_line_width(0.2)
            pdf.line(xx, bottom, xx, bottom + 1.0)
            pdf.write_at(xx - 6, bottom + 1.6, str(day.year + 1), 6.3, "", INK_3, align="C", width=12)

    strategy_values = frame.iloc[:, 0].to_numpy()
    area = [(left, bottom)] + [(xs[i], to_y(v)) for i, v in enumerate(strategy_values)] + [(right, bottom)]
    pdf.color(fill=STRATEGY_COLOR)
    with pdf.local_context(fill_opacity=0.07):
        pdf.polygon(area, style="F")

    ends = []
    for name, (values, color, width, dashed) in reversed(list(lines.items())):   # the strategy on top
        pdf.color(draw=color)
        pdf.set_line_width(width)
        if dashed:
            pdf.set_dash_pattern(dash=1.2, gap=0.8)
        pdf.polyline([(xs[i], to_y(v)) for i, v in enumerate(values.to_numpy())])
        pdf.set_dash_pattern()
        if not dashed:
            ends.append([to_y(values.iloc[-1]), ex.euros(values.iloc[-1]), color])
    ends.sort()
    for i in range(1, len(ends)):                      # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 3.0)
    for yy, text, color in ends:
        pdf.color(fill=color)
        pdf.circle(right, min(yy, bottom), 0.55, style="F")
        pdf.write_at(right + 1.6, yy - 1.3, text, 6.6, "B", INK)


def _share_strip(pdf: _Document, x0: float, y0: float, width: float, height: float, share: pd.Series, stat: str):
    """The equity share held in each month, as a stepped area between 0% and 100%."""
    pdf.write_at(x0, y0, "Equity share of the strategy", 8, "B", INK)
    pdf.write_at(x0, y0 + 0.3, stat, 6.8, "", INK_3, align="R", width=width - 19.0)
    axis_w, label_w = 9.0, 19.0
    left, right = x0 + axis_w, x0 + width - label_w
    top, bottom = y0 + 5.0, y0 + 5.0 + height
    for level in (0.0, 0.5, 1.0):
        yy = bottom - (bottom - top) * level
        pdf.hline(yy, left, right, color=LINE_2 if level == 0 else LINE, width=0.15)
        pdf.write_at(x0, yy - 1.1, ex.percent(level, 0), 6.0, "", INK_3, align="R", width=axis_w - 1.5)
    n = len(share)
    xs = [left + (right - left) * i / n for i in range(n + 1)]
    values = share.to_numpy()
    outline = []
    for i, value in enumerate(values):
        yy = bottom - (bottom - top) * float(value)
        outline += [(xs[i], yy), (xs[i + 1], yy)]
    pdf.color(fill=STRATEGY_COLOR)
    with pdf.local_context(fill_opacity=0.16):
        pdf.polygon([(left, bottom)] + outline + [(right, bottom)], style="F")
    pdf.color(draw=STRATEGY_COLOR)
    pdf.set_line_width(0.3)
    pdf.polyline(outline)


def _cells(pdf: _Document, y: float, items: list[tuple[str, str, str]]) -> float:
    """A row of small figure cells: (label, value, note)."""
    w = WIDTH / len(items)
    pdf.color(draw=LINE, fill="#FFFFFF")
    pdf.set_line_width(0.2)
    pdf.rect(MARGIN, y, WIDTH, 15.5, style="D", round_corners=True, corner_radius=1.5)
    for i, (label, value, note) in enumerate(items):
        x = MARGIN + i * w
        if i:
            pdf.line(x, y, x, y + 15.5)
        pdf.write_at(x + 2.5, y + 2.0, label, 6.4, "B", INK_3)
        pdf.write_at(x + 2.5, y + 5.6, value, 10.5, "B", INK)
        pdf.write_at(x + 2.5, y + 11.0, note, 5.9, "", INK_3)
    return y + 15.5


def _plan_section(pdf: _Document, y: float, savings: SavingsPlan) -> float:
    mine = savings.results[sp.LIFECYCLE]
    years = savings.retirement_age - savings.start_age
    y = pdf.heading(y, f"Savings plan: {savings.name}",
                    f"age {savings.start_age} to {savings.retirement_age}, then withdrawals to {savings.end_age} · "
                    "today's euros · after fund costs, before taxes")
    first, second = ex.plan_sentences(mine, years=years, start_age=savings.start_age,
                                      retirement_age=savings.retirement_age, end_age=savings.end_age,
                                      safety=savings.safety, start_capital=savings.start_capital)
    intro = " ".join(part for part in (savings.schedule, savings.assumption and
                                       f"Return assumption: {savings.assumption}.") if part)
    if intro:
        y = pdf.paragraph(MARGIN, y, WIDTH, intro, 7.2, "", INK_3, line=3.4) + 1.0
    y = pdf.paragraph(MARGIN, y, WIDTH, f"{first} {second}", 8.4, "", INK_2, line=4.0) + 2.0
    paid_over = (f"Over {years} years" if mine["paid_in"] > savings.start_capital
                 else f"At the start, age {savings.start_age}")
    y = _cells(pdf, y, [
        ("Paid in", ex.euros(mine["paid_in"]), paid_over),
        (f"Typical outcome at {savings.retirement_age}", ex.euros(mine["wealth_median"]), "Half the paths end higher"),
        ("Weak outcome", ex.euros(mine["wealth_low"]), "1 in 10 paths ends lower"),
        ("Strong outcome", ex.euros(mine["wealth_high"]), "1 in 10 paths ends higher"),
        ("Pension a month", ex.euros(mine["pension_median"]), "From the typical outcome"),
        ("Ends below paid in", ex.percent(mine["probability_below_paid_in"], 1), "Share of simulated paths"),
    ])
    y += 4.0
    names = {sp.LIFECYCLE: sp.VARIANTS[sp.LIFECYCLE], sp.CONSTANT: sp.VARIANTS[sp.CONSTANT],
             sp.STATIC: strategy.BENCHMARKS[STATIC][0], sp.EQUITY: strategy.BENCHMARKS[MARKET][0]}
    header = ["Portfolio", "Weak outcome", "Typical outcome", "Strong outcome", "Ends below paid in", "Lowest point",
              "Withdrawal rate", "Pension, weak", "Pension, typical"]
    rows = [[names[v], ex.euros(r["wealth_low"]), ex.euros(r["wealth_median"]), ex.euros(r["wealth_high"]),
             ex.percent(r["probability_below_paid_in"], 1), lowest_point(r["lowest_ratio_low"]),
             ex.percent(r["safe_rate"], 1), ex.euros(r["pension_low"]), ex.euros(r["pension_median"])]
            for v, r in savings.results.items()]
    first_w = 40.0
    w = (WIDTH - first_w) / (len(header) - 1)
    pdf.color(fill=PANEL)
    pdf.rect(MARGIN, y, WIDTH, 8.0, style="F")
    pdf.write_at(MARGIN + 1.5, y + 2.8, header[0], 6.8, "B", INK_2)
    for i, title in enumerate(header[1:]):
        words = title.split(" ")
        cut = math.ceil(len(words) / 2)
        for j, part in enumerate((" ".join(words[:cut]), " ".join(words[cut:]))):
            pdf.write_at(MARGIN + first_w + i * w, y + 1.2 + j * 3.0, part, 6.4, "B", INK_2, align="R",
                         width=w - 1.5)
    y += 8.0
    for k, row in enumerate(rows):
        if k == 0:
            pdf.color(fill=BRAND_TINT)
            pdf.rect(MARGIN, y, WIDTH, 5.0, style="F")
        color = BRAND if k == 0 else INK if k == 1 else INK_2
        pdf.write_at(MARGIN + 1.5, y + 1.4, row[0], 7.2, "B" if k == 0 else "", color)
        for i, value in enumerate(row[1:]):
            pdf.write_at(MARGIN + first_w + i * w, y + 1.4, value, 7.2, "B" if k == 0 else "", color, align="R",
                         width=w - 1.5)
        y += 5.0
        pdf.hline(y, color=LINE, width=0.15)
    note = (f"{strategy.PLAN_PATHS:,} simulated paths from {strategy.PLAN_BLOCK}-month blocks of the monthly returns "
            f"of {pd.Period(strategy.FIRST_MONTH, 'M'):%b %Y} to {pd.Period(strategy.LAST_MONTH, 'M'):%b %Y}; all "
            "four portfolios see the same draws. Ends below paid in: share of paths that end with less purchasing "
            "power than was paid in. Lowest point: how far the portfolio stood below the money paid in so far at "
            "its worst month-end during the saving years; 1 in 10 paths fell further. Withdrawal rate: the "
            f"first-year share of the capital that lasted to age {savings.end_age} in {savings.safety}% of the "
            "simulated retirements. A range of outcomes under these assumptions, not a forecast.")
    return pdf.paragraph(MARGIN, y + 1.5, WIDTH, note, 6.4, "", INK_3, line=3.0)


def _rule_section(pdf: _Document, y: float, settings: dict, trading: dict, scenario: dict) -> float:
    path = glide_path(settings)
    base_share = path[list(STAGES).index(settings["stage"])][1]
    defensive = bt.defensive_weights()
    y = pdf.heading(y, "The rule", "decided at each month-end, held during the next month")
    if settings["keep"] < 100:
        trend = (f"If the MSCI World (in euros, with dividends) ends a month below its average of the last "
                 f"{settings['months']} month-ends, the equity share for the next month is cut to {settings['keep']}% "
                 f"of the base, here {base_share * settings['keep'] / 100:.0%}. Above the average it returns to the "
                 "base.")
    else:
        trend = "Switched off in this scenario: the equity share stays at the base."
    items = [
        ("Base equity share by age.", f"100% up to age 50, then in a straight line to {path[1][1]:.0%} at 60 and "
                                      f"{path[2][1]:.0%} from 65. Life stage shown: "
                                      f"{STAGES[settings['stage']].lower()}, base {base_share:.0%}."),
        ("Trend filter.", trend),
        ("Defensive part.", f"Whatever is not in equities: {defensive['bund_10y']:.0%} Bund 10Y, "
                            f"{defensive['euro_2y']:.0%} euro government bonds 2Y and {defensive['gold']:.0%} gold, "
                            "all in euros."),
        ("Trading.", f"The equity weight drifts with prices and is reset only when it is more than {settings['band']} "
                     f"percentage points from its target. A reset costs {settings['cost']} bps per euro traded. In "
                     f"the period shown: {ex.count(trading['trades'], 'trade')}, turnover "
                     f"{ex.percent(trading['turnover_per_year'], 0)} a year, trading cost "
                     f"{ex.percent(trading['cost_per_year'])} a year."),
    ]
    for number, (title, text) in enumerate(items, start=1):
        pdf.write_at(MARGIN, y, f"{number}.", 7.8, "B", BRAND)
        y = pdf.paragraph(MARGIN + 5, y, WIDTH - 5, [(title, "B", INK), (text, "", INK_2)], 7.8, line=3.7) + 1.2
    benchmarks = (f"Benchmarks: {strategy.BENCHMARKS[MARKET][0]} ({strategy.BENCHMARKS[MARKET][2].lower()}) and the "
                  f"{strategy.BENCHMARKS[STATIC][0].lower()} ({strategy.BENCHMARKS[STATIC][2].lower()}). "
                  f"Risk-free rate: 3-month euro rate, {ex.percent(scenario['rf_average'])} a year on average.")
    return pdf.paragraph(MARGIN, y + 0.5, WIDTH, benchmarks, 7.2, "", INK_3, line=3.4)


def _data_section(pdf: _Document, y: float, data_note: str) -> float:
    y = pdf.heading(y, "Data and method")
    text = (f"{DATA_SOURCES} Download window {strategy.DATA_START} to {strategy.DATA_END}. The MSCI World series is a "
            f"price index, so a flat {strategy.DIVIDEND_YIELD:.0%} dividend yield is added; bond returns are "
            "approximated from yields with a constant duration and convexity. Average return = 12 × the mean monthly "
            "return; volatility = the standard deviation × the square root of 12; Sharpe ratio = annualised return "
            "above the risk-free rate ÷ volatility; alpha and beta from regressing the return above the risk-free "
            "rate on the benchmark's, with Newey-West t-statistics (4 lags); information ratio = annualised return "
            "above the benchmark ÷ tracking error; drawdowns at month-ends, from the value at the start of the "
            "period. The rule was chosen after comparing variants on the same data, which flatters the backtest.")
    if data_note:
        text += f" {data_note}"
    return pdf.paragraph(MARGIN, y, WIDTH, text, 7.2, "", INK_2, line=3.4)
