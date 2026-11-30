"""PDF factsheet of the scenario shown on the page: two A4 pages, drawn with fpdf2.

Page 1: who the product is for, the settings, four headline figures, the verdict, the growth chart,
the drawdown chart and the key figures. Page 2: the savings plan, the rule with the glide path, the
stress periods, and data and method.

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

import numpy as np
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
SLATE = "#2E4150"                     # table heads, as in the prospectus tables
POS, NEG = "#13733B", "#B3261E"
STRATEGY_COLOR = "#2A4BDE"
SERIES_COLOR = {MARKET: "#F47230", STATIC: "#00B894"}      # orange is MSCI World, green the 75/25 mix
PLAN_COLOR = {sp.LIFECYCLE: STRATEGY_COLOR, sp.EQUITY: SERIES_COLOR[MARKET], sp.STATIC: SERIES_COLOR[STATIC]}

PAGE_W, PAGE_H, MARGIN = 210.0, 297.0, 14.0
WIDTH = PAGE_W - 2 * MARGIN
FOOTER_TOP = PAGE_H - 15.0
BAND_H = 33.0                         # height of the navy band at the top of page 1
FONT = "Helvetica"
BASELINE = 0.316                      # baseline below the top of a line, in mm per point of font size
PAGES = 2                             # the factsheet always has two pages
EURO_GAP = 0.15                       # extra room after a euro sign, in font sizes (see _Document.width)

DATA_SOURCES = ("MSCI World price index, gold future and EUR/USD from Yahoo Finance; Bund 10Y yield from FRED; "
                "euro government yields and 3-month Euribor from the ECB Data Portal. Monthly, in euros.")
DISCLAIMER = ("Backtest, not a forecast; past performance is not a reliable indicator of future results. "
              "Before fund costs and taxes. A university project, not investment advice.")


@dataclass
class SavingsPlan:
    """The savings plan as the Savings plan tab shows it.

    results         plan.VARIANTS key -> result of plan.simulate_plan (the tab's `results`)
    name            the plan chosen, e.g. "Plan B: 200 € rising to 500 €" or "Own plan"
    schedule        the amounts in words (explain.schedule_text), shown under the name
    assumption      the return assumption in words, as in the tab's chart heading
    history         plan variant -> result of plan.historical_plan: the last 20 years as this plan (the tab's
                    "How it went"), or None to leave that sentence out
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
    history: dict | None = None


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
    return ex.below_paid_in(ratio)


def key_figure_rows(scenario: dict, benchmark: str, prospectus_scenario: dict | None = None,
                    prospectus_benchmark: str | None = None) -> list[tuple[str, list[str], str]]:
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

    m, rel = scenario["metrics"]["strategy"], scenario["relative"][benchmark]["strategy"]
    episode = bt.drawdown_episode(scenario["series"]["strategy"])
    notes = ex.measure_notes(m, rel, in_text[benchmark], f"{episode['trough']:%b %Y}")
    pct, num = ex.percent, ex.number
    alpha_note = (notes["Alpha p.a."].rstrip(".") +
                  f" (t {num(rel['Alpha t-statistic'])}, p {num(rel['Alpha p-value'], 3)}).")
    return [
        ("Average return p.a.", metric("Average return", pct), notes["Average return p.a."]),
        ("Volatility p.a.", metric("Volatility", pct), notes["Volatility p.a."]),
        ("Sharpe ratio", metric("Sharpe ratio", num), notes["Sharpe ratio"]),
        ("Alpha p.a.", relative("Alpha", pct), alpha_note),
        ("Information ratio", relative("Information ratio", num), notes["Information ratio"]),
        ("Beta", relative("Beta", num, itself="1.00"), notes["Beta"]),
        ("Compound growth p.a.", metric("Compound growth", pct), notes["Compound growth p.a."]),
        ("Maximum drawdown", metric("Maximum drawdown", pct), notes["Maximum drawdown"]),
    ]


def period_label(first: str, last: str) -> str:
    """"2008-01", "2008-12" -> "Jan – Dec 2008"; across years "Aug 2015 – Feb 2016"."""
    a, b = pd.Period(first, "M"), pd.Period(last, "M")
    return f"{a:%b} – {b:%b %Y}" if a.year == b.year else f"{a:%b %Y} – {b:%b %Y}"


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
        self.reached: dict[int, float] = {}            # page -> lowest y a section ended at (read by the tests)

    def mark(self, y: float) -> float:
        """Remember how far down the page the content reaches."""
        self.reached[self.page_no()] = max(self.reached.get(self.page_no(), 0.0), y)
        return y

    # -- small drawing helpers
    def color(self, text: str | None = None, fill: str | None = None, draw: str | None = None):
        if text:
            self.set_text_color(*_rgb(text))
        if fill:
            self.set_fill_color(*_rgb(fill))
        if draw:
            self.set_draw_color(*_rgb(draw))

    def font(self, size: float, style: str = "", color: str = INK, family: str = FONT):
        self.set_font(family, style, size)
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
                 align: str = "L", width: float = 0.0, link: str = "", family: str = FONT) -> float:
        """One line of text whose top is at y; align R and C place it inside `width` from x. Returns its right end."""
        self.font(size, style, color, family)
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

    def fitted(self, x: float, y: float, text: str, size: float, room: float, style: str = "", color: str = INK,
               align: str = "L", smallest: float = 5.0) -> float:
        """write_at inside `room` millimetres: the font shrinks until the text fits (down to `smallest`)."""
        self.font(size, style)
        while self.width(text) > room and size > smallest:
            size -= 0.1
            self.font(size, style)
        return self.write_at(x, y, text, size, style, color, align, room)

    def lines_of(self, width: float, text: str | list[tuple[str, str, str]], size: float, style: str = "",
                 color: str = INK) -> list[list[tuple[str, str, str]]]:
        """The words of `text` set in lines no wider than `width`; a word is (text, style, colour)."""
        runs = [(text, style, color)] if isinstance(text, str) else text
        words = [(word.replace("\x00", " "), run_style, run_color) for run_text, run_style, run_color in runs
                 for word in pdf_text(run_text).replace(" €", "\x00€").split()]     # an amount keeps its euro sign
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
        return lines

    def paragraph(self, x: float, y: float, width: float, text: str | list[tuple[str, str, str]], size: float,
                  style: str = "", color: str = INK, line: float | None = None) -> float:
        """Text wrapped at `width`, left-aligned, from y; returns the y below it.

        `text` is a string, or a list of runs (text, style, colour) set one after another.
        """
        line = line or size * 0.47
        lines = self.lines_of(width, text, size, style, color)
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

    def heading(self, y: float, title: str, note: str = "", x: float = MARGIN, width: float = WIDTH) -> float:
        """A section heading: navy capitals with a rule underneath and a short note at the right."""
        self.set_char_spacing(0.55)
        end = self.write_at(x, y, title.upper(), 8.4, "B", BRAND)
        self.set_char_spacing(0)
        if note:
            self.fitted(max(end + 4, x), y + 0.5, note, 6.6, x + width - max(end + 4, x), "", INK_3, align="R")
        self.hline(y + 4.6, x, x + width, color=BRAND, width=0.3)
        return y + 6.6

    def footer(self):
        self.hline(FOOTER_TOP, color=LINE_2)
        y = FOOTER_TOP + 2.0
        self.write_at(MARGIN, y, DISCLAIMER, 6.3, "I", BRAND)
        end = self.write_at(MARGIN, y + 4.2, f"{strategy.NAME} · {self.footer_note} · Code: ", 6.3, "", INK_3)
        self.write_at(end, y + 4.2, strategy.REPO_URL.removeprefix("https://"), 6.3, "", BRAND,
                      link=strategy.REPO_URL)
        self.write_at(MARGIN, y + 1.2, f"{self.page_no():02d}", 13, "B", BRAND, align="R", width=WIDTH,
                      family="Times")

    def table(self, y: float, widths: list[float], header: list[str], rows: list[list], *, x: float = MARGIN,
              left: tuple[int, ...] = (0,), strong_col: int | None = None, strong_row: int | None = None,
              row_h: float = 4.7, size: float = 7.0, colors=None) -> float:
        """A table in the style of the prospectus: slate head, white text, light zebra rows.

        header   one text per column; "\\n" sets it on two lines
        rows     cells are texts, or (text, small grey text set after it)
        left     columns that are left-aligned (the others hold numbers and are right-aligned)
        strong_col / strong_row   the column or row of the strategy: tinted and bold
        colors   optional function (row, column) -> colour of that cell's text
        """
        pad = 1.8
        head_h = 8.4 if any("\n" in title for title in header) else 6.0
        starts = [x + sum(widths[:i]) for i in range(len(widths))]
        self.color(fill=SLATE)
        self.rect(x, y, sum(widths), head_h, style="F")
        for i, title in enumerate(header):
            parts = title.split("\n")
            for j, part in enumerate(parts):
                top = y + (head_h - 3.0 * len(parts)) / 2 + 0.25 + 3.0 * j
                self.fitted(starts[i] + pad, top, part, 6.5, widths[i] - 2 * pad, "B", "#FFFFFF",
                            align="L" if i in left else "R")
        y += head_h
        sizes = []
        for i in range(len(widths)):
            fit = size
            for row in rows:
                if isinstance(row[i], tuple):
                    continue
                self.font(fit, "B" if i == strong_col else "")
                while self.width(row[i]) > widths[i] - 2 * pad and fit > 5.0:
                    fit -= 0.1
                    self.font(fit, "B" if i == strong_col else "")
            sizes.append(fit)
        for n, row in enumerate(rows):
            if n == strong_row:
                self.color(fill=BRAND_TINT)
                self.rect(x, y, sum(widths), row_h, style="F")
            elif n % 2:
                self.color(fill=PANEL)
                self.rect(x, y, sum(widths), row_h, style="F")
            if strong_col is not None and n != strong_row:
                self.color(fill=BRAND_TINT)
                self.rect(starts[strong_col], y, widths[strong_col], row_h, style="F")
            for i, cell in enumerate(row):
                text, small = cell if isinstance(cell, tuple) else (cell, "")
                strong = i == strong_col or n == strong_row
                color = (colors(n, i) if colors else None) or (BRAND if strong else INK)
                top = y + (row_h - sizes[i] * 0.36) / 2
                if small:                                   # a name with a small grey addition after it
                    end = self.write_at(starts[i] + pad, top, text, size, "B" if strong else "", color)
                    self.write_at(end + 1.6, top + 0.25, small, size - 1.1, "", INK_3)
                else:
                    self.fitted(starts[i] + pad, top, text, sizes[i], widths[i] - 2 * pad, "B" if strong else "",
                                color, align="L" if i in left else "R")
            y += row_h
        self.hline(y, x, x + sum(widths), color=LINE_2, width=0.2)
        return y

    def tiles(self, y: float, items: list[tuple[str, str, str]], height: float = 16.5, first_w: float = 1.0) -> float:
        """A row of figure tiles: (label, value, note); the first one is tinted."""
        units = first_w + len(items) - 1
        widths = [WIDTH * (first_w if i == 0 else 1.0) / units for i in range(len(items))]
        self.color(fill=BRAND_TINT)
        self.rect(MARGIN, y, widths[0], height, style="F", round_corners=True, corner_radius=1.6)
        self.rect(MARGIN + 2, y, widths[0] - 2, height, style="F")      # square off the tint's right side
        self.color(draw=LINE_2)
        self.set_line_width(0.2)
        self.rect(MARGIN, y, WIDTH, height, style="D", round_corners=True, corner_radius=1.6)
        x = MARGIN
        for i, ((label, value, note), w) in enumerate(zip(items, widths)):
            if i:
                self.color(draw=LINE_2)
                self.line(x, y, x, y + height)
            self.fitted(x + 3, y + 2.6, label, 6.5, w - 5, "", INK_2)
            self.fitted(x + 3, y + 6.0, value, 13, w - 5, "B", BRAND, smallest=9.0)
            self.fitted(x + 3, y + 12.2, note, 6.3, w - 5, "", INK_3)
            x += w
        return y + height


def build_factsheet(scenario: dict, *, settings: dict, prospectus: dict, amount: float = 10_000,
                    prospectus_scenario: dict | None = None, savings_plan: SavingsPlan | None = None,
                    generated: dt.date | None = None, app_url: str = "", data_note: str = "") -> bytes:
    """The factsheet of one scenario as PDF bytes (A4, two pages).

    scenario             backtest.evaluate_scenario(...) for the settings shown (the page's `run`)
    settings             the page's settings: stage, months, keep, band, cost, period (pair of month labels
                         such as "Oct 2006"), benchmark, at60, at65 (the page's `settings`)
    prospectus           the same keys with the prospectus values (the page's `PROSPECTUS`)
    amount               the one-off amount invested at the start, for the headline figure and the growth chart
    prospectus_scenario  evaluate_scenario for the prospectus settings (the page's `base`); with a changed
                         scenario it adds a "Prospectus" column and, over the same period, a dashed line
    savings_plan         the savings plan as the Savings plan tab shows it, or None to leave it out
    generated            date printed as "generated" (default: today)
    app_url              link to the deployed app, printed in the footer if given
    data_note            one line on the market data used, e.g. which saved copy
    """
    return bytes(compose(scenario, settings=settings, prospectus=prospectus, amount=amount,
                         prospectus_scenario=prospectus_scenario, savings_plan=savings_plan, generated=generated,
                         app_url=app_url, data_note=data_note).output())


def compose(scenario: dict, *, settings: dict, prospectus: dict, amount: float = 10_000,
            prospectus_scenario: dict | None = None, savings_plan: SavingsPlan | None = None,
            generated: dt.date | None = None, app_url: str = "", data_note: str = "") -> _Document:
    """The factsheet as a document that is not yet written out (arguments as build_factsheet)."""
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
    scenario_name = "Custom scenario" if changes else "Prospectus settings"

    footer_note = f"{strategy.GROUP_NAME} · {strategy.COURSE}" + (f" · App: {app_url}" if app_url else "")
    pdf = _Document(footer_note)
    pdf.set_title(f"{strategy.NAME} - factsheet")
    pdf.set_author(f"{strategy.GROUP_NAME}, {strategy.COURSE}")
    pdf.set_creator("factsheet.py (fpdf2)")
    pdf.set_creation_date(dt.datetime.combine(generated, dt.time(12), tzinfo=dt.timezone.utc))
    pdf.add_page()

    # ---------------------------------------------------------------- navy band
    pdf.color(fill=BRAND)
    pdf.rect(0, 0, PAGE_W, BAND_H, style="F")
    pdf.write_at(MARGIN, 11.2, strategy.NAME, 19, "B", "#FFFFFF")
    pdf.set_char_spacing(0.7)
    pdf.write_at(MARGIN, 6.6, f"FACTSHEET · BACKTEST · {strategy.CURRENCY} · MONTHLY DATA", 6.4, "B", BRAND_LINE)
    pdf.set_char_spacing(0)
    pdf.write_at(MARGIN, 21.4, ex.tagline(settings["months"], settings["keep"]), 8.6, "", "#FFFFFF")
    right = PAGE_W - MARGIN - 70
    pdf.write_at(right, 15.6, f"{strategy.GROUP_NAME} · {strategy.COURSE}", 8, "B", "#FFFFFF", align="R", width=70)
    pdf.write_at(right, 20.2, f"Generated {generated:%d %B %Y}", 7.2, "", BRAND_LINE, align="R", width=70)

    # ---------------------------------------------------------------- who it is for, settings, headline figures
    y = pdf.paragraph(MARGIN, BAND_H + 5.0, WIDTH, [("Who it is for.", "B", BRAND), (ex.who_for(settings["keep"]), "", INK)],
                      8.6, line=4.2)
    y = _settings_line(pdf, y + 2.2, facts, changes)
    wealth = bt.growth_of_one(series)
    start = sim.index[0] - pd.offsets.MonthEnd(1)
    y = pdf.tiles(y + 2.4, [
        (f"One-off {ex.euros(amount)} from end of {start:%b %Y}", ex.euros(amount * wealth["strategy"].iloc[-1]),
         f"{short[bench]} {ex.euros(amount * wealth[bench].iloc[-1])}"),
        ("Compound growth a year", ex.percent(m["Compound growth"]), f"{short[bench]} {ex.percent(b['Compound growth'])}"),
        ("Maximum drawdown", ex.percent(m["Maximum drawdown"], 1), f"{short[bench]} {ex.percent(b['Maximum drawdown'], 1)}"),
        ("Sharpe ratio", ex.number(m["Sharpe ratio"]), f"{short[bench]} {ex.number(b['Sharpe ratio'])}"),
    ])

    # ---------------------------------------------------------------- the answer
    headline, detail = ex.verdict(m, b, in_text[bench])
    y = pdf.paragraph(MARGIN, y + 4.2, WIDTH, headline, 11, "B", BRAND, line=5.2)
    y = pdf.paragraph(MARGIN, y + 0.8, WIDTH, detail, 8, "", INK_2, line=3.9)

    # ---------------------------------------------------------------- growth and drawdown charts
    rows = key_figure_rows(scenario, bench, base, prospectus["benchmark"])
    row_h = 4.9
    table_h = 6.6 + 6.0 + row_h * len(rows) + 5.5      # heading, table head, rows, footnote
    room = FOOTER_TOP - 3.0 - table_h - 4.0 - (y + 4.5)    # what is left for the two charts with their headings
    growth_h = max(38.0, (room - 2 * 6.6 - 4.5 - 4.0) * 0.62)
    drawdown_h = max(22.0, room - 2 * 6.6 - 4.5 - 4.0 - growth_h)

    y += 4.5
    y = pdf.heading(y, f"Growth of a one-off {ex.euros(amount)}", "after trading costs, before fund costs and taxes")
    lines = {strategy.NAME: (wealth["strategy"] * amount, STRATEGY_COLOR, 0.55, False),
             short[bench]: (wealth[bench] * amount, SERIES_COLOR[bench], 0.4, False),
             short[other]: (wealth[other] * amount, SERIES_COLOR[other], 0.35, False)}
    if base is not None and base["run"].index.equals(sim.index) and not base["run"]["net"].equals(sim["net"]):
        lines["Prospectus settings"] = (bt.growth_of_one(base["series"]["strategy"]) * amount, STRATEGY_COLOR, 0.4, True)
    y = _legend(pdf, y, lines)
    _growth_chart(pdf, MARGIN, y, WIDTH, growth_h, lines)
    y += growth_h + 4.0
    y = pdf.heading(y, "Loss from the previous high", "at month-ends")
    falls = bt.drawdown(series)
    _drawdown_chart(pdf, MARGIN, y - 1.0, WIDTH, drawdown_h,
                    {strategy.NAME: (falls["strategy"], STRATEGY_COLOR, 0.5), short[bench]: (falls[bench], SERIES_COLOR[bench], 0.38),
                     short[other]: (falls[other], SERIES_COLOR[other], 0.32)})
    y += drawdown_h + 3.0

    # ---------------------------------------------------------------- key figures
    y = pdf.heading(y, "Key figures", f"{period_text} · {len(sim)} monthly returns · after trading costs · alpha, beta "
                                      f"and information ratio against {strategy.BENCHMARKS[bench][0]}")
    header = ["Measure", "Strategy"] + (["Prospectus"] if base is not None else []) + [short[bench], short[other],
                                                                                       "What it means"]
    value_w = 21.0 if base is None else 19.0
    widths = [36.0] + [value_w] * (len(header) - 2)
    widths.append(WIDTH - sum(widths))
    y = pdf.table(y, widths, header, [[label, *values, note] for label, values, note in rows],
                  left=(0, len(header) - 1), strong_col=1, row_h=row_h, size=7.2,
                  colors=lambda n, i: INK_3 if i == len(header) - 1 else None)
    if base is not None:
        same = base["run"].index.equals(sim.index)
        foot = ("The prospectus column shows the prospectus settings" + ("" if same else " over the prospectus period")
                + f", measured against {in_text[prospectus['benchmark']]}.")
    else:
        foot = (f"Average return is arithmetic (12 × the mean monthly return). Risk-free rate: 3-month Euribor, "
                f"{ex.percent(scenario['rf_average'])} a year on average. Differences are calculated before rounding.")
    pdf.mark(pdf.paragraph(MARGIN, y + 1.4, WIDTH, foot, 6.3, "", INK_3, line=3.0))

    # ---------------------------------------------------------------- page 2: savings plan, rule, stress, data
    pdf.add_page()
    y = MARGIN
    pdf.write_at(MARGIN, y, strategy.NAME, 8, "B", BRAND)
    pdf.write_at(MARGIN, y, f"{scenario_name} · {period_text}", 7, "", INK_3, align="R", width=WIDTH)
    y += 7.0
    if savings_plan is not None:
        y = _plan_section(pdf, y, savings_plan) + 5.0
    y = _rule_section(pdf, y, settings, scenario["trading"]) + 5.0
    stress = bt.stress_table(series, sim["equity_share"], strategy.STRESS_PERIODS)
    if len(stress):
        y = _stress_section(pdf, y, stress, bench, other, short) + 5.0
    pdf.mark(_data_section(pdf, y, data_note, scenario["rf_average"]))
    return pdf


# --------------------------------------------------------------------------
# Parts of the document
# --------------------------------------------------------------------------

def _settings_line(pdf: _Document, y: float, facts: list, changes: list) -> float:
    """The badge and the settings on one or two lines; a changed setting is blue and names the prospectus value."""
    if changes:
        badge = f"Custom scenario · {ex.count(len(changes), 'change')}"
        fill, border, dot, ink = BRAND_TINT, BRAND_LINE, BRAND, BRAND
    else:
        badge, fill, border, dot, ink = "Prospectus settings", "#FFFFFF", LINE_2, POS, INK
    size, line = 7.2, 5.6
    pdf.font(size, "B")
    badge_w = pdf.width(badge) + 8.5
    pdf.color(fill=fill, draw=border)
    pdf.set_line_width(0.25)
    pdf.rect(MARGIN, y, badge_w, 5.0, style="DF", round_corners=True, corner_radius=2.4)
    pdf.color(fill=dot)
    pdf.circle(MARGIN + 3.0, y + 2.5, 0.9, style="F")
    pdf.write_at(MARGIN + 5.2, y + 1.15, badge, size, "B", ink)
    x, right = MARGIN + badge_w + 3.5, PAGE_W - MARGIN
    for n, (label, value, changed, was) in enumerate(facts):
        pieces = [(f"{label} ", "", INK_3), (value, "B", BRAND if changed else INK)]
        if changed:
            pieces.append((f" ({was})", "", BRAND))
        needed = 0.0
        for piece, style, _ in pieces:
            pdf.font(size, style)
            needed += pdf.width(piece)
        if n and x + 4.0 + needed > right:
            x, y = MARGIN, y + line
        elif n:
            x = pdf.write_at(x + 1.6, y + 1.15, "·", size, "", LINE_2) + 1.6
        for piece, style, color in pieces:
            x = pdf.write_at(x, y + 1.15, piece, size, style, color)
    return y + 5.0


def _legend(pdf: _Document, y: float, lines: dict) -> float:
    x = MARGIN
    for name, (_, color, width, dashed) in lines.items():
        pdf.color(draw=color)
        pdf.set_line_width(0.7 if not dashed else 0.45)
        if dashed:
            pdf.set_dash_pattern(dash=1.0, gap=0.7)
        pdf.line(x, y + 1.7, x + 5, y + 1.7)
        pdf.set_dash_pattern()
        x = pdf.write_at(x + 6.5, y + 0.3, name, 6.8, "", INK_2) + 6
    return y + 4.5


def _year_axis(pdf: _Document, index: pd.DatetimeIndex, xs: list[float], y: float):
    """A year label under each (n-th) turn of the year."""
    n = len(index) - 1
    years = sorted({d.year for d in index[1:]})
    step = 1 if len(years) <= 11 else 2 if len(years) <= 22 else 5
    for i, day in enumerate(index):
        if day.month == 12 and i < n and (day.year + 1) % step == 0:
            pdf.color(draw=LINE_2)
            pdf.set_line_width(0.2)
            pdf.line(xs[i], y, xs[i], y + 1.0)
            pdf.write_at(xs[i] - 6, y + 1.5, str(day.year + 1), 6.2, "", INK_3, align="C", width=12)


def _growth_chart(pdf: _Document, x0: float, y0: float, width: float, height: float, lines: dict):
    """Lines of wealth over time with a left value axis, year labels and an end label per line."""
    axis_w, label_w = 9.0, 17.0
    left, right = x0 + axis_w, x0 + width - label_w
    top, bottom = y0 + 2.0, y0 + height - 4.5
    frame = pd.DataFrame({name: values for name, (values, *_) in lines.items()})
    high = float(frame.max().max()) * 1.04             # zero-based, as on the page; room above the highest line
    ticks = [tick for tick in _nice_ticks(0.0, high) if tick <= high]
    n = len(frame) - 1
    xs = [left + (right - left) * i / max(n, 1) for i in range(n + 1)]
    to_y = lambda v: bottom - (bottom - top) * float(v) / high

    for tick in ticks:                                  # grid and value labels
        yy = to_y(tick)
        pdf.hline(yy, left, right, color=LINE if tick else LINE_2, width=0.15 if tick else 0.25)
        pdf.write_at(x0, yy - 1.2, _money_tick(tick), 6.2, "", INK_3, align="R", width=axis_w - 1.5)
    _year_axis(pdf, frame.index, xs, bottom)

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
            ends.append([to_y(values.iloc[-1]), to_y(values.iloc[-1]), ex.euros(values.iloc[-1]), color])
    ends.sort()
    for i in range(1, len(ends)):                      # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 3.0)
    for label_y, point_y, text, color in ends:
        pdf.color(fill=color)
        pdf.circle(right, point_y, 0.6, style="F")
        pdf.write_at(right + 1.6, label_y - 1.2, text, 6.6, "B", color)


def _drawdown_chart(pdf: _Document, x0: float, y0: float, width: float, height: float, lines: dict):
    """The fall of each series from its previous high: 0% at the top, the deepest fall at the bottom."""
    axis_w, label_w = 9.0, 17.0
    left, right = x0 + axis_w, x0 + width - label_w
    top, bottom = y0 + 2.5, y0 + height - 4.5
    frame = pd.DataFrame({name: values for name, (values, *_) in lines.items()})
    deepest = min(float(frame.min().min()), -0.01)
    step = 0.05 if deepest > -0.2 else 0.1 if deepest > -0.4 else 0.25
    low = -math.ceil(-deepest / step - 1e-9) * step
    n = len(frame) - 1
    xs = [left + (right - left) * i / max(n, 1) for i in range(n + 1)]
    to_y = lambda v: top + (bottom - top) * float(v) / low
    level = 0.0
    while level >= low - 1e-9:
        yy = to_y(level)
        pdf.hline(yy, left, right, color=LINE_2 if level == 0 else LINE, width=0.25 if level == 0 else 0.15)
        pdf.write_at(x0, yy - 1.2, ex.percent(level, 0), 6.2, "", INK_3, align="R", width=axis_w - 1.5)
        level -= step
    _year_axis(pdf, frame.index, xs, bottom)
    for name, (values, color, width) in reversed(list(lines.items())):         # the strategy on top
        pdf.color(draw=color)
        pdf.set_line_width(width)
        pdf.polyline([(xs[i], to_y(v)) for i, v in enumerate(values.to_numpy())])
    ends = sorted([to_y(values.min()), ex.percent(values.min(), 1), color] for values, color, _ in lines.values())
    for i in range(1, len(ends)):                      # the deepest fall of each line, at the right
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 3.0)
    for yy, text, color in ends:
        pdf.write_at(right + 1.6, yy - 1.2, text, 6.6, "B", color)


def _plan_section(pdf: _Document, y: float, savings: SavingsPlan) -> float:
    mine = savings.results[sp.LIFECYCLE]
    years = savings.retirement_age - savings.start_age
    y = pdf.heading(y, f"Savings plan: {savings.name}",
                    f"age {savings.start_age} to {savings.retirement_age}, then withdrawals to {savings.end_age} · "
                    "today's euros · after fund costs, before taxes")
    _, second = ex.plan_sentences(mine, years=years, start_age=savings.start_age,
                                  retirement_age=savings.retirement_age, end_age=savings.end_age,
                                  safety=savings.safety, start_capital=savings.start_capital)
    y = pdf.paragraph(MARGIN, y, WIDTH, " ".join(part for part in (savings.schedule, second) if part), 7.8, "",
                      INK_2, line=3.7) + 2.0
    only_capital = mine["paid_in"] <= savings.start_capital
    y = pdf.tiles(y, [
        ("Paid in at the start" if only_capital else f"Paid in over {years} years", ex.euros(mine["paid_in"]),
         f"{_money_tick(mine['paid_real_path'][-1])} in today's euros"),
        (f"Typical outcome at {savings.retirement_age}", ex.euros(mine["wealth_median"]), "Half the paths end higher"),
        ("Weak outcome", ex.euros(mine["wealth_low"]), "1 in 10 paths ends lower"),
        ("Strong outcome", ex.euros(mine["wealth_high"]), "1 in 10 paths ends higher"),
        ("Pension a month", ex.euros(mine["pension_median"]), f"From the typical outcome, to {savings.end_age}"),
    ], height=16.0, first_w=1.15)

    names = {sp.LIFECYCLE: sp.VARIANTS[sp.LIFECYCLE], sp.CONSTANT: sp.VARIANTS[sp.CONSTANT],
             sp.STATIC: strategy.BENCHMARKS[STATIC][0], sp.EQUITY: strategy.BENCHMARKS[MARKET][0]}
    y = pdf.paragraph(MARGIN, y + 3.2, WIDTH, [
        (f"Value at age {savings.retirement_age} in three portfolios.", "B", BRAND),
        ("Bar: 8 of 10 simulated paths end inside it. Dot: the typical outcome. Dashed line: the "
         f"{_money_tick(mine['paid_real_path'][-1])} paid in, in today's euros.", "", INK_3)], 7.0, line=3.4)
    y = _range_chart(pdf, y + 0.5, {names[v]: (savings.results[v], PLAN_COLOR[v])
                                    for v in (sp.LIFECYCLE, sp.EQUITY, sp.STATIC)},
                     float(mine["paid_real_path"][-1]))

    header = ["Portfolio", "Weak\noutcome", "Typical\noutcome", "Strong\noutcome", "Ends below\npaid in",
              "Lowest\npoint", "Withdrawal\nrate", "Pension,\nweak", "Pension,\ntypical"]
    rows = [[names[v], ex.euros(r["wealth_low"]), ex.euros(r["wealth_median"]), ex.euros(r["wealth_high"]),
             ex.percent(r["probability_below_paid_in"], 1), lowest_point(r["lowest_ratio_low"]),
             ex.percent(r["safe_rate"], 1), ex.euros(r["pension_low"]), ex.euros(r["pension_median"])]
            for v, r in savings.results.items()]
    first_w = 42.0
    y = pdf.table(y + 2.0, [first_w] + [(WIDTH - first_w) / 8] * 8, header, rows, strong_row=0, row_h=4.6)
    note = (f"{strategy.PLAN_PATHS:,} simulated paths from {strategy.PLAN_BLOCK}-month blocks of the monthly returns "
            f"of {pd.Period(strategy.FIRST_MONTH, 'M'):%b %Y} to {pd.Period(strategy.LAST_MONTH, 'M'):%b %Y}"
            + (f", with {savings.assumption}" if savings.assumption else "") +
            ". Lowest point: how far the portfolio stood below the money paid in at its worst month-end while "
            f"saving; 1 in 10 paths fell further. Withdrawal rate: the first-year share of the capital that lasted "
            f"to age {savings.end_age} in {savings.safety}% of the simulated retirements. A range of outcomes "
            "under these assumptions, not a forecast.")
    y = pdf.paragraph(MARGIN, y + 1.4, WIDTH, note, 6.3, "", INK_3, line=3.0)
    if savings.history:
        y = pdf.paragraph(MARGIN, y + 1.6, WIDTH, _history_runs(savings.history), 7.4, line=3.6)
    return y


def _history_runs(history: dict) -> list[tuple[str, str, str]]:
    """The last years as this savings plan, with the returns as they were: end value and lowest point."""
    own, market, static = history[sp.LIFECYCLE], history[sp.EQUITY], history[sp.STATIC]
    short = {key: names[1] for key, names in strategy.BENCHMARKS.items()}
    years = len(own["value"]) // 12
    return [
        (f"The last {years} years as this plan, with the returns as they were:", "B", BRAND),
        (f"{ex.euros(own['paid_in'][-1])} paid in became", "", INK_2),
        (ex.euros(own["end_value"]), "B", INK),
        (f"in the strategy, {ex.euros(market['end_value'])} in {short[MARKET]} and {ex.euros(static['end_value'])} "
         f"in the {short[STATIC]}. Lowest point against the money paid in: strategy", "", INK_2),
        (lowest_point(own["lowest_ratio"]) + ",", "B", INK),
        (f"{short[MARKET]} {lowest_point(market['lowest_ratio'])}, {short[STATIC]} "
         f"{lowest_point(static['lowest_ratio'])}.", "", INK_2),
    ]


def _range_chart(pdf: _Document, y0: float, rows: dict, paid_in: float) -> float:
    """One bar per portfolio from the weak to the strong outcome, with a dot at the typical one."""
    label_w, row_h = 40.0, 7.6
    left, right = MARGIN + label_w, PAGE_W - MARGIN - 12.0
    high = max(result["wealth_high"] for result, _ in rows.values()) * 1.04
    ticks = [tick for tick in _nice_ticks(0.0, high) if tick <= high]
    to_x = lambda v: left + (right - left) * float(v) / high
    bottom = y0 + row_h * len(rows) + 1.0
    for tick in ticks:
        pdf.color(draw=LINE if tick else LINE_2)
        pdf.set_line_width(0.15 if tick else 0.25)
        pdf.line(to_x(tick), y0, to_x(tick), bottom)
        pdf.write_at(to_x(tick) - 8, bottom + 1.0, _money_tick(tick), 6.2, "", INK_3, align="C", width=16)
    pdf.color(draw=INK_3)                              # the money paid in, in today's purchasing power
    pdf.set_line_width(0.25)
    pdf.set_dash_pattern(dash=0.9, gap=0.7)
    pdf.line(to_x(paid_in), y0, to_x(paid_in), bottom)
    pdf.set_dash_pattern()
    for n, (name, (result, color)) in enumerate(rows.items()):
        mid = y0 + row_h * n + 3.6
        low, typical, top = to_x(result["wealth_low"]), to_x(result["wealth_median"]), to_x(result["wealth_high"])
        pdf.write_at(MARGIN, mid - 1.3, name, 6.8, "B" if n == 0 else "", BRAND if n == 0 else INK_2, align="R",
                     width=label_w - 3.0)
        pdf.color(fill=color)
        with pdf.local_context(fill_opacity=0.28):
            pdf.rect(low, mid - 1.3, top - low, 2.6, style="F", round_corners=True, corner_radius=1.3)
        pdf.color(draw=color)
        pdf.set_line_width(0.5)
        pdf.line(low, mid, top, mid)
        pdf.color(fill="#FFFFFF")
        pdf.circle(typical, mid, 1.45, style="F")
        pdf.color(fill=color)
        pdf.circle(typical, mid, 1.05, style="F")
        pdf.write_at(typical - 8, mid - 4.4, _money_tick(result["wealth_median"]), 6.6, "B", color, align="C", width=16)
        pdf.write_at(low, mid + 1.7, _money_tick(result["wealth_low"]), 6.0, "", INK_3)
        pdf.write_at(top + 1.4, mid - 1.1, _money_tick(result["wealth_high"]), 6.0, "", INK_3)
    return bottom + 4.6


def _rule_section(pdf: _Document, y: float, settings: dict, trading: dict) -> float:
    """The rule in four steps at the left, the equity share by age at the right."""
    path = glide_path(settings)
    base_share = path[list(STAGES).index(settings["stage"])][1]
    keep = settings["keep"] / 100
    defensive = bt.defensive_weights()
    gap, chart_w = 8.0, 74.0
    text_w = WIDTH - gap - chart_w
    chart_x = MARGIN + text_w + gap
    top = y
    y = pdf.heading(y, "The rule", "decided at each month-end", width=text_w)
    pdf.heading(top, "Equity share by age", "the glide path", x=chart_x, width=chart_w)
    if keep < 1:
        trend = (f"If the MSCI World ends a month below its average of the last {settings['months']} month-ends, "
                 f"the equity share for the next month is cut to {settings['keep']}% of the base, here "
                 f"{base_share * keep:.0%}.")
    else:
        trend = "Switched off in this scenario: the equity share stays at the base."
    items = [
        ("Base equity share by age.", f"100% up to {path[0][0]:.0f}, then in a straight line to {path[1][1]:.0%} at "
                                      f"{path[1][0]:.0f} and {path[2][1]:.0%} from {path[2][0]:.0f}. Shown here: "
                                      f"{STAGES[settings['stage']].lower()}, base {base_share:.0%}."),
        ("Trend filter.", trend),
        ("Defensive part.", f"The rest: {defensive['bund_10y']:.0%} Bund 10Y, {defensive['euro_2y']:.0%} euro "
                            f"government bonds 2Y, {defensive['gold']:.0%} gold."),
        ("Trading.", f"Reset only when more than {settings['band']} points from target; {settings['cost']} bps per "
                     f"euro traded. In the period: {ex.count(trading['trades'], 'trade')}, average equity share "
                     f"{ex.percent(trading['average_equity_share'], 0)}, trend down in "
                     f"{ex.percent(trading['share_of_months_trend_down'], 0)} of the months."),
    ]
    y += 0.6
    for number, (title, text) in enumerate(items, start=1):
        pdf.color(fill=BRAND)
        pdf.circle(MARGIN + 1.7, y + 1.5, 1.7, style="F")
        pdf.write_at(MARGIN, y + 0.45, str(number), 6.2, "B", "#FFFFFF", align="C", width=3.4)
        y = pdf.paragraph(MARGIN + 5.2, y, text_w - 5.2, [(title, "B", BRAND), (text, "", INK_2)], 7.4, line=3.5) + 1.4
    chart_h = max(y - 1.4 - (top + 6.6), 30.0)
    _glide_chart(pdf, chart_x, top + 6.6, chart_w, chart_h, path, keep)
    return max(y - 1.4, top + 6.6 + chart_h)


def _glide_chart(pdf: _Document, x0: float, y0: float, width: float, height: float, path: list, keep: float):
    """The base equity share from the start of saving to the end age, and the share while the trend is down."""
    axis_w = 9.0
    left, right = x0 + axis_w, x0 + width - 2.0
    top, bottom = y0 + 6.5, y0 + height - 4.5
    first, last = float(strategy.PLAN_START_AGE), float(strategy.END_AGE)
    x = left                                           # legend: solid while the trend is up, dashed while it is down
    for label, dashed in (("while the trend is up", False), ("while the trend is down", True))[:2 if keep < 1 else 1]:
        pdf.color(draw=STRATEGY_COLOR)
        pdf.set_line_width(0.35 if dashed else 0.6)
        if dashed:
            pdf.set_dash_pattern(dash=1.1, gap=0.8)
        pdf.line(x, y0 + 1.9, x + 5, y0 + 1.9)
        pdf.set_dash_pattern()
        x = pdf.write_at(x + 6.2, y0 + 0.6, label, 6.4, "", INK_2) + 5.0
    to_x = lambda age: left + (right - left) * (age - first) / (last - first)
    to_y = lambda share: bottom - (bottom - top) * share
    for level in (0.0, 0.5, 1.0):
        pdf.hline(to_y(level), left, right, color=LINE_2 if level == 0 else LINE, width=0.25 if level == 0 else 0.15)
        pdf.write_at(x0, to_y(level) - 1.2, ex.percent(level, 0), 6.2, "", INK_3, align="R", width=axis_w - 1.5)
    ages = np.array(sorted({first, last, *(age for age, _ in path)}))
    up = np.interp(ages, [age for age, _ in path], [share for _, share in path])
    for age in sorted({first, 35.0, last, *(age for age, _ in path)}):
        if first <= age <= last:
            pdf.write_at(to_x(age) - 6, bottom + 1.3, f"{age:.0f}", 6.2, "", INK_3, align="C", width=12)
    pdf.color(fill=STRATEGY_COLOR)
    with pdf.local_context(fill_opacity=0.08):
        pdf.polygon([(left, bottom)] + [(to_x(a), to_y(s)) for a, s in zip(ages, up)] + [(right, bottom)], style="F")
    pdf.color(draw=STRATEGY_COLOR)
    if keep < 1:
        pdf.set_line_width(0.35)
        pdf.set_dash_pattern(dash=1.1, gap=0.8)
        pdf.polyline([(to_x(a), to_y(s * keep)) for a, s in zip(ages, up)])
        pdf.set_dash_pattern()
    pdf.set_line_width(0.6)
    pdf.polyline([(to_x(a), to_y(s)) for a, s in zip(ages, up)])
    for age, share in path:
        pdf.color(fill="#FFFFFF", draw=STRATEGY_COLOR)
        pdf.set_line_width(0.45)
        pdf.circle(to_x(age), to_y(share), 0.9, style="DF")


def _stress_section(pdf: _Document, y: float, stress: pd.DataFrame, bench: str, other: str, short: dict) -> float:
    y = pdf.heading(y, "Stress periods", "compound return over each period, after trading costs")
    rows, gaps = [], []
    for name, row in stress.iterrows():
        gap = ex.difference(row["strategy"], row[bench], 3)
        gaps.append(gap)
        rows.append([(name, period_label(row["first"], row["last"])), ex.percent(row["strategy"], 1),
                     ex.percent(row[bench], 1), ex.percent(row[other], 1), ex.points(gap, 1),
                     ex.percent(row["equity_share"], 0)])
    widths = [70.0, 22.0, 22.0, 22.0, 24.0, 22.0]
    return pdf.table(y, widths, ["Period", "Strategy", short[bench], short[other], f"vs {short[bench]}",
                                 "Equity share"], rows, strong_col=1, row_h=4.5,
                     colors=lambda n, i: (POS if gaps[n] > 0 else NEG if gaps[n] < 0 else None) if i == 4 else None)


def _data_section(pdf: _Document, y: float, data_note: str, rf_average: float) -> float:
    """Sources, definitions and the main caveat; the definitions are left out if the page is full."""
    y = pdf.heading(y, "Data and method")
    sources = (f"{DATA_SOURCES} The MSCI World series is a price index, so a flat {strategy.DIVIDEND_YIELD:.0%} "
               "dividend yield is added; bond returns are approximated from yields.")
    method = ("Sharpe ratio = annualised return above the risk-free rate (3-month Euribor, "
              f"{ex.percent(rf_average)} a year on average) ÷ volatility; alpha and beta from regressing the return "
              "above the risk-free rate on the benchmark's (Newey-West t-statistics); information ratio = return "
              "above the benchmark ÷ tracking error; drawdowns at month-ends.")
    caveat = "The rule was chosen after comparing variants on the same data, which flatters the backtest."
    for parts in ((sources, method, caveat, data_note), (sources, caveat, data_note), (sources, caveat)):
        text = " ".join(part for part in parts if part)
        if y + len(pdf.lines_of(WIDTH, text, 7.0)) * 3.35 <= FOOTER_TOP - 2.0:
            break
    return pdf.paragraph(MARGIN, y, WIDTH, text, 7.0, "", INK_2, line=3.35)
