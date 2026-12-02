"""Charts for the app, drawn with Altair. Nothing is calculated here.

Colour is reserved for the data: blue is the fund, orange MSCI World and grey the money paid in.
Series are named by these keys ("strategy", "market", "paid"); the names shown in tooltips come from
`labels`. Legends are written as HTML above each chart (see app.py), so the charts themselves carry
no legend box. The logo and the faint line in the header are SVG images built here as data URIs,
because st.html does not accept inline SVG.
"""

from __future__ import annotations

import base64
import math

import altair as alt
import pandas as pd

STRATEGY = "#2A4BDE"
MARKET = "#F47230"                                     # MSCI World
PAID_IN = "#98A2B3"
GRID = "#EEF0F5"
AXIS_TEXT = "#8590A3"
ZERO = "#D5D9E2"

SERIES_COLORS = {"strategy": STRATEGY, "market": MARKET, "paid": PAID_IN}
THIN = ("market", "paid")                              # drawn thinner than the fund


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round axis values (steps of 1, 2, 2.5 or 5 times a power of ten) covering low..high."""
    span = max(high - low, 1e-9)
    raw = span / count
    power = 10 ** math.floor(math.log10(raw))
    step = min((s * power for s in (1, 2, 2.5, 5, 10) if s * power >= raw), default=10 * power)
    first = math.floor(low / step) * step
    ticks, value = [], first
    while value <= high + step * 0.5:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _axis(fmt: str, values: list[float] | None = None, money: bool = False) -> alt.Axis:
    label_expr = ("datum.value >= 1e6 ? format(datum.value / 1e6, '.1~f') + 'M' : "
                  "datum.value >= 1e3 ? format(datum.value / 1e3, ',.0f') + 'k' : format(datum.value, ',.0f')"
                  if money else None)
    return alt.Axis(format=fmt, values=values, orient="right", title=None, labelColor=AXIS_TEXT, labelFontSize=11,
                    gridColor=GRID, gridWidth=1, domain=False, ticks=False, labelPadding=8,
                    minExtent=46,                                  # room for labels such as "250k" or "-40%"
                    **({"labelExpr": label_expr} if label_expr else {}))


def _time_axis() -> alt.Axis:
    return alt.Axis(format="%Y", title=None, labelColor=AXIS_TEXT, labelFontSize=11, grid=False, domainColor=ZERO,
                    tickColor=ZERO, tickSize=4, labelOverlap="greedy", labelSeparation=10, labelPadding=6,
                    tickCount={"interval": "year", "step": 1})


def _gradient(color: str, top: float = 0.26, bottom: float = 0.0, line_at_top: bool = True) -> alt.Gradient:
    """A vertical gradient that is strongest next to the line."""
    strong, weak = (top, bottom) if line_at_top else (bottom, top)
    return alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0, stops=[
        alt.GradientStop(color=_rgba(color, weak), offset=0), alt.GradientStop(color=_rgba(color, strong), offset=1)])


def _rgba(color: str, alpha: float) -> str:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _line_layers(wide: pd.DataFrame, *, y_format: str, area: bool, area_base: float | None, zero_based: bool,
                 end_points: bool, labels: dict[str, str], tooltip_format: str | None):
    """The layers of a line chart over time (see line_chart)."""
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]
    data = wide.set_axis(keys, axis=1).rename_axis("month").reset_index()
    long = data.melt("month", var_name="key", value_name="value").dropna(subset="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))

    low, high = float(long["value"].min()), float(long["value"].max())
    if zero_based:
        low = min(low, 0.0)
    ticks = nice_ticks(low, high)
    x = alt.X("month:T", axis=_time_axis(), scale=alt.Scale())
    y = alt.Y("value:Q", axis=_axis(y_format, ticks), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names, range=[SERIES_COLORS[n] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.5 if n in THIN else (2.5 if i == 0 else 1.75) for i, n in enumerate(names)]))
    hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover", clear="pointerout", empty=False)

    layers = []
    if area:
        first = long[long["series"] == names[0]]
        base = ticks[0] if area_base is None else area_base
        layers.append(alt.Chart(first).mark_area(
            color=_gradient(SERIES_COLORS[names[0]], line_at_top=area_base is None or base <= low),
            interpolate="linear").encode(x=x, y=y, y2=alt.datum(base)))
    for name in reversed(names):                       # the first column is drawn last, on top of the others
        layers.append(alt.Chart(long[long["series"] == name]).mark_line(strokeJoin="round", strokeCap="round")
                      .encode(x=x, y=y, color=color, strokeWidth=width))
    if end_points:
        last = long[long["month"] == long["month"].max()]
        layers.append(alt.Chart(last).mark_point(size=46, filled=True, fill="white", strokeWidth=2.25, opacity=1)
                      .encode(x=x, y=y, color=color))
    layers.append(alt.Chart(long).mark_point(size=60, filled=True, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0))))
    tooltip = ([alt.Tooltip("month:T", title="Month", format="%b %Y")]
               + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=tooltip_format or y_format)
                  for k, n in zip(keys, names)])
    layers.append(alt.Chart(data).mark_rule(color="#223A6B", strokeWidth=1, strokeDash=[3, 3]).encode(
        x=alt.X("month:T"), opacity=alt.condition(hover, alt.value(0.35), alt.value(0)), tooltip=tooltip,
    ).add_params(hover))
    return layers


def line_chart(wide: pd.DataFrame, *, y_format: str, height: int, area: bool = False, area_base: float | None = None,
               zero_based: bool = True, end_points: bool = True, labels: dict[str, str] | None = None,
               tooltip_format: str | None = None) -> alt.LayerChart:
    """One line per column of `wide` over time, with a crosshair that reads out every series.

    Column names must be keys of SERIES_COLORS. `area` shades between the first column and
    `area_base` (default: the bottom of the axis) with a gradient; `labels` renames the series in
    the tooltip, whose numbers are written in `tooltip_format` (default: the axis format).
    """
    layers = _line_layers(wide, y_format=y_format, area=area, area_base=area_base, zero_based=zero_based,
                          end_points=end_points, labels=labels or {}, tooltip_format=tooltip_format)
    return alt.layer(*layers).properties(height=height).configure(background="transparent").configure_view(stroke=None)


def age_chart(wide: pd.DataFrame, *, height: int, bands: dict[str, pd.DataFrame] | None = None,
              dashed: tuple[str, ...] = (), labels: dict[str, str] | None = None) -> alt.LayerChart:
    """Euro amounts by age: one line per column of `wide` (indexed by age), optional shaded bands.

    bands       name -> frame with columns "low" and "high" (same index), shaded in that series' colour
    """
    labels = labels or {}
    bands = bands or {}
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]
    data = wide.set_axis(keys, axis=1).rename_axis("age").reset_index()
    data["completed"] = (data["age"] + 1e-9).astype(int)         # the tooltip names the years completed: 63.75 reads 63
    long = data.melt("age", value_vars=keys, var_name="key", value_name="value").dropna(subset="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))

    high = max([float(long["value"].max())] + [float(b["high"].max()) for b in bands.values()])
    ticks = nice_ticks(0.0, high)
    ages = [float(wide.index.min()), float(wide.index.max())]
    x = alt.X("age:Q", scale=alt.Scale(domain=ages, nice=False),
              axis=alt.Axis(title="Age", titleColor=AXIS_TEXT, titleFontSize=11, titleFontWeight="normal",
                            labelColor=AXIS_TEXT, labelFontSize=11, grid=False, domainColor=ZERO, tickColor=ZERO,
                            tickSize=4, tickMinStep=5, format="d"))
    y = alt.Y("value:Q", axis=_axis(",.0f", ticks, money=True), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names, range=[SERIES_COLORS[n] for n in names]))
    dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[[4, 3] if n in dashed else [1, 0] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.5 if n in THIN or n in dashed else 2.25 for n in names]))
    hover = alt.selection_point(fields=["age"], nearest=True, on="pointerover", clear="pointerout", empty=False)

    layers = []
    for name, band in bands.items():
        frame = band.rename_axis("age").reset_index()
        layers.append(alt.Chart(frame).mark_area(color=SERIES_COLORS[name],
                                                 opacity=0.16 if name == "strategy" else 0.12).encode(
            x=x, y=alt.Y("low:Q", axis=_axis(",.0f", ticks, money=True),
                         scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False)), y2="high:Q"))
    for name in reversed(names):
        layers.append(alt.Chart(long[long["series"] == name]).mark_line(strokeJoin="round", strokeCap="round").encode(
            x=x, y=y, color=color, strokeDash=dash, strokeWidth=width))
    layers.append(alt.Chart(long).mark_point(size=56, filled=True, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0))))
    layers.append(alt.Chart(data).mark_rule(color="#223A6B", strokeWidth=1, strokeDash=[3, 3]).encode(
        x=alt.X("age:Q", scale=alt.Scale(domain=ages, nice=False)),
        opacity=alt.condition(hover, alt.value(0.35), alt.value(0)),
        tooltip=[alt.Tooltip("completed:Q", title="Age", format="d")]
                + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=",.0f") for k, n in zip(keys, names)],
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height).configure(background="transparent").configure_view(stroke=None)


def glide_chart(path: list[tuple[float, float]], risk_off: float, *, height: int = 220,
                first_age: int = 20, last_age: int = 85) -> alt.LayerChart:
    """Equity share by age while the trend is up, and the share the trend filter cuts it to while it is down."""
    ages = [first_age] + [age for age, _ in path] + [last_age]
    shares = [path[0][1]] + [share for _, share in path] + [path[-1][1]]
    frame = pd.DataFrame({"age": ages, "Trend up": shares, "Trend down": [s * risk_off for s in shares]})
    long = frame.melt("age", var_name="state", value_name="share")
    x = alt.X("age:Q", scale=alt.Scale(domain=[first_age, last_age], nice=False),
              axis=alt.Axis(title="Age", titleColor=AXIS_TEXT, titleFontSize=11, titleFontWeight="normal",
                            labelColor=AXIS_TEXT, labelFontSize=11, grid=False, domainColor=ZERO, tickColor=ZERO,
                            tickSize=4, values=list(range(first_age, last_age + 1, 10)), format="d"))
    y = alt.Y("share:Q", axis=_axis(".0%", [0, 0.25, 0.5, 0.75, 1.0]), scale=alt.Scale(domain=[0, 1.04], nice=False))
    states = ["Trend up", "Trend down"]
    dash = alt.StrokeDash("state:N", legend=None, scale=alt.Scale(domain=states, range=[[1, 0], [4, 3]]))
    width = alt.StrokeWidth("state:N", legend=None, scale=alt.Scale(domain=states, range=[2.5, 1.75]))
    area = alt.Chart(frame).mark_area(color=_rgba(STRATEGY, 0.10)).encode(
        x=x, y=alt.Y("Trend down:Q", axis=_axis(".0%", [0, 0.25, 0.5, 0.75, 1.0]),
                     scale=alt.Scale(domain=[0, 1.04], nice=False)), y2="Trend up:Q")
    lines = alt.Chart(long).mark_line(color=STRATEGY).encode(x=x, y=y, strokeDash=dash, strokeWidth=width)
    points = alt.Chart(long[long["age"].isin([age for age, _ in path])]).mark_point(
        size=60, filled=True, fill="white", stroke=STRATEGY, strokeWidth=2.25, opacity=1).encode(
        x=x, y=y, tooltip=[alt.Tooltip("age:Q", title="Age", format="d"), alt.Tooltip("state:N", title="Trend"),
                           alt.Tooltip("share:Q", title="Equity share", format=".0%")])
    return alt.layer(area, lines, points).properties(height=height).configure(background="transparent").configure_view(stroke=None)


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def logo() -> str:
    """The small mark in the page header: a rising line in a rounded square."""
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">'
           '<defs><linearGradient id="l" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#4A68F0"/>'
           '<stop offset="1" stop-color="#0B1ED2"/></linearGradient></defs>'
           '<rect width="36" height="36" rx="11" fill="url(#l)"/>'
           '<polyline points="9,23 15,17 19,21 27,12" fill="none" stroke="white" stroke-width="2.4" '
           'stroke-linecap="round" stroke-linejoin="round"/>'
           '<polyline points="22,12 27,12 27,17" fill="none" stroke="white" stroke-width="2.4" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return _data_uri(svg)


def hero_line(values: pd.Series, *, width: int = 900, height: int = 260) -> str:
    """The growth of the strategy as a faint decorative line for the dark band at the top."""
    v = values.dropna().astype(float)
    low, high = float(v.min()), float(v.max())
    span = max(high - low, 1e-12)
    n = max(len(v) - 1, 1)
    pts = " ".join(f"{i / n * width:.1f},{8 + (1 - (x - low) / span) * (height - 16):.1f}" for i, x in enumerate(v))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'preserveAspectRatio="none"><defs><linearGradient id="h" x1="0" y1="0" x2="0" y2="1">'
           '<stop offset="0" stop-color="#7D91EA" stop-opacity="0.30"/>'
           '<stop offset="1" stop-color="#7D91EA" stop-opacity="0"/></linearGradient></defs>'
           f'<polygon points="0,{height} {pts} {width},{height}" fill="url(#h)"/>'
           f'<polyline points="{pts}" fill="none" stroke="#B9C2FF" stroke-width="2" stroke-opacity="0.8" '
           'vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>')
    return _data_uri(svg)
