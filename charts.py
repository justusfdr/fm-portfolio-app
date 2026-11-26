"""Charts for the app, drawn with Altair. Nothing is calculated here.

Colour is reserved for the data: navy is the strategy, greys are the
benchmarks. Legends are written as HTML above each chart (see app.py), so the
charts themselves carry no legend box.
"""

from __future__ import annotations

import math

import altair as alt
import pandas as pd

STRATEGY = "#17406D"
BENCHMARK = "#7C8898"
SECOND = "#BCC4CF"
PAID_IN = "#9AA3AF"
GRID = "#E4E8ED"
AXIS_TEXT = "#647083"
ZERO = "#CED5DE"
BLOCK_COLORS = {"equity": STRATEGY, "bund_10y": "#6E8FB3", "euro_2y": "#B4C5D8", "gold": "#D4A72C"}

SERIES_COLORS = {"Strategy": STRATEGY, "Benchmark": BENCHMARK, "Second benchmark": SECOND, "Paid in": PAID_IN,
                 "Prospectus settings": STRATEGY, "Strategy, no crash": STRATEGY, "Benchmark, no crash": BENCHMARK}
THIN = ("Second benchmark", "Paid in")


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


def _axis(fmt: str, values: list[float] | None = None, orient: str = "right", money: bool = False) -> alt.Axis:
    label_expr = ("datum.value >= 1e6 ? format(datum.value / 1e6, '.1~f') + 'M' : "
                  "datum.value >= 1e3 ? format(datum.value / 1e3, ',.0f') + 'k' : format(datum.value, ',.0f')"
                  if money else None)
    return alt.Axis(format=fmt, values=values, orient=orient, title=None, labelColor=AXIS_TEXT, labelFontSize=11,
                    gridColor=GRID, domain=False, ticks=False, labelPadding=6,
                    minExtent=44 if orient == "right" else 0,      # room for labels such as "250k" or "-40%"
                    **({"labelExpr": label_expr} if label_expr else {}))


def _time_axis(year_step: int = 1) -> alt.Axis:
    return alt.Axis(format="%Y", title=None, labelColor=AXIS_TEXT, labelFontSize=11, grid=False,
                    domainColor=ZERO, tickColor=ZERO, labelOverlap=True,
                    tickCount={"interval": "year", "step": year_step})


def _time_scale(domain) -> alt.Scale:
    return alt.Scale(domain=[pd.Timestamp(d).isoformat() for d in domain]) if domain is not None else alt.Scale()


def line_chart(wide: pd.DataFrame, *, y_format: str, height: int, money: bool = False,
               area: bool = False, area_base: float | None = None, reference: float | None = None,
               dashed: tuple[str, ...] = (), zero_based: bool = True, end_points: bool = True,
               labels: dict[str, str] | None = None, x_domain=None, year_step: int = 1) -> alt.LayerChart:
    """One line per column of `wide` over time, with a crosshair that reads out every series.

    Column names must be keys of SERIES_COLORS. `area` shades between the first column and
    `area_base` (default: the bottom of the axis); `reference` draws a thin horizontal line;
    `dashed` columns are drawn dashed; `labels` renames the series in the tooltip; `year_step`
    labels every n-th year (for narrow charts).
    """
    labels = labels or {}
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]
    data = wide.set_axis(keys, axis=1).rename_axis("month").reset_index()
    long = data.melt("month", var_name="key", value_name="value").dropna(subset="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))

    low, high = float(long["value"].min()), float(long["value"].max())
    if zero_based:
        low = min(low, 0.0)
    if reference is not None:                          # keep the reference line inside the axis
        low, high = min(low, reference), max(high, reference)
    ticks = nice_ticks(low, high)
    x = alt.X("month:T", axis=_time_axis(year_step), scale=_time_scale(x_domain))
    y = alt.Y("value:Q", axis=_axis(y_format, ticks, money=money),
              scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names,
                                                              range=[SERIES_COLORS[n] for n in names]))
    dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[[4, 3] if n in dashed else [1, 0] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.25 if n in THIN or n in dashed else 2 for n in names]))
    hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)

    layers = []
    if area:
        first = long[long["series"] == names[0]]
        layers.append(alt.Chart(first).mark_area(color=STRATEGY, opacity=0.06).encode(
            x=x, y=y, y2=alt.datum(ticks[0] if area_base is None else area_base)))
    if reference is not None:
        layers.append(alt.Chart(pd.DataFrame({"value": [reference]}))
                      .mark_rule(color=AXIS_TEXT, strokeWidth=1, strokeDash=[2, 3]).encode(y=y))
    for name in reversed(names):                       # the first column is drawn last, on top of the others
        layers.append(alt.Chart(long[long["series"] == name]).mark_line(strokeJoin="round", strokeCap="round")
                      .encode(x=x, y=y, color=color, strokeDash=dash, strokeWidth=width))
    if end_points:
        last = long[(long["month"] == long["month"].max()) & ~long["series"].isin(dashed)]
        layers.append(alt.Chart(last).mark_circle(size=40, opacity=1).encode(x=x, y=y, color=color))
    layers.append(alt.Chart(long).mark_circle(size=56).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0))))
    layers.append(alt.Chart(data).mark_rule(color=AXIS_TEXT).encode(
        x=alt.X("month:T", scale=_time_scale(x_domain)),
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y")]
                + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=y_format if not money else ",.0f")
                   for k, n in zip(keys, names)],
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height).configure_view(stroke=None)


def share_strip(share: pd.Series, *, height: int = 92, x_domain=None, label: str = "Equity share") -> alt.LayerChart:
    """The equity share held in each month as a stepped area between 0% and 100%."""
    data = share.rename("value").rename_axis("month").reset_index()
    x = alt.X("month:T", axis=_time_axis(), scale=_time_scale(x_domain))
    y = alt.Y("value:Q", axis=_axis(".0%", [0, 0.5, 1.0]), scale=alt.Scale(domain=[0, 1], nice=False))
    hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    area = alt.Chart(data).mark_area(interpolate="step-before", color=STRATEGY, opacity=0.16,
                                     line={"color": STRATEGY, "strokeWidth": 1.25}).encode(x=x, y=y)
    rule = alt.Chart(data).mark_rule(color=AXIS_TEXT).encode(
        x=alt.X("month:T", scale=_time_scale(x_domain)), opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y"),
                 alt.Tooltip("value:Q", title=label, format=".0%")]).add_params(hover)
    return alt.layer(area, rule).properties(height=height).configure_view(stroke=None)


def allocation_area(weights: pd.DataFrame, names: dict[str, str], *, height: int = 220) -> alt.Chart:
    """Stacked area of the portfolio weights over time; columns are keys of BLOCK_COLORS."""
    keys = list(weights.columns)
    long = weights.rename_axis("month").reset_index().melt("month", var_name="key", value_name="value")
    long["block"] = long["key"].map(names)
    long["order"] = long["key"].map({k: i for i, k in enumerate(keys)})
    chart = alt.Chart(long).mark_area(interpolate="step-before").encode(
        x=alt.X("month:T", axis=_time_axis()),
        y=alt.Y("value:Q", stack="zero", axis=_axis(".0%", [0, 0.25, 0.5, 0.75, 1.0]),
                scale=alt.Scale(domain=[0, 1], nice=False)),
        color=alt.Color("key:N", legend=None, scale=alt.Scale(domain=keys, range=[BLOCK_COLORS[k] for k in keys])),
        order=alt.Order("order:Q"),
        tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y"), alt.Tooltip("block:N", title="Building block"),
                 alt.Tooltip("value:Q", title="Weight", format=".1%")],
    )
    return chart.properties(height=height).configure_view(stroke=None)


def year_bars(yearly: pd.DataFrame, *, height: int = 210, labels: dict[str, str] | None = None) -> alt.LayerChart:
    """Grouped bars: one group per calendar year, the series side by side."""
    names = list(yearly.columns)
    long = yearly.rename_axis("year").reset_index().melt("year", var_name="series", value_name="value")
    long["label"] = long["series"].map(labels or {}).fillna(long["series"])
    ticks = nice_ticks(min(0.0, float(long["value"].min())), max(0.0, float(long["value"].max())))
    short_years = {"labelExpr": "'’' + slice(toString(datum.value), 2)"} if len(yearly) > 12 else {}
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, labelColor=AXIS_TEXT, domainColor=ZERO,
                                                  tickColor=ZERO, labelFontSize=11, **short_years),
                scale=alt.Scale(paddingInner=0.3, paddingOuter=0.1)),
        xOffset=alt.XOffset("series:N", sort=names, scale=alt.Scale(paddingInner=0.08)),
        y=alt.Y("value:Q", axis=_axis(".0%", ticks), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False)),
        color=alt.Color("series:N", legend=None, sort=names,
                        scale=alt.Scale(domain=names, range=[SERIES_COLORS[n] for n in names])),
        tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("label:N", title="Series"),
                 alt.Tooltip("value:Q", title="Return", format="+.1%")],
    )
    zero = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(color=ZERO).encode(y="value:Q")
    return alt.layer(bars, zero).properties(height=height).configure_view(stroke=None)


def age_chart(wide: pd.DataFrame, *, height: int, bands: dict[str, pd.DataFrame] | None = None,
              dashed: tuple[str, ...] = (), labels: dict[str, str] | None = None, mark_age: float | None = None,
              mark_until: float | None = None) -> alt.LayerChart:
    """Euro amounts by age: one line per column of `wide` (indexed by age), optional shaded bands.

    bands       name -> frame with columns "low" and "high" (same index), shaded in that series' colour
    mark_age    shades the ages from mark_age to mark_until (used for the crash window)
    """
    labels = labels or {}
    bands = bands or {}
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]
    data = wide.set_axis(keys, axis=1).rename_axis("age").reset_index()
    long = data.melt("age", var_name="key", value_name="value").dropna(subset="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))

    high = max([float(long["value"].max())] + [float(b["high"].max()) for b in bands.values()])
    ticks = nice_ticks(0.0, high)
    ages = [float(wide.index.min()), float(wide.index.max())]
    x = alt.X("age:Q", scale=alt.Scale(domain=ages, nice=False),
              axis=alt.Axis(title="Age", titleColor=AXIS_TEXT, titleFontSize=11, titleFontWeight="normal",
                            labelColor=AXIS_TEXT, labelFontSize=11, grid=False, domainColor=ZERO, tickColor=ZERO,
                            tickMinStep=5, format="d"))
    y = alt.Y("value:Q", axis=_axis(",.0f", ticks, money=True), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names, range=[SERIES_COLORS[n] for n in names]))
    dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[[4, 3] if n in dashed else [1, 0] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.25 if n in THIN or n in dashed else 2 for n in names]))
    hover = alt.selection_point(fields=["age"], nearest=True, on="pointerover", clear="pointerout", empty=False)

    layers = []
    if mark_age is not None:
        window = pd.DataFrame({"from": [mark_age], "to": [mark_until]})
        layers.append(alt.Chart(window).mark_rect(color="#B42318", opacity=0.07).encode(
            x=alt.X("from:Q", scale=alt.Scale(domain=ages, nice=False)), x2="to:Q"))
    for name, band in bands.items():
        frame = band.rename_axis("age").reset_index()
        layers.append(alt.Chart(frame).mark_area(color=SERIES_COLORS[name], opacity=0.13).encode(
            x=x, y=alt.Y("low:Q", axis=_axis(",.0f", ticks, money=True),
                         scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False)), y2="high:Q"))
    for name in reversed(names):
        layers.append(alt.Chart(long[long["series"] == name]).mark_line(strokeJoin="round").encode(
            x=x, y=y, color=color, strokeDash=dash, strokeWidth=width))
    layers.append(alt.Chart(long).mark_circle(size=50).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0))))
    layers.append(alt.Chart(data).mark_rule(color=AXIS_TEXT).encode(
        x=alt.X("age:Q", scale=alt.Scale(domain=ages, nice=False)),
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("age:Q", title="Age", format=".0f")]
                + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=",.0f") for k, n in zip(keys, names)],
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height).configure_view(stroke=None)


def glide_chart(path: list[tuple[float, float]], risk_off: float, *, marked_age: float, height: int = 220,
                first_age: int = 20, last_age: int = 85) -> alt.LayerChart:
    """Base equity share by age, and the share held while the trend is down."""
    ages = [first_age] + [age for age, _ in path] + [last_age]
    shares = [path[0][1]] + [share for _, share in path] + [path[-1][1]]
    frame = pd.DataFrame({"age": ages, "Trend up": shares, "Trend down": [s * risk_off for s in shares]})
    long = frame.melt("age", var_name="state", value_name="share")
    x = alt.X("age:Q", scale=alt.Scale(domain=[first_age, last_age], nice=False),
              axis=alt.Axis(title="Age", titleColor=AXIS_TEXT, titleFontSize=11, titleFontWeight="normal",
                            labelColor=AXIS_TEXT, labelFontSize=11, grid=False, domainColor=ZERO, tickColor=ZERO,
                            values=list(range(first_age, last_age + 1, 5)), format="d"))
    y = alt.Y("share:Q", axis=_axis(".0%", [0, 0.25, 0.5, 0.75, 1.0]), scale=alt.Scale(domain=[0, 1.04], nice=False))
    states = ["Trend up", "Trend down"]
    dash = alt.StrokeDash("state:N", legend=None, scale=alt.Scale(domain=states, range=[[1, 0], [4, 3]]))
    width = alt.StrokeWidth("state:N", legend=None, scale=alt.Scale(domain=states, range=[2.25, 1.5]))
    area = alt.Chart(frame).mark_area(color=STRATEGY, opacity=0.07).encode(
        x=x, y=alt.Y("Trend down:Q", axis=_axis(".0%", [0, 0.25, 0.5, 0.75, 1.0]),
                     scale=alt.Scale(domain=[0, 1.04], nice=False)), y2="Trend up:Q")
    lines = alt.Chart(long).mark_line(color=STRATEGY).encode(x=x, y=y, strokeDash=dash, strokeWidth=width)
    points = alt.Chart(long[long["age"].isin([age for age, _ in path])]).mark_circle(size=46, color=STRATEGY, opacity=1).encode(
        x=x, y=y, tooltip=[alt.Tooltip("age:Q", title="Age", format="d"), alt.Tooltip("state:N", title="Trend"),
                           alt.Tooltip("share:Q", title="Equity share", format=".0%")])
    marker = alt.Chart(pd.DataFrame({"age": [marked_age]})).mark_rule(color=STRATEGY, strokeWidth=1,
                                                                      strokeDash=[2, 3]).encode(x=x)
    return alt.layer(area, lines, points, marker).properties(height=height).configure_view(stroke=None)
