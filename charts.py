"""Charts for the app, drawn with Altair. Nothing is calculated here.

Colour is reserved for the data: navy is the strategy, grey the benchmark.
Legends are written as HTML above each chart (see app.py), so the charts
themselves carry no legend box.
"""

from __future__ import annotations

import math

import altair as alt
import pandas as pd

STRATEGY = "#17406D"
BENCHMARK = "#8E98A5"
PAID_IN = "#AEB7C2"
GRID = "#E4E8ED"
AXIS_TEXT = "#647083"
ZERO = "#CED5DE"

SERIES_COLORS = {"Strategy": STRATEGY, "Benchmark": BENCHMARK, "Paid in": PAID_IN,
                 "Prospectus settings": STRATEGY}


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
                    **({"labelExpr": label_expr} if label_expr else {}))


def _time_axis() -> alt.Axis:
    return alt.Axis(format="%Y", title=None, labelColor=AXIS_TEXT, labelFontSize=11, grid=False,
                    domainColor=ZERO, tickColor=ZERO, labelOverlap=True, tickCount="year")


def line_chart(wide: pd.DataFrame, *, y_format: str, height: int, money: bool = False,
               area: bool = False, area_base: float | None = None, reference: float | None = None,
               dashed: tuple[str, ...] = (), zero_based: bool = True, end_points: bool = True,
               labels: dict[str, str] | None = None) -> alt.LayerChart:
    """One line per column of `wide` over time, with a crosshair that reads out every series.

    Column names must be keys of SERIES_COLORS. `area` shades between the first column and
    `area_base` (default: the bottom of the axis); `reference` draws a thin horizontal line;
    `dashed` columns are drawn dashed; `labels` renames the series in the tooltip.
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
    x = alt.X("month:T", axis=_time_axis())
    y = alt.Y("value:Q", axis=_axis(y_format, ticks, money=money),
              scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names,
                                                              range=[SERIES_COLORS[n] for n in names]))
    dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[[4, 3] if n in dashed else [1, 0] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.25 if n in ("Paid in",) or n in dashed else 2 for n in names]))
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
    layers.append(alt.Chart(long).mark_line(strokeJoin="round", strokeCap="round").encode(
        x=x, y=y, color=color, strokeDash=dash, strokeWidth=width))
    if end_points:
        last = long[(long["month"] == long["month"].max()) & ~long["series"].isin(dashed)]
        layers.append(alt.Chart(last).mark_circle(size=40, opacity=1).encode(x=x, y=y, color=color))
    layers.append(alt.Chart(long).mark_circle(size=56).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0))))
    layers.append(alt.Chart(data).mark_rule(color=AXIS_TEXT).encode(
        x="month:T",
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y")]
                + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=y_format if not money else ",.0f")
                   for k, n in zip(keys, names)],
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height).configure_view(stroke=None)


def year_bars(yearly: pd.DataFrame, *, height: int = 210) -> alt.Chart:
    """Grouped bars: one group per calendar year, strategy and benchmark side by side."""
    names = list(yearly.columns)
    long = yearly.rename_axis("year").reset_index().melt("year", var_name="series", value_name="value")
    ticks = nice_ticks(min(0.0, float(long["value"].min())), max(0.0, float(long["value"].max())))
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, labelColor=AXIS_TEXT, domainColor=ZERO,
                                                  tickColor=ZERO, labelFontSize=11),
                scale=alt.Scale(paddingInner=0.3, paddingOuter=0.1)),
        xOffset=alt.XOffset("series:N", sort=names, scale=alt.Scale(paddingInner=0.08)),
        y=alt.Y("value:Q", axis=_axis(".1~%", ticks), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False)),
        color=alt.Color("series:N", legend=None, sort=names,
                        scale=alt.Scale(domain=names, range=[SERIES_COLORS[n] for n in names])),
        tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("value:Q", title="Return", format="+.1%")],
    )
    zero = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(color=ZERO).encode(y="value:Q")
    return alt.layer(bars, zero).properties(height=height).configure_view(stroke=None)


def ranked_bars(values: pd.Series, *, value_format: str, height_per_bar: int = 21) -> alt.Chart:
    """Horizontal bars from zero, one per entry, in the order given; negative values in navy."""
    data = values.rename("value").rename_axis("name").reset_index()
    data["sign"] = (data["value"] < 0).map({True: "lower", False: "higher"})
    low, high = float(min(0.0, data["value"].min())), float(max(0.0, data["value"].max()))
    ticks = nice_ticks(low, high, 4)
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=2, height={"band": 0.66}).encode(
        y=alt.Y("name:N", sort=list(data["name"]), title=None,
                axis=alt.Axis(labelColor=AXIS_TEXT, labelFontSize=11, domain=False, ticks=False)),
        x=alt.X("value:Q", axis=_axis(value_format, ticks, orient="bottom"),
                scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False)),
        color=alt.Color("sign:N", legend=None,
                        scale=alt.Scale(domain=["lower", "higher"], range=[STRATEGY, "#C3CAD3"])),
        tooltip=[alt.Tooltip("name:N", title="Left out"), alt.Tooltip("value:Q", title="Change", format=value_format)],
    )
    zero = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(color=AXIS_TEXT).encode(x="value:Q")
    return alt.layer(bars, zero).properties(height=height_per_bar * len(data) + 28).configure_view(stroke=None)
