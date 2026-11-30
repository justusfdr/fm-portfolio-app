"""Charts for the app, drawn with Altair. Nothing is calculated here.

Colour is reserved for the data and follows the exhibits of the prospectus:
blue is the strategy, orange is 100% MSCI World and green the static 75/25
mix, whichever of the two is the chosen benchmark. Months in which the trend
was down are shaded in a faint red. Legends are written as HTML above each chart (see app.py), so
the charts themselves carry no legend box. The small sparklines of the key
figures are SVG images built here as data URIs, because st.html does not
accept inline SVG.
"""

from __future__ import annotations

import base64
import math

import altair as alt
import pandas as pd

STRATEGY = "#2A4BDE"
STRATEGY_LIGHT = "#B9C2FF"
MARKET = "#F47230"                                     # 100% MSCI World
STATIC = "#00B894"                                     # the static 75/25 mix
MATCHED = "#64748B"                                    # the static mix with the strategy's average equity share
BENCHMARK, SECOND = MARKET, STATIC                     # the default roles: MSCI World chosen, 75/25 the other
PAID_IN = "#98A2B3"
GRID = "#EEF0F5"
AXIS_TEXT = "#8590A3"
ZERO = "#D5D9E2"
DOWN = "#C8331F"                                       # trend-down shading, drawn very faint
BLOCK_COLORS = {"equity": STRATEGY, "bund_10y": "#7D91EA", "euro_2y": "#B9C2FF", "gold": "#E0B24A"}

SERIES_COLORS = {"Strategy": STRATEGY, "Benchmark": BENCHMARK, "Second benchmark": SECOND, "Paid in": PAID_IN,
                 "Prospectus settings": STRATEGY, "Strategy, no crash": STRATEGY, "Benchmark, no crash": BENCHMARK}
THIN = ("Second benchmark", "Paid in")


def benchmark_colors(chosen: str, second: str) -> dict[str, str]:
    """Colours of the two benchmark series shown ("market", "static" or "matched") by what they are."""
    by_key = {"market": MARKET, "static": STATIC, "matched": MATCHED}
    return {"Benchmark": by_key[chosen], "Second benchmark": by_key[second], "Benchmark, no crash": by_key[chosen]}


def _palette(colors: dict[str, str] | None) -> dict[str, str]:
    return {**SERIES_COLORS, **(colors or {})}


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
                    gridColor=GRID, gridWidth=1, domain=False, ticks=False, labelPadding=8,
                    minExtent=46 if orient == "right" else 0,      # room for labels such as "250k" or "-40%"
                    **({"labelExpr": label_expr} if label_expr else {}))


def _inside_axis(fmt: str, values: list[float], money: bool = False) -> alt.Axis:
    """A y axis whose labels sit inside the plot, above their grid lines, so it takes no width.

    Used where charts are stacked with vconcat: Streamlit gives every part the full width of the
    page, so an axis beside the plot would push the chart out of its card.
    """
    label_expr = ("datum.value >= 1e6 ? format(datum.value / 1e6, '.1~f') + 'M' : "
                  "datum.value >= 1e3 ? format(datum.value / 1e3, ',.0f') + 'k' : format(datum.value, ',.0f')"
                  if money else None)
    return alt.Axis(format=fmt, values=values, orient="left", title=None, labelColor=AXIS_TEXT, labelFontSize=11,
                    gridColor=GRID, gridWidth=1, domain=False, ticks=False, labelAlign="left",
                    labelBaseline="bottom", labelPadding=-2, labelOffset=-3, minExtent=0, maxExtent=0,
                    zindex=0, **({"labelExpr": label_expr} if label_expr else {}))


def _time_axis(year_step: int = 1, labels: bool = True) -> alt.Axis:
    return alt.Axis(format="%Y", title=None, labelColor=AXIS_TEXT, labelFontSize=11, grid=False,
                    domainColor=ZERO, tickColor=ZERO, tickSize=4, labelOverlap=True, labels=labels,
                    ticks=labels, labelPadding=6, tickCount={"interval": "year", "step": year_step})


def _time_scale(domain) -> alt.Scale:
    return alt.Scale(domain=[pd.Timestamp(d).isoformat() for d in domain]) if domain is not None else alt.Scale()


def _gradient(color: str, top: float = 0.26, bottom: float = 0.0, line_at_top: bool = True) -> alt.Gradient:
    """A vertical gradient that is strongest next to the line."""
    strong, weak = (top, bottom) if line_at_top else (bottom, top)
    return alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0, stops=[
        alt.GradientStop(color=_rgba(color, weak), offset=0), alt.GradientStop(color=_rgba(color, strong), offset=1)])


def _rgba(color: str, alpha: float) -> str:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _down_spans(flags: pd.Series) -> pd.DataFrame:
    """Runs of months flagged True, as (start, end) from the month-end before the first to the last one."""
    flags = flags.fillna(False).astype(bool)
    spans, start = [], None
    previous = None
    for month, down in flags.items():
        if down and start is None:
            start = month - pd.offsets.MonthEnd(1)
        if not down and start is not None:
            spans.append((start, previous))
            start = None
        previous = month
    if start is not None:
        spans.append((start, previous))
    return pd.DataFrame(spans, columns=["start", "end"])


def _shade_layer(down: pd.Series, x_domain, axis: alt.Axis) -> alt.Chart:
    """Faint bands over the months in which the trend was down (the axis is the chart's time axis)."""
    spans = _down_spans(down)
    return alt.Chart(spans).mark_rect(color=DOWN, opacity=0.07, clip=True).encode(
        x=alt.X("start:T", scale=_time_scale(x_domain), axis=axis), x2="end:T")


def _line_layers(wide: pd.DataFrame, *, y_format: str, money: bool, area: bool, area_base: float | None,
                 dashed: tuple[str, ...], zero_based: bool, end_points: bool, labels: dict[str, str],
                 x_domain, year_step: int, down: pd.Series | None, x_labels: bool = True,
                 extra_tooltip: pd.Series | None = None, extra_title: str = "", extra_format: str = ".0%",
                 inside: bool = False, colors: dict[str, str] | None = None):
    """The layers of a line chart over time and its hover selection (see line_chart)."""
    palette = _palette(colors)
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]
    data = wide.set_axis(keys, axis=1).rename_axis("month").reset_index()
    long = data.melt("month", var_name="key", value_name="value").dropna(subset="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))
    tips = data
    if extra_tooltip is not None:                      # one more value per month, shown in the tooltip only
        tips = data.merge(extra_tooltip.rename("extra").rename_axis("month").reset_index(), on="month", how="left")

    low, high = float(long["value"].min()), float(long["value"].max())
    if zero_based:
        low = min(low, 0.0)
    ticks = nice_ticks(low, high)
    x = alt.X("month:T", axis=_time_axis(year_step, x_labels), scale=_time_scale(x_domain))
    y_axis = _inside_axis(y_format, ticks, money=money) if inside else _axis(y_format, ticks, money=money)
    y = alt.Y("value:Q", axis=y_axis, scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names,
                                                              range=[palette[n] for n in names]))
    dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[[4, 3] if n in dashed else [1, 0] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.5 if n in THIN or n in dashed else (2.5 if i == 0 else 1.75)
                             for i, n in enumerate(names)]))
    hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)

    layers = []
    if down is not None:
        layers.append(_shade_layer(down, x_domain, _time_axis(year_step, x_labels)))
    if area:
        first = long[long["series"] == names[0]]
        base = ticks[0] if area_base is None else area_base
        layers.append(alt.Chart(first).mark_area(
            color=_gradient(palette[names[0]], line_at_top=area_base is None or base <= low),
            interpolate="linear").encode(x=x, y=y, y2=alt.datum(base)))
    for name in reversed(names):                       # the first column is drawn last, on top of the others
        layers.append(alt.Chart(long[long["series"] == name]).mark_line(strokeJoin="round", strokeCap="round")
                      .encode(x=x, y=y, color=color, strokeDash=dash, strokeWidth=width))
    if end_points:
        last = long[(long["month"] == long["month"].max()) & ~long["series"].isin(dashed)]
        layers.append(alt.Chart(last).mark_point(size=46, filled=True, fill="white", strokeWidth=2.25, opacity=1)
                      .encode(x=x, y=y, color=color))
    layers.append(alt.Chart(long).mark_point(size=60, filled=True, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0))))
    tooltip = ([alt.Tooltip("month:T", title="Month", format="%b %Y")]
               + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=y_format if not money else ",.0f")
                  for k, n in zip(keys, names)]
               + ([alt.Tooltip("extra:Q", title=extra_title, format=extra_format)] if extra_tooltip is not None else []))
    layers.append(alt.Chart(tips).mark_rule(color="#223A6B", strokeWidth=1, strokeDash=[3, 3]).encode(
        x=alt.X("month:T", scale=_time_scale(x_domain)),
        opacity=alt.condition(hover, alt.value(0.35), alt.value(0)),
        tooltip=tooltip,
    ).add_params(hover))
    return layers, hover


def line_chart(wide: pd.DataFrame, *, y_format: str, height: int, money: bool = False,
               area: bool = False, area_base: float | None = None,
               dashed: tuple[str, ...] = (), zero_based: bool = True, end_points: bool = True,
               labels: dict[str, str] | None = None, x_domain=None, year_step: int = 1,
               down: pd.Series | None = None, colors: dict[str, str] | None = None) -> alt.LayerChart:
    """One line per column of `wide` over time, with a crosshair that reads out every series.

    Column names must be keys of SERIES_COLORS; `colors` replaces single colours of it (see
    benchmark_colors). `area` shades between the first column and
    `area_base` (default: the bottom of the axis) with a gradient; `dashed` columns are drawn
    dashed; `labels` renames the series in the tooltip; `year_step` labels every n-th year (for
    narrow charts); `down` (a boolean series by month) shades the months in which the trend was down.
    """
    layers, _ = _line_layers(wide, y_format=y_format, money=money, area=area, area_base=area_base, dashed=dashed,
                             zero_based=zero_based, end_points=end_points, labels=labels or {}, x_domain=x_domain,
                             year_step=year_step, down=down, colors=colors)
    return alt.layer(*layers).properties(height=height).configure(background="transparent").configure_view(stroke=None)


def _strip_layers(share: pd.Series, *, x_domain, label: str, down: pd.Series | None, hover=None,
                  inside: bool = False):
    data = share.rename("value").rename_axis("month").reset_index()
    x = alt.X("month:T", axis=_time_axis(), scale=_time_scale(x_domain))
    y = alt.Y("value:Q", axis=_inside_axis(".0%", [0, 1.0]) if inside else _axis(".0%", [0, 0.5, 1.0]),
              scale=alt.Scale(domain=[0, 1], nice=False))
    own_hover = hover is None
    if own_hover:
        hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover", clear="pointerout",
                                    empty=False)
    layers = []
    if down is not None:
        layers.append(_shade_layer(down, x_domain, _time_axis()))
    layers.append(alt.Chart(data).mark_area(interpolate="step-before", color=_gradient(STRATEGY, 0.30, 0.10),
                                            line={"color": STRATEGY, "strokeWidth": 1.5}).encode(x=x, y=y))
    rule = alt.Chart(data).mark_rule(color="#223A6B", strokeWidth=1, strokeDash=[3, 3]).encode(
        x=alt.X("month:T", scale=_time_scale(x_domain)), opacity=alt.condition(hover, alt.value(0.35), alt.value(0)),
        tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y"),
                 alt.Tooltip("value:Q", title=label, format=".0%")])
    layers.append(rule.add_params(hover) if own_hover else rule)
    return layers


def share_strip(share: pd.Series, *, height: int = 92, x_domain=None, label: str = "Equity share",
                down: pd.Series | None = None) -> alt.LayerChart:
    """The equity share held in each month as a stepped area between 0% and 100%."""
    layers = _strip_layers(share, x_domain=x_domain, label=label, down=down)
    return alt.layer(*layers).properties(height=height).configure(background="transparent").configure_view(stroke=None)


def growth_chart(wide: pd.DataFrame, share: pd.Series, *, y_format: str, money: bool, height: int,
                 strip_height: int = 78, dashed: tuple[str, ...] = (), labels: dict[str, str] | None = None,
                 x_domain=None, down: pd.Series | None = None,
                 colors: dict[str, str] | None = None) -> alt.VConcatChart:
    """The growth lines with the equity share as a strip underneath, on one time axis.

    Both parts share the x scale and the crosshair; the tooltip of the growth part also reads out
    the equity share held in that month.
    """
    layers, hover = _line_layers(wide, y_format=y_format, money=money, area=True, area_base=None, dashed=dashed,
                                 zero_based=True, end_points=True, labels=labels or {}, x_domain=x_domain,
                                 year_step=1, down=down, x_labels=False, extra_tooltip=share,
                                 extra_title="Equity share held", inside=True, colors=colors)
    top = alt.layer(*layers).properties(height=height)
    bottom = alt.layer(*_strip_layers(share, x_domain=x_domain, label="Equity share", down=down, hover=hover,
                                      inside=True)).properties(height=strip_height)
    return (alt.vconcat(top, bottom, spacing=6).resolve_scale(x="shared")
            .configure(background="transparent").configure_view(stroke=None).configure_concat(spacing=6))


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
    return chart.properties(height=height).configure(background="transparent").configure_view(stroke=None)


def year_bars(yearly: pd.DataFrame, *, height: int = 210, labels: dict[str, str] | None = None,
              colors: dict[str, str] | None = None) -> alt.LayerChart:
    """Grouped bars: one group per calendar year, the series side by side."""
    palette = _palette(colors)
    names = list(yearly.columns)
    long = yearly.rename_axis("year").reset_index().melt("year", var_name="series", value_name="value")
    long["label"] = long["series"].map(labels or {}).fillna(long["series"])
    ticks = nice_ticks(min(0.0, float(long["value"].min())), max(0.0, float(long["value"].max())))
    short_years = {"labelExpr": "'’' + slice(toString(datum.value), 2)"} if len(yearly) > 12 else {}
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, labelColor=AXIS_TEXT, domainColor=ZERO,
                                                  tickColor=ZERO, labelFontSize=11, **short_years),
                scale=alt.Scale(paddingInner=0.3, paddingOuter=0.1)),
        xOffset=alt.XOffset("series:N", sort=names, scale=alt.Scale(paddingInner=0.1)),
        y=alt.Y("value:Q", axis=_axis(".0%", ticks), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False)),
        color=alt.Color("series:N", legend=None, sort=names,
                        scale=alt.Scale(domain=names, range=[palette[n] for n in names])),
        tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("label:N", title="Series"),
                 alt.Tooltip("value:Q", title="Return", format="+.1%")],
    )
    zero = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(color=ZERO).encode(y="value:Q")
    return alt.layer(bars, zero).properties(height=height).configure(background="transparent").configure_view(stroke=None)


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
                            tickSize=4, tickMinStep=5, format="d"))
    y = alt.Y("value:Q", axis=_axis(",.0f", ticks, money=True), scale=alt.Scale(domain=[ticks[0], ticks[-1]], nice=False))
    color = alt.Color("series:N", legend=None, scale=alt.Scale(domain=names, range=[SERIES_COLORS[n] for n in names]))
    dash = alt.StrokeDash("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[[4, 3] if n in dashed else [1, 0] for n in names]))
    width = alt.StrokeWidth("series:N", legend=None, scale=alt.Scale(
        domain=names, range=[1.5 if n in THIN or n in dashed else 2.25 for n in names]))
    hover = alt.selection_point(fields=["age"], nearest=True, on="pointerover", clear="pointerout", empty=False)

    layers = []
    if mark_age is not None:
        window = pd.DataFrame({"from": [mark_age], "to": [mark_until]})
        layers.append(alt.Chart(window).mark_rect(color=DOWN, opacity=0.08).encode(
            x=alt.X("from:Q", scale=alt.Scale(domain=ages, nice=False)), x2="to:Q"))
    for name, band in bands.items():
        frame = band.rename_axis("age").reset_index()
        layers.append(alt.Chart(frame).mark_area(color=SERIES_COLORS[name],
                                                 opacity=0.16 if name == "Strategy" else 0.12).encode(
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
        tooltip=[alt.Tooltip("age:Q", title="Age", format=".0f")]
                + [alt.Tooltip(f"{k}:Q", title=labels.get(n, n), format=",.0f") for k, n in zip(keys, names)],
    ).add_params(hover))
    return alt.layer(*layers).properties(height=height).configure(background="transparent").configure_view(stroke=None)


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
                            tickSize=4, values=list(range(first_age, last_age + 1, 5)), format="d"))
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
    marker = alt.Chart(pd.DataFrame({"age": [marked_age]})).mark_rule(color=STRATEGY, strokeWidth=1.25,
                                                                      strokeDash=[2, 3]).encode(x=x)
    return alt.layer(area, lines, points, marker).properties(height=height).configure(background="transparent").configure_view(stroke=None)


# ---------------------------------------------------------------- small SVG images (data URIs) for st.html

def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def sparkline(series: list[pd.Series], colors: list[str], *, width: int = 112, height: int = 44,
              area_first: bool = True, widths: list[float] | None = None) -> str:
    """Small line chart of one or more series on a shared scale, as a data URI for an img tag."""
    values = [s.dropna() for s in series]
    low = min(float(v.min()) for v in values)
    high = max(float(v.max()) for v in values)
    span = max(high - low, 1e-6 * max(abs(high), abs(low), 1.0))    # a flat series stays a flat line
    pad = 3.0
    widths = widths or [2.0] + [1.4] * (len(values) - 1)

    def points(v: pd.Series) -> list[tuple[float, float]]:
        n = max(len(v) - 1, 1)
        return [(round(i / n * width, 2), round(pad + (1 - (float(x) - low) / span) * (height - 2 * pad), 2))
                for i, x in enumerate(v)]

    paths = []
    for i in reversed(range(len(values))):
        pts = points(values[i])
        line = " ".join(f"{x},{y}" for x, y in pts)
        if i == 0 and area_first:
            paths.append(f'<polygon points="0,{height} {line} {width},{height}" fill="url(#g)"/>')
        paths.append(f'<polyline points="{line}" fill="none" stroke="{colors[i]}" stroke-width="{widths[i]}" '
                     'stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>')
    gradient = (f'<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" '
                f'stop-color="{colors[0]}" stop-opacity="0.22"/><stop offset="1" stop-color="{colors[0]}" '
                'stop-opacity="0"/></linearGradient></defs>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" preserveAspectRatio="none">{gradient}{"".join(paths)}</svg>')
    return _data_uri(svg)


def sparkbars(values: pd.Series, *, width: int = 112, height: int = 44, up: str = STRATEGY,
              down: str = DOWN) -> str:
    """Small column chart (for example calendar-year returns) around a zero line, as a data URI."""
    v = values.dropna().astype(float)
    top, bottom = max(float(v.max()), 0.0), min(float(v.min()), 0.0)
    span = max(top - bottom, 1e-12)
    zero = height * top / span
    n = len(v)
    slot = width / max(n, 1)
    bar = max(slot * 0.62, 1.0)
    rects = []
    for i, x in enumerate(v):
        h = abs(x) / span * height
        y = zero - h if x >= 0 else zero
        rects.append(f'<rect x="{i * slot + (slot - bar) / 2:.2f}" y="{y:.2f}" width="{bar:.2f}" '
                     f'height="{max(h, 0.8):.2f}" rx="1" fill="{up if x >= 0 else down}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" preserveAspectRatio="none">{"".join(rects)}'
           f'<line x1="0" x2="{width}" y1="{zero:.2f}" y2="{zero:.2f}" stroke="{ZERO}" stroke-width="1"/></svg>')
    return _data_uri(svg)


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
