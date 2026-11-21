"""Charts for the app, drawn with Altair.

Nothing is calculated here: every function only draws the numbers it is given.

Colour is reserved for the data: blue is the strategy, orange the benchmark.
The charts ask for the colours by name ("blue", "orange"); Streamlit replaces
the names with `blueColor` and `orangeColor` from .streamlit/config.toml, so
the colours follow the viewer's light or dark mode. Both pairs were checked
for colour-blind safety.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

STRATEGY, BENCHMARK = "blue", "orange"

# Colours that are not looked up by name: text inside heatmap cells and thin chart lines
INK = {"light": "#1c2430", "dark": "#e6e9ee"}
MUTED = "#8b9099"


def _legend(key: str | None) -> alt.Legend | None:
    """Legend above the chart. `key` is "line", "bar" or None: the legend key mirrors the mark."""
    if key == "line":
        return alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=2.5,
                          symbolSize=300, labelFontSize=13)
    if key == "bar":
        return alt.Legend(title=None, orient="top", symbolType="square", symbolStrokeWidth=0,
                          labelFontSize=13)
    return None


def _series_color(names: list[str], colors: dict[str, str], key: str | None) -> alt.Color:
    return alt.Color("series:N", sort=names, legend=_legend(key),
                     scale=alt.Scale(domain=names, range=[colors[name] for name in names]))


def line_chart(wide: pd.DataFrame, colors: dict[str, str], *, y_title: str, y_format: str,
               zero: bool = True, reference: float | None = None, dashed: tuple[str, ...] = (),
               end_points: bool = False, height: int = 320) -> alt.LayerChart:
    """One line per column of `wide` over time, with a crosshair that reads out every series.

    colors       {column: colour name}
    reference    y value of a thin horizontal reference line (for example beta = 1)
    dashed       columns drawn as a thinner dashed line (the same series under other settings)
    end_points   mark the last value of each solid line with a dot
    """
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]      # plain field names: labels may contain '.' or '^'
    data = wide.set_axis(keys, axis=1).rename_axis("month").reset_index()
    long = data.melt("month", var_name="key", value_name="value").dropna(subset="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))

    x = alt.X("month:T", title=None, axis=alt.Axis(format="%Y", labelOverlap=True))
    y = alt.Y("value:Q", title=y_title, axis=alt.Axis(format=y_format), scale=alt.Scale(zero=zero))
    key = "line" if len(names) > 1 else None
    color = _series_color(names, colors, key)
    dash = alt.StrokeDash("series:N", sort=names, legend=_legend(key), scale=alt.Scale(
        domain=names, range=[[5, 4] if name in dashed else [1, 0] for name in names]))
    is_dashed = alt.FieldOneOfPredicate(field="series", oneOf=list(dashed))
    hover = alt.selection_point(fields=["month"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)

    lines = alt.Chart(long).mark_line(strokeJoin="round", strokeCap="round").encode(
        x=x, y=y, color=color, strokeDash=dash,
        strokeWidth=alt.condition(is_dashed, alt.value(1.5), alt.value(2)))
    hover_points = alt.Chart(long).mark_circle(size=70).encode(
        x=x, y=y, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    crosshair = alt.Chart(data).mark_rule(color=MUTED).encode(
        x="month:T",
        opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
        tooltip=[alt.Tooltip("month:T", title="Month", format="%b %Y")]
                + [alt.Tooltip(f"{k}:Q", title=name, format=y_format) for k, name in zip(keys, names)],
    ).add_params(hover)

    layers = []
    if reference is not None:
        layers.append(alt.Chart(pd.DataFrame({"value": [reference]}))
                      .mark_rule(color=MUTED, opacity=0.7, strokeWidth=1).encode(y="value:Q"))
    layers += [lines, hover_points, crosshair]
    if end_points:
        last = long[(long["month"] == long["month"].max()) & ~long["series"].isin(dashed)]
        layers.append(alt.Chart(last).mark_circle(size=70, opacity=1).encode(x=x, y=y, color=color))
    return alt.layer(*layers).properties(height=height)


def year_bars(yearly: pd.DataFrame, colors: dict[str, str], *, y_title: str,
              height: int = 280) -> alt.LayerChart:
    """Grouped bars: one group per calendar year, one bar per column of `yearly`."""
    names = list(yearly.columns)
    long = (yearly.rename_axis("year").reset_index()
            .melt("year", var_name="series", value_name="value"))
    hover = alt.selection_point(on="pointerover", clear="pointerout", empty=False)

    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0),
                scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)),
        xOffset=alt.XOffset("series:N", sort=names, scale=alt.Scale(paddingInner=0.12)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=".0%")),
        color=_series_color(names, colors, "bar"),
        opacity=alt.condition(hover, alt.value(1), alt.value(0.85)),
        tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("value:Q", title="Return", format="+.1%")],
    ).add_params(hover)
    zero_line = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(
        color=MUTED, opacity=0.7, strokeWidth=1).encode(y="value:Q")
    return alt.layer(bars, zero_line).properties(height=height)


def ranked_bars(values: pd.Series, *, x_title: str, x_format: str, height_per_bar: int = 24
                ) -> alt.LayerChart:
    """Horizontal bars from zero, one per entry of `values`, in the order given."""
    data = values.rename("value").rename_axis("name").reset_index()
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=3, height={"band": 0.7}).encode(
        y=alt.Y("name:N", sort=list(data["name"]), title=None),
        x=alt.X("value:Q", title=x_title, axis=alt.Axis(format=x_format)),
        color=alt.value(STRATEGY),
        tooltip=[alt.Tooltip("name:N", title="Removed"), alt.Tooltip("value:Q", title=x_title,
                                                                     format=x_format)],
    )
    zero_line = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(
        color=MUTED, opacity=0.7, strokeWidth=1).encode(x="value:Q")
    return alt.layer(bars, zero_line).properties(height=height_per_bar * len(data) + 30)


def heatmap(table: pd.DataFrame, theme: str, *, value_format: str, limit: float,
            x_title: str, y_title: str, current: tuple[str, str] | None = None,
            reference: tuple[str, str] | None = None) -> alt.LayerChart:
    """Grid of labelled cells, one per row and column of `table`, in the table's order.

    Values above zero are blue, below zero red, and grey near zero (the colours
    come from `chartDivergingColors` in the theme). A value of +/- `limit` or
    beyond gets the full colour, so small differences stay pale.

    current      (row, column) of the cell with a solid outline
    reference    (row, column) of the cell with a dashed outline
    """
    rows, columns = [str(r) for r in table.index], [str(c) for c in table.columns]
    long = (table.set_axis(rows, axis=0).set_axis(columns, axis=1)
            .rename_axis(index="row", columns="column").stack().rename("value").reset_index())
    long["strong"] = long["value"].abs() / limit > 0.6       # cell colour far from the page colour

    x = alt.X("column:O", sort=columns, title=x_title,
              axis=alt.Axis(labelAngle=0, domain=False, ticks=False, labelPadding=8),
              scale=alt.Scale(paddingInner=0.04))
    y = alt.Y("row:O", sort=rows, title=y_title,
              axis=alt.Axis(domain=False, ticks=False, labelPadding=8, labelLimit=220),
              scale=alt.Scale(paddingInner=0.08))
    scale = alt.Scale(domain=[-limit, limit], domainMid=0, clamp=True)
    tooltip = [alt.Tooltip("row:O", title=y_title), alt.Tooltip("column:O", title=x_title),
               alt.Tooltip("value:Q", title="Value", format=value_format)]

    # Light mode: white text on strong cells, dark text on pale ones. Dark mode: light text throughout.
    weak_text = INK[theme]
    strong_text = "#ffffff" if theme == "light" else INK["dark"]
    cells = alt.Chart(long).mark_rect(cornerRadius=4).encode(
        x=x, y=y, color=alt.Color("value:Q", scale=scale, legend=None), tooltip=tooltip)
    labels = alt.Chart(long).mark_text(fontSize=13, fontWeight=500).encode(
        x=x, y=y, text=alt.Text("value:Q", format=value_format), tooltip=tooltip,
        color=alt.condition(alt.datum.strong, alt.value(strong_text), alt.value(weak_text)))
    layers = [cells, labels]
    for cell, dash in [(reference, [4, 3]), (current, [1, 0])]:
        if cell:
            chosen = long[(long["row"] == str(cell[0])) & (long["column"] == str(cell[1]))]
            layers.append(alt.Chart(chosen).mark_rect(cornerRadius=4, filled=False, stroke=INK[theme],
                                                      strokeWidth=2, strokeDash=dash).encode(x=x, y=y))
    return alt.layer(*layers).properties(height=44 * len(rows) + 44)
