"""Helpers for the tests that run the page headless with Streamlit's test harness."""

import json
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")
TABS = ["Savings plan", "Track record", "Method & data", "Documents"]


def open_page(tab: str | None = None, **settings) -> AppTest:
    """Run the page with a tab open and with settings as a visitor would have chosen them."""
    page = AppTest.from_file(APP, default_timeout=120)
    if tab:
        page.query_params["tab"] = tab
    for key, value in settings.items():
        page.session_state[key] = value
    return page.run()


def text(page: AppTest) -> str:
    """Everything the page wrote as HTML, markdown or captions."""
    parts = [element.value for kind in ("html", "markdown", "caption") for element in page.get(kind)]
    return "\n".join(str(part) for part in parts)


def plain(html: str) -> str:
    """The text of a piece of HTML without its tags."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def block(page: AppTest, marker: str) -> str:
    """The first HTML block that contains `marker`."""
    return next(element.value for element in page.get("html") if marker in element.value)


def hero(page: AppTest) -> str:
    """The text of the four figures in the dark band."""
    return plain(block(page, 'class="hero-figs"'))


def intro(page: AppTest) -> str:
    """The text of the section under the dark band: what the fund aims for and how it works."""
    return plain(block(page, 'class="aims"') + " " + block(page, 'class="rule"'))


def key_figures(page: AppTest) -> str:
    """The HTML of the six key figures of the Track record tab."""
    return block(page, 'class="kf-grid"')


def small_cells(page: AppTest) -> dict[str, tuple[str, str]]:
    """The small figure cells of the open tab: label -> (value, note)."""
    pattern = r'<div class="kf-l">(.*?)</div><div class="kf-v small">(.*?)</div><div class="kf-r">(.*?)</div>'
    return {label: (plain(value), plain(note))
            for element in page.get("html") for label, value, note in re.findall(pattern, element.value)}


def table_under(page: AppTest, title: str) -> list[list[str]]:
    """The table that follows the heading `title`: one list of cell texts per row, the header row first."""
    marker = f">{title}</h"
    element = block(page, marker)
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", element[element.index(marker):], flags=re.S)
    return [[plain(cell) for cell in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S)] for row in rows]


def chart_specs(page: AppTest) -> list[dict]:
    """The Vega-Lite specifications of the charts on the page, in their order."""
    return [json.loads(chart.proto.spec) for chart in page.get("vega_lite_chart")]


def widget_keys(page: AppTest) -> set[str]:
    """The keys of every input the page offers (choices, select boxes, number fields)."""
    return {widget.key for kind in ("button_group", "selectbox", "number_input", "slider", "select_slider",
                                    "radio", "checkbox", "toggle", "text_input")
            for widget in page.get(kind)}
