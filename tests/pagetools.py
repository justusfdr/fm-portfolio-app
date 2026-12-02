"""Helpers for the tests that run the page headless with Streamlit's test harness."""

import html
import io
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import streamlit as st
from pypdf import PdfReader

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")
TABS = ["Overview", "Savings plan", "Fund data", "Documents"]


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


def tab_text(page: AppTest, label: str) -> str:
    """Everything the open tab `label` wrote as HTML, markdown or captions (the page's stylesheet is not part of it)."""
    tab = next(tab for tab in page.tabs if tab.label == label)
    parts = [element.value for kind in ("html", "markdown", "caption") for element in tab.get(kind)]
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


def overview(page: AppTest) -> str:
    """The text of the Overview tab: what the fund aims for and how it works."""
    return plain(block(page, 'class="aims"') + " " + block(page, 'class="rule"'))


def key_figures(page: AppTest) -> str:
    """The HTML of the six key figures of the Track record tab."""
    return block(page, 'class="kf-grid"')


def small_cells(page: AppTest) -> dict[str, tuple[str, str]]:
    """The small figure cells of the open tab: label -> (value, note)."""
    pattern = r'<div class="kf-l">(.*?)</div><div class="kf-v small">(.*?)</div><div class="kf-r">(.*?)</div>'
    return {label: (plain(value), html.unescape(plain(note)))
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


def group(page: AppTest, key: str):
    """The choice (segmented control) with this key."""
    return next(widget for widget in page.get("button_group") if widget.key == key)


def read_pdf(pdf: bytes) -> tuple[int, str]:
    """Number of pages and the text of the PDF with every run of white space as one space."""
    reader = PdfReader(io.BytesIO(pdf))
    return len(reader.pages), " ".join(" ".join(page.extract_text() for page in reader.pages).split())


def factsheet_download(monkeypatch) -> dict:
    """Records the data of the page's factsheet button: downloads["factsheet"]() builds the PDF."""
    downloads, original = {}, st.download_button

    def record(*args, **kwargs):
        if kwargs.get("key") == "factsheet_button":
            downloads["factsheet"] = kwargs["data"]
        return original(*args, **kwargs)

    monkeypatch.setattr(st, "download_button", record)
    return downloads


def chart_lines(page: AppTest, marker: str = "Fund") -> pd.DataFrame:
    """The lines of the first chart whose specification mentions `marker`: one column per line (s0, s1, ...), by month."""
    for chart in page.get("vega_lite_chart"):
        if marker not in chart.proto.spec:
            continue
        frames = [pa.ipc.open_stream(dataset.data.data).read_all().to_pandas() for dataset in chart.proto.datasets]
        lines = pd.concat([frame for frame in frames if {"month", "key", "value"} <= set(frame.columns)])
        return lines.drop_duplicates(["month", "key"]).pivot(index="month", columns="key", values="value")
    raise LookupError(marker)
