"""Notebook theme (matplotlib rcParams) and plain-table display."""
import warnings

import matplotlib as mpl
import pandas as pd
from IPython.display import Markdown, display

from .config import GRID, SURFACE, TEXT, TEXT2


def apply_style():
    """Matplotlib theme used by every figure, pandas display width, and silenced FutureWarnings."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    pd.set_option("display.width", 160)
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "figure.constrained_layout.use": True,
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": TEXT, "axes.labelcolor": TEXT2, "axes.labelsize": 9,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8.5,
    })


def show(df, fmt=None, caption=None, hide_index=True, precision=2):
    """Display a DataFrame as a plain pandas table with formatted numbers.
    `fmt` is one format string for every column or a dict {column: format string}."""
    out = df.copy()
    for c in out.columns:
        f = fmt.get(c) if isinstance(fmt, dict) else fmt
        col = out[c]
        if f and (isinstance(fmt, dict) or pd.api.types.is_numeric_dtype(col)):
            out[c] = ["–" if pd.isna(v) else f.format(v) for v in col]
        elif pd.api.types.is_bool_dtype(col):
            out[c] = col.astype(str)
        elif pd.api.types.is_integer_dtype(col):
            out[c] = [f"{v:,}" for v in col]
        elif pd.api.types.is_float_dtype(col):
            out[c] = ["–" if pd.isna(v) else f"{v:,.{precision}f}" for v in col]
        else:
            out[c] = col.astype(object).where(col.notna(), "–")
    if hide_index:
        out.index = [""] * len(out)
    if caption:
        display(Markdown(f"**{caption}**"))
    display(out)
