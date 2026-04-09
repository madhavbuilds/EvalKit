"""Gradio leaderboard app for EvalKit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_DIR / "leaderboard" / "results.json"
DATASETS_DIR = BASE_DIR / "datasets"
LANGUAGES = ["hindi", "gujarati", "marathi", "tamil", "bengali"]
TITLE_LANGS = [name.capitalize() for name in LANGUAGES]


def _safe_read_json(path: Path, default: Any) -> Any:
    """Read JSON from path with fallback default."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return default


def load_results() -> list[dict[str, Any]]:
    """Load leaderboard records."""
    data = _safe_read_json(RESULTS_PATH, [])
    return data if isinstance(data, list) else []


def _record_to_row(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize one result record into table row fields."""
    row = {
        "Model": str(record.get("model_name", "unknown")),
        "Language": str(record.get("language", "")).lower(),
        "Score": float(record.get("overall_score", 0.0)),
        "Date": str(record.get("timestamp", ""))[:10],
    }
    return row


def _latest_by_model_language(df: pd.DataFrame) -> pd.DataFrame:
    """Keep latest record for each model-language pair."""
    if df.empty:
        return df
    df = df.copy()
    df["date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(by=["Model", "Language", "date_dt"]).drop_duplicates(
        subset=["Model", "Language"],
        keep="last",
    )
    return df.drop(columns=["date_dt"])


def _build_wide_leaderboard(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build model-wise wide leaderboard table."""
    base = pd.DataFrame([_record_to_row(r) for r in records])
    if base.empty:
        cols = ["Model", *TITLE_LANGS, "Overall", "Date"]
        return pd.DataFrame(columns=cols)
    latest = _latest_by_model_language(base)
    pivot = latest.pivot_table(index="Model", columns="Language", values="Score", aggfunc="mean")
    pivot = pivot.reindex(columns=LANGUAGES)
    pivot.columns = TITLE_LANGS
    dates = latest.groupby("Model", as_index=True)["Date"].max()
    wide = pivot.reset_index()
    wide["Overall"] = wide[TITLE_LANGS].mean(axis=1, skipna=True)
    wide["Date"] = wide["Model"].map(dates)
    wide = wide.sort_values(by="Overall", ascending=False).reset_index(drop=True)
    return wide


def leaderboard_table() -> pd.io.formats.style.Styler:
    """Create leaderboard table with best-score highlighting."""
    df = _build_wide_leaderboard(load_results())
    if df.empty:
        return df.style
    numeric_cols = [*TITLE_LANGS, "Overall"]

    def highlight_best(col: pd.Series) -> list[str]:
        valid = pd.to_numeric(col, errors="coerce")
        top = valid.max()
        return ["background-color: #d1fae5; color: #062b13" if v == top and pd.notna(v) else "" for v in valid]

    return df.style.format(precision=3, na_rep="-").apply(highlight_best, subset=numeric_cols)


def _kpi_markdown(df: pd.DataFrame) -> str:
    """Build markdown KPI summary for leaderboard."""
    if df.empty:
        return "### No results yet"
    top_model = str(df.iloc[0]["Model"])
    top_score = float(df.iloc[0]["Overall"])
    total_models = df["Model"].nunique()
    runs = len(load_results())
    return (
        "### Live Snapshot\n"
        f"- **Top Model:** `{top_model}`\n"
        f"- **Top Overall:** `{top_score:.3f}`\n"
        f"- **Models on Board:** `{total_models}`\n"
        f"- **Total Runs Logged:** `{runs}`"
    )


def kpi_snapshot() -> str:
    """Return KPI markdown for UI card."""
    return _kpi_markdown(_build_wide_leaderboard(load_results()))


def chart_overall() -> pd.DataFrame:
    """Data for overall leaderboard bar chart."""
    df = _build_wide_leaderboard(load_results())
    if df.empty:
        return pd.DataFrame(columns=["Model", "Overall"])
    return df[["Model", "Overall"]]


def chart_language_scatter() -> pd.DataFrame:
    """Data for language-wise model scatter chart."""
    df = _build_wide_leaderboard(load_results())
    if df.empty:
        return pd.DataFrame(columns=["Model", "Language", "Score"])
    long_df = df.melt(id_vars=["Model"], value_vars=TITLE_LANGS, var_name="Language", value_name="Score")
    return long_df.dropna(subset=["Score"]).reset_index(drop=True)


def chart_trend() -> pd.DataFrame:
    """Data for score trend by date and model."""
    rows = [_record_to_row(r) for r in load_results()]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["Date", "Model", "Score"])
    trend = df.groupby(["Date", "Model"], as_index=False)["Score"].mean()
    trend = trend.sort_values(by="Date")
    return trend


def submit_results(payload: str) -> str:
    """Validate and append submitted result payload."""
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return "Invalid JSON payload."
    if not isinstance(data, dict):
        return "Result must be a JSON object."
    required = {"language", "model_name", "category_scores", "overall_score", "n_questions"}
    if not required.issubset(data.keys()):
        return f"Missing fields: {sorted(required - set(data.keys()))}"
    data["timestamp"] = data.get("timestamp") or datetime.now(timezone.utc).isoformat()
    existing = load_results()
    existing.append(data)
    RESULTS_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return "Result submitted successfully. Refresh Leaderboard tab to view."


def _load_questions() -> list[dict[str, Any]]:
    """Load all local question records for dataset explorer."""
    questions: list[dict[str, Any]] = []
    for language in LANGUAGES:
        q_path = DATASETS_DIR / language / "questions.jsonl"
        if not q_path.exists():
            continue
        for line in q_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                questions.append(json.loads(line))
    return questions


def explore_dataset(language: str, category: str, difficulty: str) -> pd.DataFrame:
    """Filter dataset records for explorer tab."""
    rows = _load_questions()
    if language != "all":
        rows = [r for r in rows if r.get("language") == language]
    if category != "all":
        rows = [r for r in rows if r.get("category") == category]
    if difficulty != "all":
        rows = [r for r in rows if r.get("difficulty") == difficulty]
    cols = ["id", "language", "script", "category", "difficulty", "domain", "prompt", "eval_type"]
    return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)


def _refresh_leaderboard_view() -> tuple[Any, str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Refresh table, KPI, and all leaderboard charts."""
    return leaderboard_table(), kpi_snapshot(), chart_overall(), chart_language_scatter(), chart_trend()


def _build_leaderboard_tab() -> None:
    """Render the leaderboard tab UI."""
    with gr.Tab("Leaderboard"):
        kpi = gr.Markdown(value=kpi_snapshot)
        table = gr.Dataframe(label="Leaderboard", value=leaderboard_table)
        with gr.Row():
            overall = gr.BarPlot(
                value=chart_overall,
                x="Model",
                y="Overall",
                title="Overall Model Ranking",
                tooltip=["Model", "Overall"],
                y_lim=[0, 1],
            )
            language_map = gr.ScatterPlot(
                value=chart_language_scatter,
                x="Language",
                y="Model",
                color="Score",
                size="Score",
                title="Language Coverage and Strength",
                tooltip=["Model", "Language", "Score"],
            )
        trend = gr.LinePlot(
            value=chart_trend,
            x="Date",
            y="Score",
            color="Model",
            title="Score Trend Over Time",
            tooltip=["Date", "Model", "Score"],
        )
        refresh = gr.Button("Refresh Dashboard", variant="primary")
        refresh.click(
            fn=_refresh_leaderboard_view,
            outputs=[table, kpi, overall, language_map, trend],
        )


def _build_submit_tab() -> None:
    """Render result submission tab UI."""
    with gr.Tab("Submit Results"):
        payload = gr.Textbox(lines=14, label="Paste EvalResult JSON")
        status = gr.Textbox(label="Submission Status")
        submit = gr.Button("Submit", variant="primary")
        submit.click(fn=submit_results, inputs=payload, outputs=status)


def _build_explorer_tab() -> None:
    """Render dataset explorer tab UI."""
    with gr.Tab("Dataset Explorer"):
        language = gr.Dropdown(["all", *LANGUAGES], value="all", label="Language")
        category = gr.Dropdown(
            ["all", "instruction_following", "real_world", "cultural", "hinglish", "safety"],
            value="all",
            label="Category",
        )
        difficulty = gr.Dropdown(["all", "easy", "medium", "hard"], value="all", label="Difficulty")
        explorer_table = gr.Dataframe(label="Questions")
        apply_filters = gr.Button("Apply Filters", variant="secondary")
        apply_filters.click(
            fn=explore_dataset,
            inputs=[language, category, difficulty],
            outputs=explorer_table,
        )


def _build_about_tab() -> None:
    """Render about tab UI."""
    with gr.Tab("About"):
        gr.Markdown(
            """
### What is EvalKit?
EvalKit benchmarks instruction-tuned/chat LLMs on India-specific conversational tasks across Hindi, Gujarati, Marathi, Tamil, and Bengali.

### Why this matters
Most existing benchmarks under-evaluate instruction following, code-switching, cultural context, and safety in real Indian usage.

### How to contribute
1. Add or improve JSONL questions under `datasets/<language>/questions.jsonl`.
2. Run `python -m evalkit.runner --model gpt4o --language all`.
3. Submit your results in the Submit Results tab.
            """
        )


def build_app() -> gr.Blocks:
    """Build Gradio interface with all EvalKit tabs."""
    css = """
    .gradio-container {max-width: 1320px !important;}
    .app-header {
      background: linear-gradient(120deg, #0f172a 0%, #1e293b 50%, #0b3a2a 100%);
      border: 1px solid #334155;
      border-radius: 14px;
      padding: 18px;
      margin-bottom: 14px;
    }
    .app-header h1 {margin: 0; color: #f8fafc; font-size: 2rem;}
    .app-header p {margin: 8px 0 0; color: #cbd5e1;}
    """
    with gr.Blocks(title="EvalKit Leaderboard", css=css, theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
<div class="app-header">
  <h1>EvalKit: Indic Instruction-Tuned LLM Benchmark</h1>
  <p>Leaderboard + Analytics for instruction-following performance across Indian languages.</p>
</div>
            """
        )
        _build_leaderboard_tab()
        _build_submit_tab()
        _build_explorer_tab()
        _build_about_tab()
    return demo


app = build_app()

if __name__ == "__main__":
    app.launch()
