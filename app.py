from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st


CSV_PATH = Path("sentiment_results.csv")


st.set_page_config(
    page_title="Stock News Sentiment Dashboard",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_results(csv_path: Path) -> pd.DataFrame:
    """读取由 main.py 生成的情绪分析结果。"""
    df = pd.read_csv(csv_path)
    if "published_at" in df.columns:
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    if "sentiment_score" in df.columns:
        df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    return df


def build_chart_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """构造按股票聚合的平均情绪分数。"""
    chart_df = (
        df.groupby("symbol", dropna=False)["sentiment_score"]
        .mean()
        .reset_index()
        .sort_values(by="symbol")
    )
    chart_df = chart_df.rename(columns={"symbol": "股票", "sentiment_score": "平均情绪得分"})
    return chart_df


def render_wrapped_table(df: pd.DataFrame) -> None:
    """使用带自动换行的 HTML 表格展示新闻明细。"""
    styled_df = df.copy().fillna("")

    if "分数" in styled_df.columns:
        styled_df["分数"] = styled_df["分数"].apply(
            lambda value: "-" if value == "" else f"{float(value):.3f}"
        )

    def format_cell(value: object) -> str:
        text = html.escape(str(value))
        return text.replace("\n", "<br>")

    header_html = "".join(f"<th>{html.escape(column)}</th>" for column in styled_df.columns)
    row_html_parts: list[str] = []

    for _, row in styled_df.iterrows():
        cells = "".join(f"<td>{format_cell(value)}</td>" for value in row.tolist())
        row_html_parts.append(f"<tr>{cells}</tr>")

    table_html = f"""
    <style>
      .sentiment-table-wrapper {{
        max-height: 720px;
        overflow-y: auto;
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 16px;
        background: #ffffff;
        box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
      }}
      .sentiment-table {{
        width: 100%;
        border-collapse: collapse;
        table-layout: fixed;
        font-size: 14px;
      }}
      .sentiment-table thead th {{
        position: sticky;
        top: 0;
        z-index: 1;
        background: #f8fafc;
        color: #334155;
        text-align: left;
        font-weight: 700;
        padding: 12px 12px;
        border-bottom: 1px solid #e2e8f0;
      }}
      .sentiment-table tbody td {{
        padding: 12px 12px;
        border-bottom: 1px solid #eef2f7;
        vertical-align: top;
        color: #1e293b;
        white-space: normal;
        word-break: break-word;
        overflow-wrap: anywhere;
        line-height: 1.55;
      }}
      .sentiment-table tbody tr:nth-child(even) {{
        background: #fcfdff;
      }}
      .sentiment-table th:nth-child(1),
      .sentiment-table td:nth-child(1) {{
        width: 7%;
      }}
      .sentiment-table th:nth-child(2),
      .sentiment-table td:nth-child(2) {{
        width: 13%;
      }}
      .sentiment-table th:nth-child(3),
      .sentiment-table td:nth-child(3) {{
        width: 9%;
      }}
      .sentiment-table th:nth-child(4),
      .sentiment-table td:nth-child(4) {{
        width: 7%;
      }}
      .sentiment-table th:nth-child(5),
      .sentiment-table td:nth-child(5) {{
        width: 7%;
      }}
      .sentiment-table th:nth-child(6),
      .sentiment-table td:nth-child(6) {{
        width: 19%;
      }}
      .sentiment-table th:nth-child(7),
      .sentiment-table td:nth-child(7) {{
        width: 38%;
      }}
    </style>
    <div class="sentiment-table-wrapper">
      <table class="sentiment-table">
        <thead>
          <tr>{header_html}</tr>
        </thead>
        <tbody>
          {"".join(row_html_parts)}
        </tbody>
      </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


st.title("美股新闻情绪分析面板")
st.caption("数据来源：main.py 生成的 sentiment_results.csv")

if not CSV_PATH.exists():
    st.error("未找到 sentiment_results.csv，请先运行 `python main.py` 生成结果文件。")
    st.stop()

results_df = load_results(CSV_PATH)

if results_df.empty:
    st.warning("sentiment_results.csv 为空，请先运行数据抓取与分析流程。")
    st.stop()

chart_df = build_chart_dataframe(results_df)

col1, col2, col3 = st.columns(3)
col1.metric("总新闻数", f"{len(results_df)}")
col2.metric("股票数", f"{results_df['symbol'].nunique()}")
col3.metric(
    "整体平均情绪",
    f"{results_df['sentiment_score'].mean():.3f}" if results_df["sentiment_score"].notna().any() else "-",
)

st.subheader("平均情绪对比")
st.bar_chart(
    chart_df.set_index("股票"),
    height=320,
    color="#2563eb",
)

st.subheader("新闻明细表")

display_df = results_df.copy()
display_df = display_df.sort_values(by=["symbol", "published_at"], ascending=[True, False], na_position="last")
display_df["发布时间(UTC)"] = display_df["published_at"].dt.strftime("%Y-%m-%d %H:%M").fillna("-")
display_df["标题(中英对照)"] = display_df.get("headline_bilingual", display_df.get("headline", ""))

table_columns = [
    "symbol",
    "发布时间(UTC)",
    "source",
    "sentiment_label",
    "sentiment_score",
    "sentiment_reason",
    "标题(中英对照)",
]

rename_map = {
    "symbol": "股票",
    "source": "来源",
    "sentiment_label": "情绪",
    "sentiment_score": "分数",
    "sentiment_reason": "判断理由",
}

display_df = display_df[table_columns].rename(columns=rename_map)
render_wrapped_table(display_df)
