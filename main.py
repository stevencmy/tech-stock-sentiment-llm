from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from json import JSONDecodeError
from typing import Any, Final

import pandas as pd
import requests
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, AuthenticationError, BadRequestError, NotFoundError, RateLimitError
from rich.console import Console
from rich.table import Table
from tenacity import (
    AsyncRetrying,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


console = Console()

FINNHUB_BASE_URL: Final[str] = "https://finnhub.io/api/v1/company-news"
REQUEST_TIMEOUT_SECONDS: Final[int] = 15
OPENAI_TIMEOUT_SECONDS: Final[int] = 60
OUTPUT_CSV_PATH: Final[str] = "sentiment_results.csv"
DEFAULT_TICKERS: Final[list[str]] = ["AAPL", "SNOW"]
DEFAULT_LOOKBACK_DAYS: Final[int] = 7
DEFAULT_MAX_NEWS_PER_SYMBOL: Final[int] = 20
DEFAULT_OPENAI_MODEL: Final[str] = "gpt-4o-mini"
DEFAULT_SENTIMENT_BATCH_SIZE: Final[int] = 8
DEFAULT_LLM_CONCURRENCY: Final[int] = 2
MIN_PYTHON_VERSION: Final[tuple[int, int]] = (3, 10)
PLACEHOLDER_API_KEYS: Final[set[str]] = {
    "",
    "your_finnhub_api_key_here",
    "demo",
    "replace_me",
}


class ConfigError(Exception):
    """配置无效时抛出的异常。"""


class NewsClientError(Exception):
    """新闻客户端的基础异常。"""


class RetryableNewsClientError(NewsClientError):
    """适合重试的新闻客户端异常。"""


class NonRetryableNewsClientError(NewsClientError):
    """不适合重试的新闻客户端异常。"""


class SentimentAnalysisError(Exception):
    """情绪分析模块的基础异常。"""


class RetryableSentimentError(SentimentAnalysisError):
    """适合重试的情绪分析异常。"""


class NonRetryableSentimentError(SentimentAnalysisError):
    """不适合重试的情绪分析异常。"""


@dataclass(frozen=True)
class AppConfig:
    """应用运行所需的配置。"""

    finnhub_api_key: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str | None
    tickers: list[str]
    lookback_days: int
    max_news_per_symbol: int
    request_timeout: int = REQUEST_TIMEOUT_SECONDS
    llm_timeout: int = OPENAI_TIMEOUT_SECONDS
    sentiment_batch_size: int = DEFAULT_SENTIMENT_BATCH_SIZE
    llm_concurrency: int = DEFAULT_LLM_CONCURRENCY


def load_config() -> AppConfig:
    """从 .env 和环境变量中加载配置。"""
    load_dotenv()

    finnhub_api_key: str = os.getenv("FINNHUB_API_KEY", "").strip()
    if finnhub_api_key.lower() in PLACEHOLDER_API_KEYS:
        raise ConfigError("缺少 FINNHUB_API_KEY，请先根据 .env.example 创建 .env 文件。")

    llm_api_key: str = os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "")).strip()
    if llm_api_key.lower() in PLACEHOLDER_API_KEYS:
        raise ConfigError(
            "缺少 LLM_API_KEY/OPENAI_API_KEY，请先在 .env 中配置 LLM API Key。"
        )

    llm_model: str = os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)).strip()
    if not llm_model:
        raise ConfigError("LLM_MODEL/OPENAI_MODEL 不能为空。")

    llm_base_url: str = os.getenv("LLM_BASE_URL", os.getenv("OPENAI_BASE_URL", "")).strip()

    raw_tickers: str = os.getenv("TICKERS", ",".join(DEFAULT_TICKERS)).strip()
    tickers: list[str] = [
        ticker.strip().upper()
        for ticker in raw_tickers.split(",")
        if ticker.strip()
    ]
    if not tickers:
        raise ConfigError("TICKERS 不能为空，例如 AAPL,SNOW。")

    lookback_days: int = parse_positive_int(
        raw_value=os.getenv("LOOKBACK_DAYS", str(DEFAULT_LOOKBACK_DAYS)),
        field_name="LOOKBACK_DAYS",
    )
    max_news_per_symbol: int = parse_positive_int(
        raw_value=os.getenv("MAX_NEWS_PER_SYMBOL", str(DEFAULT_MAX_NEWS_PER_SYMBOL)),
        field_name="MAX_NEWS_PER_SYMBOL",
    )
    llm_timeout: int = parse_positive_int(
        raw_value=os.getenv("LLM_TIMEOUT_SECONDS", os.getenv("OPENAI_TIMEOUT_SECONDS", str(OPENAI_TIMEOUT_SECONDS))),
        field_name="LLM_TIMEOUT_SECONDS",
    )
    sentiment_batch_size: int = parse_positive_int(
        raw_value=os.getenv("SENTIMENT_BATCH_SIZE", str(DEFAULT_SENTIMENT_BATCH_SIZE)),
        field_name="SENTIMENT_BATCH_SIZE",
    )
    llm_concurrency: int = parse_positive_int(
        raw_value=os.getenv("LLM_CONCURRENCY", str(DEFAULT_LLM_CONCURRENCY)),
        field_name="LLM_CONCURRENCY",
    )

    return AppConfig(
        finnhub_api_key=finnhub_api_key,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        llm_base_url=llm_base_url or None,
        tickers=tickers,
        lookback_days=lookback_days,
        max_news_per_symbol=max_news_per_symbol,
        llm_timeout=llm_timeout,
        sentiment_batch_size=sentiment_batch_size,
        llm_concurrency=llm_concurrency,
    )


def validate_runtime() -> None:
    """校验 Python 运行时版本是否满足项目要求。"""
    current_version: tuple[int, int] = (sys.version_info.major, sys.version_info.minor)
    if current_version < MIN_PYTHON_VERSION:
        required = f"{MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}"
        current = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        raise ConfigError(
            f"当前 Python 版本为 {current}，项目要求 Python {required}+。"
        )


def parse_positive_int(raw_value: str, field_name: str) -> int:
    """解析正整数配置项。"""
    try:
        value: int = int(raw_value)
    except ValueError as exc:
        raise ConfigError(f"{field_name} 必须是正整数，当前值为 {raw_value!r}。") from exc

    if value <= 0:
        raise ConfigError(f"{field_name} 必须大于 0，当前值为 {value}。")

    return value


def build_date_range(lookback_days: int) -> tuple[str, str]:
    """根据回看天数构造 Finnhub 所需的日期区间。"""
    today_utc: datetime = datetime.now(timezone.utc)
    start_utc: datetime = today_utc - timedelta(days=lookback_days)
    return start_utc.strftime("%Y-%m-%d"), today_utc.strftime("%Y-%m-%d")


def build_preflight_date_range() -> tuple[str, str]:
    """构造启动预检查使用的轻量日期区间。"""
    today_utc: datetime = datetime.now(timezone.utc)
    start_utc: datetime = today_utc - timedelta(days=1)
    return start_utc.strftime("%Y-%m-%d"), today_utc.strftime("%Y-%m-%d")


class FinnhubNewsClient:
    """负责调用 Finnhub Company News API。"""

    def __init__(self, api_key: str, timeout: int) -> None:
        """初始化 API 客户端。"""
        self._api_key = api_key
        self._timeout = timeout
        self._session = requests.Session()

    def fetch_company_news(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> list[dict[str, Any]]:
        """拉取单个股票在日期区间内的新闻。"""
        params: dict[str, str] = {
            "symbol": symbol,
            "from": start_date,
            "to": end_date,
            "token": self._api_key,
        }

        retrying = Retrying(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(RetryableNewsClientError),
            reraise=True,
        )

        try:
            for attempt in retrying:
                with attempt:
                    return self._request_json(params=params)
        except NonRetryableNewsClientError:
            raise
        except RetryableNewsClientError as exc:
            raise NewsClientError(f"{symbol} 新闻请求失败：{exc}") from exc

        return []

    def _request_json(self, params: dict[str, str]) -> list[dict[str, Any]]:
        """执行单次 HTTP 请求，并将响应解析为 JSON 列表。"""
        symbol: str = params["symbol"]

        try:
            response = self._session.get(
                FINNHUB_BASE_URL,
                params=params,
                timeout=self._timeout,
            )
        except requests.Timeout as exc:
            raise RetryableNewsClientError(f"{symbol} 请求超时。") from exc
        except requests.ConnectionError as exc:
            raise RetryableNewsClientError(f"{symbol} 网络连接失败。") from exc
        except requests.RequestException as exc:
            raise RetryableNewsClientError(f"{symbol} 请求异常：{exc}") from exc

        if response.status_code == 429:
            raise RetryableNewsClientError(f"{symbol} 触发 API 限频，稍后重试。")
        if response.status_code >= 500:
            raise RetryableNewsClientError(
                f"{symbol} 服务端错误，HTTP {response.status_code}。"
            )
        if response.status_code in {401, 403}:
            raise NonRetryableNewsClientError(
                f"{symbol} API Key 无效或无权限，HTTP {response.status_code}。"
            )
        if response.status_code >= 400:
            raise NonRetryableNewsClientError(
                f"{symbol} 请求无效，HTTP {response.status_code}，响应：{response.text[:200]}"
            )

        try:
            payload: Any = response.json()
        except JSONDecodeError as exc:
            raise RetryableNewsClientError(f"{symbol} 响应 JSON 解析失败。") from exc

        if not isinstance(payload, list):
            raise NonRetryableNewsClientError(
                f"{symbol} API 返回结构异常，预期为列表，实际为 {type(payload).__name__}。"
            )

        return payload


def validate_api_key(config: AppConfig) -> FinnhubNewsClient:
    """启动时预检查 API Key 是否有效。"""
    symbol: str = config.tickers[0]
    start_date, end_date = build_preflight_date_range()
    client = FinnhubNewsClient(
        api_key=config.finnhub_api_key,
        timeout=config.request_timeout,
    )

    console.print(
        f"[bold blue]正在验证[/bold blue] Finnhub API Key，测试标的 {symbol}，区间 {start_date} -> {end_date}"
    )

    try:
        client.fetch_company_news(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
        )
    except NonRetryableNewsClientError as exc:
        raise ConfigError(f"Finnhub API Key 预检查失败：{exc}") from exc
    except NewsClientError as exc:
        raise ConfigError(f"Finnhub API 预检查失败：{exc}") from exc

    console.print("[green]Finnhub API Key 验证通过。[/green]")
    return client


def normalize_news_items(
    symbol: str,
    items: list[dict[str, Any]],
    max_items: int,
) -> pd.DataFrame:
    """将原始新闻列表清洗并转换为标准化 DataFrame。"""
    rows: list[dict[str, Any]] = []

    for item in items:
        headline: str = safe_str(item.get("headline"))
        summary: str = safe_str(item.get("summary"))
        if not headline and not summary:
            continue

        rows.append(
            {
                "symbol": symbol,
                "news_id": item.get("id"),
                "published_at": parse_unix_timestamp(item.get("datetime")),
                "headline": headline,
                "summary": summary,
                "source": safe_str(item.get("source")) or "Unknown",
                "url": safe_str(item.get("url")),
                "category": safe_str(item.get("category")),
                "related": safe_str(item.get("related")),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "symbol",
                "news_id",
                "published_at",
                "headline",
                "summary",
                "source",
                "url",
                "category",
                "related",
            ]
        )

    df = pd.DataFrame(rows)

    # 先按发布时间倒序，确保展示的是最新新闻。
    df = df.sort_values(by="published_at", ascending=False, na_position="last")

    # 优先按 news_id 去重；若某些记录缺少 id，再用标题和链接兜底去重。
    if df["news_id"].notna().any():
        df = df.drop_duplicates(subset=["symbol", "news_id"], keep="first")
    df = df.drop_duplicates(subset=["symbol", "headline", "url"], keep="first")

    df = df.head(max_items).reset_index(drop=True)
    return df


def safe_str(value: Any) -> str:
    """将任意输入安全转换为去首尾空白的字符串。"""
    if value is None:
        return ""
    return str(value).strip()


def parse_unix_timestamp(value: Any) -> pd.Timestamp:
    """将 Unix 秒级时间戳转换为 UTC 时间。"""
    try:
        if value is None or value == "":
            return pd.NaT
        return pd.to_datetime(int(value), unit="s", utc=True)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


class OpenAISentimentClient:
    """负责调用 OpenAI 兼容接口进行金融新闻情绪分析。"""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: int,
        base_url: str | None = None,
    ) -> None:
        """初始化 LLM 情绪分析客户端。"""
        self._model = model
        self._base_url = base_url
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": 0,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = AsyncOpenAI(**client_kwargs)

    def validate_connection(self) -> None:
        """启动时预检查 LLM API Key 和模型是否可用。"""
        asyncio.run(self._validate_connection_async())

    async def _validate_connection_async(self) -> None:
        """异步执行 LLM 预检查。"""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
            },
            "required": ["ok"],
            "additionalProperties": False,
        }

        prompt = "只返回 JSON。将 ok 设为 true。"
        result = await self._request_structured_output(
            payload=prompt,
            schema_name="llm_preflight",
            schema=schema,
        )

        if not isinstance(result, dict) or result.get("ok") is not True:
            raise NonRetryableSentimentError("LLM 预检查响应不符合预期。")

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        batch_size: int,
        concurrency: int,
    ) -> pd.DataFrame:
        """按批次分析新闻情绪，并返回带分数与理由的 DataFrame。"""
        return asyncio.run(
            self._analyze_dataframe_async(
                df=df,
                batch_size=batch_size,
                concurrency=concurrency,
            )
        )

    async def _analyze_dataframe_async(
        self,
        df: pd.DataFrame,
        batch_size: int,
        concurrency: int,
    ) -> pd.DataFrame:
        """异步按批次分析新闻情绪，并控制并发量。"""
        if df.empty:
            return df.copy()

        result_df = df.copy().reset_index(drop=True)
        result_df["llm_row_id"] = result_df.index.map(lambda idx: f"row_{idx}")
        semaphore = asyncio.Semaphore(concurrency)
        tasks: list[asyncio.Task[pd.DataFrame]] = []
        for start in range(0, len(result_df), batch_size):
            batch_df = result_df.iloc[start : start + batch_size].copy()
            tasks.append(
                asyncio.create_task(
                    self._analyze_batch_with_fallback(
                        batch_df=batch_df,
                        semaphore=semaphore,
                    )
                )
            )

        sentiment_frames = await asyncio.gather(*tasks)

        sentiment_df = pd.concat(sentiment_frames, ignore_index=True)
        merged_df = result_df.merge(sentiment_df, on="llm_row_id", how="left")
        merged_df["sentiment_score"] = pd.to_numeric(
            merged_df["sentiment_score"],
            errors="coerce",
        )
        return merged_df.drop(columns=["llm_row_id"])

    async def _analyze_batch_with_fallback(
        self,
        batch_df: pd.DataFrame,
        semaphore: asyncio.Semaphore,
    ) -> pd.DataFrame:
        """在并发控制下分析批次，并为失败批次提供兜底结果。"""
        async with semaphore:
            try:
                return await self._analyze_batch(batch_df)
            except SentimentAnalysisError as exc:
                console.print(
                    f"[yellow]LLM 批次分析失败，准备降级为逐条重试：{exc}[/yellow]"
                )
                return await self._analyze_batch_row_by_row(batch_df)

    async def _analyze_batch_row_by_row(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        """当批次请求失败时，逐条重试，尽量减少整批丢失。"""
        frames: list[pd.DataFrame] = []
        for _, row in batch_df.iterrows():
            single_row_df = pd.DataFrame([row.to_dict()])
            try:
                frames.append(await self._analyze_batch(single_row_df))
            except SentimentAnalysisError as exc:
                row_id = safe_str(row.get("llm_row_id"))
                console.print(
                    f"[red]LLM 单条分析失败，row_id={row_id}，已兜底：{exc}[/red]"
                )
                frames.append(build_failed_sentiment_frame(single_row_df))

        return pd.concat(frames, ignore_index=True)

    async def _analyze_batch(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        """对单个批次执行 LLM 情绪分析。"""
        articles: list[dict[str, Any]] = []
        for row in batch_df.itertuples(index=False):
            articles.append(
                {
                    "row_id": row.llm_row_id,
                    "symbol": row.symbol,
                    "headline": row.headline,
                    "summary": row.summary,
                    "source": row.source,
                }
            )

        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "row_id": {"type": "string"},
                            "sentiment_score": {
                                "type": "number",
                                "minimum": -1,
                                "maximum": 1,
                            },
                            "sentiment_label": {
                                "type": "string",
                                "enum": ["正面", "中性", "负面"],
                            },
                            "reason": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 60,
                            },
                        },
                        "required": [
                            "row_id",
                            "sentiment_score",
                            "sentiment_label",
                            "reason",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["results"],
            "additionalProperties": False,
        }

        prompt_payload: str = json.dumps(
            {
                "task": "分析与股票短期情绪相关的新闻",
                "rules": [
                    "只基于 headline 和 summary 判断该新闻对相关股票的短期市场情绪。",
                    "sentiment_score 取值范围必须在 -1 到 1 之间。",
                    "reason 必须是中文一句话，简短且具体。",
                    "不要输出 schema 之外的字段。",
                ],
                "articles": articles,
            },
            ensure_ascii=False,
        )

        payload = await self._request_structured_output(
            payload=prompt_payload,
            schema_name="financial_news_sentiment_batch",
            schema=schema,
        )

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise RetryableSentimentError("LLM 返回结构异常。")

        parsed_rows: list[dict[str, Any]] = []
        for item in payload["results"]:
            row_id: str = safe_str(item.get("row_id"))
            if not row_id:
                continue

            score = clamp_sentiment_score(item.get("sentiment_score"))
            label = normalize_sentiment_label(
                raw_label=safe_str(item.get("sentiment_label")),
                score=score,
            )
            reason = safe_str(item.get("reason")) or "模型未返回理由"

            parsed_rows.append(
                {
                    "llm_row_id": row_id,
                    "sentiment_score": score,
                    "sentiment_label": label,
                    "sentiment_reason": reason,
                }
            )

        if not parsed_rows:
            raise RetryableSentimentError("LLM 未返回任何有效情绪结果。")

        parsed_df = pd.DataFrame(parsed_rows)
        fallback_df = build_failed_sentiment_frame(batch_df)
        merged_df = fallback_df.merge(parsed_df, on="llm_row_id", how="left", suffixes=("_fallback", ""))

        merged_df["sentiment_score"] = merged_df["sentiment_score"].combine_first(
            merged_df["sentiment_score_fallback"]
        )
        merged_df["sentiment_label"] = merged_df["sentiment_label"].combine_first(
            merged_df["sentiment_label_fallback"]
        )
        merged_df["sentiment_reason"] = merged_df["sentiment_reason"].combine_first(
            merged_df["sentiment_reason_fallback"]
        )

        return merged_df[["llm_row_id", "sentiment_score", "sentiment_label", "sentiment_reason"]]

    async def _request_structured_output(
        self,
        payload: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """请求 OpenAI 兼容 Responses API，并解析结构化 JSON。"""
        retrying = AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(RetryableSentimentError),
            reraise=True,
        )

        try:
            async for attempt in retrying:
                with attempt:
                    return await self._request_structured_output_once(
                        payload=payload,
                        schema_name=schema_name,
                        schema=schema,
                    )
        except AuthenticationError as exc:
            raise NonRetryableSentimentError("LLM_API_KEY/OPENAI_API_KEY 无效或无权限。") from exc
        except BadRequestError as exc:
            raise NonRetryableSentimentError(f"LLM 请求无效：{exc}") from exc
        except NotFoundError as exc:
            raise NonRetryableSentimentError(
                "LLM 端点或模型不存在。当前兼容接口可能不支持 Responses API，"
                "也可能是 LLM_BASE_URL / LLM_MODEL 配置错误。"
            ) from exc
        except RateLimitError as exc:
            quota_error = detect_insufficient_quota(exc)
            if quota_error:
                raise NonRetryableSentimentError(quota_error) from exc
            raise RetryableSentimentError(f"LLM 触发限频：{exc}") from exc
        except APIConnectionError as exc:
            raise RetryableSentimentError(f"LLM 网络连接失败：{exc}") from exc
        except APIStatusError as exc:
            if getattr(exc, "status_code", 500) >= 500:
                raise RetryableSentimentError(f"LLM 服务端错误：{exc}") from exc
            raise NonRetryableSentimentError(f"LLM 请求失败：{exc}") from exc
        except JSONDecodeError as exc:
            raise RetryableSentimentError("LLM 返回内容不是有效 JSON。") from exc

        raise RetryableSentimentError("LLM 请求未返回结果。")

    async def _request_structured_output_once(
        self,
        payload: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """单次请求结构化输出，优先 Responses，不支持时回退到 Chat Completions。"""
        try:
            response = await self._client.responses.create(
                model=self._model,
                instructions=(
                    "You are a senior financial-news sentiment analyst. "
                    "Judge short-term stock-market sentiment from each news item. "
                    "Return strict JSON only."
                ),
                input=payload,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    }
                },
            )
            output_text = safe_str(response.output_text)
            if not output_text:
                raise RetryableSentimentError("LLM 返回了空文本。")
            return json.loads(output_text)
        except NotFoundError:
            return await self._request_via_chat_completions(
                payload=payload,
                schema=schema,
            )

    async def _request_via_chat_completions(
        self,
        payload: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """兼容不支持 Responses API 的提供方，例如 Gemini 的 OpenAI 兼容层。"""
        completion = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior financial-news sentiment analyst. "
                        "Judge short-term stock-market sentiment from each news item. "
                        "Return a valid JSON object only. "
                        "Do not use markdown fences. "
                        f"The JSON must satisfy this schema: {json.dumps(schema, ensure_ascii=False)}"
                    ),
                },
                {
                    "role": "user",
                    "content": payload,
                },
            ],
            temperature=0.1,
        )

        message = completion.choices[0].message
        content = extract_message_text(message.content)
        if not content:
            raise RetryableSentimentError("LLM chat.completions 返回了空文本。")

        normalized_content = strip_json_fence(content)
        return json.loads(normalized_content)


def validate_llm_api(config: AppConfig) -> OpenAISentimentClient:
    """启动时预检查 LLM 配置。"""
    console.print(
        f"[bold blue]正在验证[/bold blue] LLM 情绪分析配置，模型 {config.llm_model}"
    )
    client = OpenAISentimentClient(
        api_key=config.llm_api_key,
        model=config.llm_model,
        timeout=config.llm_timeout,
        base_url=config.llm_base_url,
    )

    try:
        client.validate_connection()
    except NonRetryableSentimentError as exc:
        raise ConfigError(f"LLM 配置错误：{exc}") from exc
    except SentimentAnalysisError as exc:
        raise ConfigError(f"LLM 预检查失败：{exc}") from exc

    console.print("[green]LLM 情绪分析配置验证通过。[/green]")
    return client


def analyze_sentiment(
    df: pd.DataFrame,
    client: OpenAISentimentClient,
    batch_size: int,
    concurrency: int,
) -> pd.DataFrame:
    """使用 LLM 对新闻标题与摘要进行情绪分析。"""
    return client.analyze_dataframe(
        df=df,
        batch_size=batch_size,
        concurrency=concurrency,
    )


def build_failed_sentiment_frame(df: pd.DataFrame) -> pd.DataFrame:
    """构造失败批次的兜底情绪结果。"""
    return pd.DataFrame(
        {
            "llm_row_id": df["llm_row_id"].tolist(),
            "sentiment_score": [pd.NA] * len(df),
            "sentiment_label": ["未知"] * len(df),
            "sentiment_reason": ["LLM 分析失败"] * len(df),
        }
    )


def clamp_sentiment_score(raw_score: Any) -> float | None:
    """将模型返回的分数裁剪到 -1 到 1 范围。"""
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return None

    return max(-1.0, min(1.0, score))


def normalize_sentiment_label(raw_label: str, score: float | None) -> str:
    """规范化模型返回的标签；若标签异常，则根据分数回推。"""
    if raw_label in {"正面", "中性", "负面"}:
        return raw_label
    return map_sentiment_label(score)


def detect_insufficient_quota(exc: RateLimitError) -> str | None:
    """识别额度不足类错误，并返回更明确的提示。"""
    response_body = getattr(exc, "body", None)
    if not isinstance(response_body, dict):
        return None

    error_body = response_body.get("error")
    if not isinstance(error_body, dict):
        return None

    error_code = safe_str(error_body.get("code"))
    error_type = safe_str(error_body.get("type"))
    error_message = safe_str(error_body.get("message"))

    if error_code == "insufficient_quota" or "insufficient_quota" in error_type:
        return (
            "当前 LLM 账户额度不足或未开通计费，无法继续调用。"
            "请补充余额/启用 billing，或在 .env 中改用其他 OpenAI 兼容端点。"
        )
    if "quota" in error_message.lower():
        return (
            "当前 LLM 账户可用额度不足，无法继续调用。"
            "请检查计费与配额，或切换到其他 OpenAI 兼容端点。"
        )
    return None


def extract_message_text(content: Any) -> str:
    """从 chat.completions 的 message.content 中提取文本。"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(safe_str(item.get("text")))
        return "\n".join(part for part in text_parts if part).strip()
    return safe_str(content)


def strip_json_fence(text: str) -> str:
    """去掉模型可能返回的 Markdown JSON 代码块包裹。"""
    stripped = text.strip()
    if stripped.startswith("```json"):
        stripped = stripped[len("```json") :].strip()
    elif stripped.startswith("```"):
        stripped = stripped[len("```") :].strip()

    if stripped.endswith("```"):
        stripped = stripped[:-3].strip()

    return stripped


def translate_headlines(df: pd.DataFrame) -> pd.DataFrame:
    """将新闻标题翻译为中文，并生成中英对照展示字段。"""
    if df.empty:
        return df.copy()

    result_df = df.copy()
    translator = GoogleTranslator(source="auto", target="zh-CN")
    translation_cache: dict[str, str] = {}

    # 只对唯一标题做翻译，减少重复网络请求并降低失败概率。
    unique_headlines = [
        headline
        for headline in result_df["headline"].fillna("").astype(str).unique().tolist()
        if headline.strip()
    ]

    for headline in unique_headlines:
        translation_cache[headline] = translate_text(
            text=headline,
            translator=translator,
        )

    result_df["headline_zh"] = result_df["headline"].apply(
        lambda headline: translation_cache.get(safe_str(headline), "")
    )
    result_df["headline_bilingual"] = result_df.apply(build_bilingual_headline, axis=1)
    return result_df


def translate_text(text: str, translator: GoogleTranslator) -> str:
    """翻译单条标题，失败时回退为占位提示。"""
    normalized_text = safe_str(text)
    if not normalized_text:
        return ""

    try:
        translated_text = safe_str(translator.translate(normalized_text))
    except Exception as exc:
        console.print(
            f"[yellow]标题翻译失败，已回退原文：{normalized_text[:60]}... 原因：{exc}[/yellow]"
        )
        return "中文翻译暂不可用"

    return translated_text or "中文翻译暂不可用"


def build_bilingual_headline(row: pd.Series) -> str:
    """构造中英对照标题文本。"""
    headline_en = safe_str(row.get("headline"))
    headline_zh = safe_str(row.get("headline_zh"))

    if not headline_en and not headline_zh:
        return "(无标题)"
    if not headline_zh:
        return headline_en or "(无标题)"
    return f"{headline_en}\n{headline_zh}"


def map_sentiment_label(score: float | None) -> str:
    """将情绪分数映射为可读标签。"""
    if score is None or pd.isna(score):
        return "未知"
    if score >= 0.05:
        return "正面"
    if score <= -0.05:
        return "负面"
    return "中性"


def build_summary_table(df: pd.DataFrame) -> Table:
    """构建按股票聚合的情绪摘要表。"""
    table = Table(title="股票新闻情绪摘要", show_lines=False)
    table.add_column("股票", style="cyan", justify="center")
    table.add_column("新闻数", justify="right")
    table.add_column("平均情绪", justify="right")
    table.add_column("正面数", justify="right")
    table.add_column("中性数", justify="right")
    table.add_column("负面数", justify="right")
    table.add_column("未知数", justify="right")

    if df.empty:
        table.add_row("-", "0", "-", "0", "0", "0", "0")
        return table

    grouped = (
        df.groupby("symbol", dropna=False)
        .agg(
            news_count=("symbol", "size"),
            avg_sentiment=("sentiment_score", "mean"),
            positive_count=("sentiment_label", lambda values: (values == "正面").sum()),
            neutral_count=("sentiment_label", lambda values: (values == "中性").sum()),
            negative_count=("sentiment_label", lambda values: (values == "负面").sum()),
            unknown_count=("sentiment_label", lambda values: (values == "未知").sum()),
        )
        .reset_index()
    )

    for row in grouped.itertuples(index=False):
        avg_sentiment = "-" if pd.isna(row.avg_sentiment) else f"{row.avg_sentiment:.3f}"
        table.add_row(
            row.symbol,
            str(row.news_count),
            avg_sentiment,
            str(row.positive_count),
            str(row.neutral_count),
            str(row.negative_count),
            str(row.unknown_count),
        )

    return table


def build_detail_table(df: pd.DataFrame) -> Table:
    """构建新闻明细表。"""
    table = Table(title="最新新闻明细", show_lines=True)
    table.add_column("股票", style="cyan", justify="center")
    table.add_column("发布时间(UTC)", style="magenta")
    table.add_column("来源", style="green")
    table.add_column("情绪", justify="center")
    table.add_column("分数", justify="right")
    table.add_column("判断理由", overflow="fold")
    table.add_column("标题(中英对照)", overflow="fold")

    if df.empty:
        table.add_row("-", "-", "-", "-", "-", "-", "没有可展示的新闻数据")
        return table

    display_df = df.sort_values(
        by=["symbol", "published_at"],
        ascending=[True, False],
        na_position="last",
    )

    for row in display_df.itertuples(index=False):
        published_at: str = (
            row.published_at.strftime("%Y-%m-%d %H:%M")
            if pd.notna(row.published_at)
            else "-"
        )

        score_text = (
            f"{float(row.sentiment_score):.3f}"
            if pd.notna(row.sentiment_score)
            else "-"
        )

        table.add_row(
            row.symbol,
            published_at,
            row.source or "-",
            row.sentiment_label,
            score_text,
            getattr(row, "sentiment_reason", "-"),
            getattr(row, "headline_bilingual", row.headline or "(无标题)"),
        )

    return table


def print_report(df: pd.DataFrame) -> None:
    """使用 rich 打印最终结果。"""
    console.print()
    console.print(build_summary_table(df))
    console.print()
    console.print(build_detail_table(df))
    console.print()


def save_results_csv(df: pd.DataFrame, output_path: str = OUTPUT_CSV_PATH) -> None:
    """将分析结果保存为 CSV，供后续图形界面读取。"""
    export_columns = [
        "symbol",
        "published_at",
        "source",
        "headline",
        "headline_zh",
        "headline_bilingual",
        "summary",
        "url",
        "sentiment_label",
        "sentiment_score",
        "sentiment_reason",
    ]

    result_df = df.copy()
    available_columns = [column for column in export_columns if column in result_df.columns]

    if "published_at" in result_df.columns:
        result_df["published_at"] = result_df["published_at"].apply(
            lambda value: value.isoformat() if pd.notna(value) else ""
        )

    result_df[available_columns].to_csv(output_path, index=False, encoding="utf-8-sig")
    console.print(f"[green]分析结果已保存到 {output_path}[/green]")


def collect_news_dataframe(config: AppConfig, client: FinnhubNewsClient) -> pd.DataFrame:
    """按股票批量拉取并清洗新闻数据。"""
    start_date, end_date = build_date_range(config.lookback_days)
    frames: list[pd.DataFrame] = []

    for symbol in config.tickers:
        console.print(
            f"[bold blue]正在拉取[/bold blue] {symbol} 新闻，区间 {start_date} -> {end_date}"
        )
        try:
            items = client.fetch_company_news(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            symbol_df = normalize_news_items(
                symbol=symbol,
                items=items,
                max_items=config.max_news_per_symbol,
            )
            if symbol_df.empty:
                console.print(
                    f"[yellow]{symbol} 在该区间内没有可用于分析的新闻。[/yellow]"
                )
                continue
            frames.append(symbol_df)
        except NonRetryableNewsClientError as exc:
            console.print(f"[red]{symbol} 请求失败（不可重试）：{exc}[/red]")
        except NewsClientError as exc:
            console.print(f"[red]{symbol} 请求失败：{exc}[/red]")
        except Exception as exc:  # pragma: no cover
            console.print(f"[red]{symbol} 发生未预期错误：{exc}[/red]")

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def main() -> int:
    """主函数：串联配置、抓取、清洗、分析和展示。"""
    try:
        validate_runtime()
        config = load_config()
        client = validate_api_key(config)
        sentiment_client = validate_llm_api(config)
    except ConfigError as exc:
        console.print(f"[red]配置错误：{exc}[/red]")
        return 1

    news_df = collect_news_dataframe(config, client)
    if news_df.empty:
        console.print("[yellow]未获取到任何可分析的新闻数据，程序结束。[/yellow]")
        return 0

    analyzed_df = analyze_sentiment(
        df=news_df,
        client=sentiment_client,
        batch_size=config.sentiment_batch_size,
        concurrency=config.llm_concurrency,
    )
    translated_df = translate_headlines(analyzed_df)
    save_results_csv(translated_df)
    print_report(translated_df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
