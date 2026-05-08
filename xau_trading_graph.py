"""
XAUTradingGraph — main orchestrator for the improved XAUUSD multi-agent
trading system. Drop-in replacement for the original TradingGraph with
gold-specific enhancements.
"""

import os
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from default_config import DEFAULT_CONFIG
from graph_util import TechnicalTools
from xau_indicators import XAUIndicatorTools
from xau_graph_setup import XAUGraphSetup
from xau_data_loader import (
    load_xau_parquet,
    get_analysis_window,
    dataframe_to_kline_dict,
    get_multi_timeframe_windows,
)


XAU_DEFAULT_CONFIG = {
    **DEFAULT_CONFIG,
    "stock_name": "XAUUSD",
    "default_timeframe": "1hour",
    "analysis_candles": 100,
    "risk_per_trade_pct": 1.0,
    "account_balance": 10000,
}


class XAUTradingGraph:
    """
    Main orchestrator for the XAUUSD multi-agent trading system.
    Extends QuantAgent with volatility analysis, risk management,
    gold-tuned indicators, and historical data support.
    """

    def __init__(self, config=None, data_path: Optional[str] = None):
        self.config = config if config is not None else XAU_DEFAULT_CONFIG.copy()

        # Initialise LLMs
        self.agent_llm = self._create_llm(
            provider=self.config.get("agent_llm_provider", "openai"),
            model=self.config.get("agent_llm_model", "gpt-4o-mini"),
            temperature=self.config.get("agent_llm_temperature", 0.1),
        )
        self.graph_llm = self._create_llm(
            provider=self.config.get("graph_llm_provider", "openai"),
            model=self.config.get("graph_llm_model", "gpt-4o"),
            temperature=self.config.get("graph_llm_temperature", 0.1),
        )

        # Toolkits
        self.toolkit = TechnicalTools()
        self.xau_toolkit = XAUIndicatorTools()

        # Graph
        self.graph_setup = XAUGraphSetup(
            self.agent_llm, self.graph_llm,
            self.toolkit, self.xau_toolkit,
        )
        self.graph = self.graph_setup.set_graph()

        # Historical data (optional — for backtesting or offline analysis)
        self.data = None
        if data_path:
            self.load_data(data_path)

    def load_data(self, path: str):
        """Load XAUUSD M1 parquet data for offline analysis."""
        self.data = load_xau_parquet(path)
        print(f"Loaded {len(self.data):,} M1 candles "
              f"({self.data.index[0]} → {self.data.index[-1]})")

    def analyse(
        self,
        timeframe: str = "1hour",
        n_candles: int = 100,
        end_date: Optional[str] = None,
        kline_data: Optional[dict] = None,
    ) -> dict:
        """
        Run the full multi-agent analysis pipeline.

        Args:
            timeframe: Candle timeframe (m15, h1, h4, etc.)
            n_candles: How many candles to analyse
            end_date: Optional end date (for backtesting)
            kline_data: Optional pre-built kline dict (for live data)

        Returns:
            Final state dict with all agent reports and decision
        """
        if kline_data is None:
            if self.data is None:
                raise ValueError(
                    "No data loaded. Call load_data() first or pass kline_data."
                )
            window = get_analysis_window(self.data, timeframe, n_candles, end_date)
            kline_data = dataframe_to_kline_dict(window)

        initial_state = {
            "kline_data": kline_data,
            "time_frame": timeframe,
            "stock_name": self.config.get("stock_name", "XAUUSD"),
            "messages": [],
            "analysis_results": None,
        }

        return self.graph.invoke(initial_state)

    def _get_api_key(self, provider: str) -> str:
        """Get API key from config or environment."""
        if provider == "ollama":
            return ""
        
        key_map = {
            "openai": ("api_key", "OPENAI_API_KEY"),
            "anthropic": ("anthropic_api_key", "ANTHROPIC_API_KEY"),
            "qwen": ("qwen_api_key", "DASHSCOPE_API_KEY"),
            "minimax": ("minimax_api_key", "MINIMAX_API_KEY"),
        }
        config_key, env_key = key_map.get(provider, (None, None))
        if config_key is None:
            raise ValueError(f"Unsupported provider: {provider}")

        api_key = self.config.get(config_key) or os.environ.get(env_key, "")
        if not api_key or api_key == "sk-":
            raise ValueError(
                f"Set your {provider} API key: export {env_key}='your-key'"
            )
        return api_key

    def _create_llm(self, provider: str, model: str, temperature: float) -> BaseChatModel:
        """Create LLM instance for any supported provider."""
        if provider == "ollama":
            return ChatOllama(
                model=model,
                temperature=temperature,
                base_url="http://localhost:11434",
            )
        api_key = self._get_api_key(provider)
        if provider == "openai":
            return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
        elif provider == "anthropic":
            return ChatAnthropic(model=model, temperature=temperature, api_key=api_key)
        elif provider == "qwen":
            from langchain_qwq import ChatQwen
            return ChatQwen(model=model, temperature=temperature, api_key=api_key, max_retries=4)
        elif provider == "minimax":
            clamped_temp = max(0.01, min(temperature, 1.0))
            return ChatOpenAI(
                model=model, temperature=clamped_temp,
                api_key=api_key, openai_api_base="https://api.minimax.io/v1",
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def refresh_llms(self):
        """Refresh LLMs and rebuild graph (after API key change)."""
        self.agent_llm = self._create_llm(
            self.config.get("agent_llm_provider", "openai"),
            self.config.get("agent_llm_model", "gpt-4o-mini"),
            self.config.get("agent_llm_temperature", 0.1),
        )
        self.graph_llm = self._create_llm(
            self.config.get("graph_llm_provider", "openai"),
            self.config.get("graph_llm_model", "gpt-4o"),
            self.config.get("graph_llm_temperature", 0.1),
        )
        self.graph_setup = XAUGraphSetup(
            self.agent_llm, self.graph_llm,
            self.toolkit, self.xau_toolkit,
        )
        self.graph = self.graph_setup.set_graph()

    def update_api_key(self, api_key: str, provider: str = "openai"):
        """Update API key and refresh LLMs — called by web interface."""
        if provider == "openai":
            self.config["api_key"] = api_key
            os.environ["OPENAI_API_KEY"] = api_key
        elif provider == "anthropic":
            self.config["anthropic_api_key"] = api_key
            os.environ["ANTHROPIC_API_KEY"] = api_key
        elif provider == "qwen":
            self.config["qwen_api_key"] = api_key
            os.environ["DASHSCOPE_API_KEY"] = api_key
        elif provider == "minimax":
            self.config["minimax_api_key"] = api_key
            os.environ["MINIMAX_API_KEY"] = api_key
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        self.refresh_llms()
