DEFAULT_CONFIG = {
    # "agent_llm_model": "gpt-4o-mini",
    # "graph_llm_model": "gpt-4o",
    # "agent_llm_provider": "openai",  # "openai", "anthropic", "qwen", or "minimax"
    # "graph_llm_provider": "openai",  # "openai", "anthropic", "qwen", or "minimax"
    "agent_llm_model": "qwen3:4b",
    "graph_llm_model": "qwen3-vl:4b",
    "agent_llm_provider": "ollama",
    "graph_llm_provider": "ollama",
    "agent_llm_temperature": 0.1,
    "graph_llm_temperature": 0.1,
    "api_key": "",  # OpenAI API key
    "anthropic_api_key": "sk-",  # Anthropic API key (optional, can also use ANTHROPIC_API_KEY env var)
    "qwen_api_key": "sk-",  # Qwen API key (optional, can also use DASHSCOPE_API_KEY env var)
    "minimax_api_key": "",  # MiniMax API key (optional, can also use MINIMAX_API_KEY env var)
}
