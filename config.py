"""
config.py — Application-wide settings for the Mock Interview System.

Loads from environment variables or a .env file.
Switch between OpenAI and Anthropic by setting MODEL_PROVIDER.
"""

from __future__ import annotations

import logging
from typing import Literal, Union

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """
    Centralised settings loaded from environment variables / .env file.
    Provides a factory method ``get_llm()`` that returns the configured
    LangChain chat model ready for use in any agent or chain.
    """

    # ── LLM Provider ──────────────────────────────────────────────────────────
    model_provider: Literal["openai", "anthropic"] = "openai"

    # ── OpenAI ────────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    model_name: str = "gpt-4o"

    # ── Anthropic ─────────────────────────────────────────────────────────────
    anthropic_api_key: str = ""

    # ── Shared generation parameters ──────────────────────────────────────────
    temperature: float = 0.7
    max_tokens: int = 4096

    # ── Agent behaviour ───────────────────────────────────────────────────────
    max_retries: int = 3

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Factory ───────────────────────────────────────────────────────────────
    def get_llm(self):
        """
        Return a ready-to-use LangChain chat model instance based on the
        configured provider.

        Returns:
            ChatOpenAI | ChatAnthropic

        Raises:
            ValueError: if MODEL_PROVIDER is not recognised.
        """
        if self.model_provider == "openai":
            from langchain_openai import ChatOpenAI  # type: ignore

            logger.debug("Instantiating ChatOpenAI model: %s", self.model_name)
            return ChatOpenAI(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=self.openai_api_key or None,
            )

        if self.model_provider == "anthropic":
            from langchain_anthropic import ChatAnthropic  # type: ignore

            logger.debug("Instantiating ChatAnthropic model: %s", self.model_name)
            return ChatAnthropic(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=self.anthropic_api_key or None,
            )

        raise ValueError(
            f"Unsupported MODEL_PROVIDER: '{self.model_provider}'. "
            "Choose 'openai' or 'anthropic'."
        )


# Singleton instance — import ``settings`` everywhere else in the project.
settings = Settings()
