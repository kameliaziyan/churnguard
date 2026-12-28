"""All settings in one place, read from environment variables or the project's .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    database_url: str = "postgresql+psycopg://churnguard:churnguard@localhost:5433/churnguard"
    test_database_url: str = "postgresql+psycopg://churnguard:churnguard@localhost:5433/churnguard_test"

    llm_mode: Literal["auto", "mock", "openai"] = "auto"
    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_input_price_per_1m: float = 0.75
    openai_output_price_per_1m: float = 4.50

    agent_max_steps: int = 6
    cors_origins: str = "http://localhost:5173"

    raw_data_dir: Path = PROJECT_DIR / "data" / "raw"
    playbooks_dir: Path = PROJECT_DIR / "data" / "playbooks"
    artifacts_dir: Path = BACKEND_DIR / "artifacts"

    @property
    def use_openai(self) -> bool:
        """Decide between the real OpenAI API and the offline mock."""
        if self.llm_mode == "openai":
            if not self.openai_api_key:
                raise RuntimeError("LLM_MODE=openai but OPENAI_API_KEY is empty. Set the key or use LLM_MODE=mock.")
            return True
        return self.llm_mode == "auto" and bool(self.openai_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
