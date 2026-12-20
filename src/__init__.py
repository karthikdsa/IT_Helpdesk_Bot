"""Grounded IT support assistant."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
INDEX = ROOT / "index" / "kb.zip"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
TOP_K = int(os.getenv("TOP_K", "3"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
if TOP_K < 1 or MAX_RETRIES < 0:
    raise ValueError("TOP_K must be positive and MAX_RETRIES nonnegative")
