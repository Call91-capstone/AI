""".env 파일을 환경 변수로 읽는다. 이미 설정된 환경 변수가 우선한다."""
from __future__ import annotations

import os

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def load_env(path: str = ENV_PATH) -> None:
    # shortcut: KEY=VALUE 한 줄 형식만 지원(줄 끝 주석·여러 줄 값 불가), 필요해지면 python-dotenv로 교체
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
