"""CLI entry point: python -m assistant "Your HR question"."""
from __future__ import annotations

import json
import sys

from .qa import answer


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else input("Ask an HR question: ")
    print(json.dumps(answer(query), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
