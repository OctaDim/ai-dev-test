import sys

from .errors import MASKED, UnsafeGeneration

if __name__ == "__main__":
    try:
        from .rag import RAG, Result

        result = Result.model_validate(RAG().ask(" ".join(sys.argv[1:])))
    except UnsafeGeneration:
        raise SystemExit(MASKED) from None
    except Exception:
        # Only the CLI boundary hides diagnostics. Python callers keep the error.
        raise SystemExit("Техническая ошибка обработки запроса.") from None
    print(result.answer)
