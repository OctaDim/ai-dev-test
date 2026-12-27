import sys

from .rag import RAG, Result

if __name__ == "__main__":
    try:
        result = Result.model_validate(RAG().ask(" ".join(sys.argv[1:])))
    except Exception:
        # Only the CLI boundary hides diagnostics. Python callers keep the error.
        raise SystemExit("Техническая ошибка обработки запроса.") from None
    print(result.answer)
    if result.sources:
        print("\nИсточники:", result.sources)
