import sys

from .rag import RAG

if __name__ == "__main__":
    try:
        res = RAG().ask(" ".join(sys.argv[1:]))
    except (ValueError, OSError):
        raise SystemExit("Ошибка обработки запроса") from None
    print(res["answer"], "\n\nИсточники:", res["sources"])
