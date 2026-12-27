import sys

from .ingest import DocumentReadError
from .rag import RAG

if __name__ == "__main__":
    try:
        res = RAG().ask(" ".join(sys.argv[1:]))
    except DocumentReadError as error:
        sys.exit(str(error))
    except ValueError:
        sys.exit("Техническая ошибка обработки запроса.")
    print(res["answer"])
    if res["sources"]:
        print("\nИсточники:", res["sources"])
