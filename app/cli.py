import sys

from .ingest import DocumentReadError
from .rag import RAG

if __name__ == "__main__":
    try:
        res = RAG().ask(" ".join(sys.argv[1:]))
    except DocumentReadError as error:
        sys.exit(str(error))
    print(res["answer"], "\n\nИсточники:", res["sources"])
