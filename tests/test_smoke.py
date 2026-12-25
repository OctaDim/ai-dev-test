from app.rag import RAG


def test_runs() -> None:
    assert "answer" in RAG().ask("Сколько хранятся бэкапы?")
