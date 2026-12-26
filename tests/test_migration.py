"""One-way preparation of fresh copies. Originals are never replaced by this tool."""

import pytest


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_prepare_keeps_body_names_and_permissions(tmp_path, newline):
    from tools.prepare_documents import prepare

    src, dest = tmp_path / "src", tmp_path / "dest"
    src.mkdir()
    original = src / "file.md"
    original.write_bytes(
        newline.join(["# Отдел", "Порядок.", "Доступ: hr_only", "Срок."]).encode()
    )
    original.chmod(0o600)
    raw = original.read_bytes()
    prepare(src, dest, "access")
    expected = newline.join(
        ["---", "access: hr_only", "---", "# Отдел", "Порядок.", "Срок."]
    )
    result = dest / original.name
    assert result.read_bytes() == expected.encode()
    assert result.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        prepare(src, dest, "access")
    assert original.read_bytes() == raw and result.read_bytes() == expected.encode()


@pytest.mark.parametrize(
    "invalid",
    [
        b"\xff",
        b"no label",
        "Доступ: hr_only\nДоступ: public".encode(),
        "Доступ: unknown".encode(),
        "Пример\n\nДоступ: public".encode(),
    ],
)
def test_invalid_legacy_file_cancels_whole_batch(tmp_path, invalid):
    from tools.prepare_documents import prepare

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.md").write_text("Доступ: public\nИнструкция")
    (src / "b.md").write_bytes(invalid)
    with pytest.raises(ValueError):
        prepare(src, tmp_path / "dest", "access")
    assert not (tmp_path / "dest").exists()


def test_structure_keeps_table_rows_limits_and_grouping(tmp_path):
    from tools.prepare_documents import prepare

    src, dest = tmp_path / "src", tmp_path / "dest"
    src.mkdir()
    table = "| Зона | Лимит |\n|---|---|\n| Север | до 32 |\n| Юг | от 32 |"
    rows = "# Зоны\nСроки: До среды. Кроме выходных.\nОтмена: С согласованием."
    header = "---\naccess: public\n---\n"
    (src / "a.md").write_text(header + rows + "\n\n" + table + "\n")
    prepare(src, dest, "format")
    body = (dest / "a.md").read_text()
    assert body.startswith(header + "\n# Зоны\n\n")
    assert "До среды. Кроме выходных." in body and "С согласованием." in body
    assert table in body
    prepare(dest, tmp_path / "again", "format")
    assert (tmp_path / "again/a.md").read_text() == body


def test_no_title_or_facts_are_invented(tmp_path):
    from tools.prepare_documents import prepare

    source = tmp_path / "input"
    source.mkdir()
    (source / "notes.md").write_text("Доступ: public\nЗапись.\nЕщё запись.\n")
    prepare(source, tmp_path / "access", "access")
    prepare(tmp_path / "access", tmp_path / "formatted", "format")
    assert (tmp_path / "formatted/notes.md").read_text() == (
        "---\naccess: public\n---\n\nЗапись.\n\nЕщё запись.\n"
    )


def test_mixed_line_endings_survive_access_move(tmp_path):
    from tools.prepare_documents import prepare

    source = tmp_path / "input"
    source.mkdir()
    data = "# А\r\nДоступ: public\nЗапись.\nЕщё запись.\r\n"
    (source / "notes.md").write_bytes(data.encode())
    prepare(source, tmp_path / "access", "access")
    assert (tmp_path / "access/notes.md").read_bytes() == (
        "---\r\naccess: public\r\n---\r\n# А\r\nЗапись.\nЕщё запись.\r\n".encode()
    )
