import services.local_document_loader as loader


def test_only_files_of_one_size_are_read_to_find_identical_ones(tmp_path, monkeypatch):
    files = []
    for name, content in (("a.pdf", b"same"), ("b.pdf", b"same"), ("c.pdf", b"a longer file"), ("d.pdf", b"diff")):
        files.append(tmp_path / name)
        files[-1].write_bytes(content)
    read = []
    real = loader._file_sha256
    monkeypatch.setattr(loader, "_file_sha256", lambda p: read.append(p.name) or real(p))

    scan = loader.detect_duplicate_books({"book": files})

    assert sorted(read) == ["a.pdf", "b.pdf", "d.pdf"]
    assert scan["duplicate_count"] == 1
