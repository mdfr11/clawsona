import asyncio
import errno
import os
from threading import Event

import pytest

from clawsona import file_actions
from clawsona.file_actions import FileActions, FileCommand


async def test_files_can_be_read_and_opened_outside_export_folder(tmp_path, mocker):
    notes = tmp_path / "exports"
    documents = tmp_path / "other-place"
    documents.mkdir()
    path = documents / "учёба.md"
    path.write_text("# Разговор", encoding="utf-8")
    app = FileActions(notes)
    open_file = mocker.patch("clawsona.file_actions.open_file", return_value=False)

    listing = await app.run(FileCommand(action="list", target=str(documents)))
    assert listing.text == path.name and listing.path == documents.resolve()
    reading = await app.run(FileCommand(action="read", target=str(path)))
    assert reading.path == path.resolve() and reading.text == "# Разговор"
    opened = await app.run(FileCommand(action="open"))
    assert opened.voice == "Открыл."
    open_file.assert_called_once_with(path.resolve())
    assert not notes.exists()


async def test_find_asks_for_a_path_when_several_files_have_the_same_name(
    tmp_path, mocker
):
    files = [tmp_path / "one" / "report.md", tmp_path / "two" / "report.md"]
    mocker.patch("clawsona.file_actions._find_files", return_value=files)
    open_file = mocker.patch("clawsona.file_actions.open_file")
    result = await FileActions(tmp_path).run(
        FileCommand(action="open", target="report.md")
    )
    assert result.path is None
    assert all(str(path) in result.text for path in files)
    open_file.assert_not_called()


async def test_special_files_do_not_block_text_preview(tmp_path):
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    result = await FileActions(tmp_path).run(
        FileCommand(action="read", target=str(pipe))
    )
    assert result.voice == "Нужен обычный файл."


async def test_notes_can_be_saved_to_an_explicit_new_path_and_opened(tmp_path, mocker):
    path = tmp_path / "meeting.md"
    open_file = mocker.patch("clawsona.file_actions.open_file", return_value=False)
    user_message = {"role": "user", "content": "Назначили встречу на десять."}

    async def model(messages):
        assert user_message["content"] in messages[-1]["content"]
        yield "# Решение\nВстреча в десять."

    app = FileActions(tmp_path / "exports", model)
    app.record_message(user_message)
    command = FileCommand(action="notes", destination=str(path), open_after=True)
    result = await app.run(command)
    assert result.voice == "Сохранил и открыл конспект."
    assert path.read_text(encoding="utf-8") == "# Решение\nВстреча в десять.\n"
    open_file.assert_called_once_with(path.resolve())
    existing = await app.run(command)
    assert "уже есть" in existing.voice
    assert path.read_text(encoding="utf-8").endswith("Встреча в десять.\n")


async def test_create_file_without_model_and_keep_existing_content(tmp_path):
    export = tmp_path / "exports"
    path = tmp_path / "outside.txt"
    app = FileActions(export)
    result = await app.run(
        FileCommand(action="create", target=str(path), content="Первая строка!")
    )
    assert result.path == path.resolve()
    assert path.read_text(encoding="utf-8") == "Первая строка!"
    duplicate = await app.run(
        FileCommand(action="create", target=str(path), content="Замена")
    )
    assert "уже есть" in duplicate.voice
    assert path.read_text(encoding="utf-8") == "Первая строка!"
    empty = await app.run(FileCommand(action="create", target="empty.md"))
    assert empty.path == (export / "empty.md").resolve()
    assert empty.path.read_bytes() == b""


async def test_create_named_file_in_requested_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    export = tmp_path / "exports"
    app = FileActions(export)
    command = FileCommand(
        action="create", target="план.txt", destination="downloads", content="План."
    )
    result = await app.run(command)
    assert result.path == (downloads / "план.txt").resolve()
    assert result.path.read_text(encoding="utf-8") == "План."
    assert not export.exists()


async def test_failed_write_leaves_no_draft_and_can_be_retried(tmp_path, mocker):
    service = FileActions(tmp_path)
    path = tmp_path / "draft.txt"
    command = FileCommand(action="create", target=str(path), content="A full draft.")
    flush = mocker.patch(
        "clawsona.file_actions.os.fsync", side_effect=OSError(errno.ENOSPC, "disk full")
    )

    assert (await service.run(command)).status == "error"
    assert list(tmp_path.iterdir()) == []

    flush.side_effect = None
    assert (await service.run(command)).status == "ok"
    assert path.read_text() == "A full draft."


async def test_concurrent_file_saves_do_not_overwrite(tmp_path):
    service = FileActions(tmp_path)
    first = FileCommand(action="create", target="draft.txt", content="First draft.")
    second = first.model_copy(update={"content": "Second draft."})

    results = await asyncio.gather(service.run(first), service.run(second))

    assert sorted(result.status for result in results) == ["error", "ok"]
    winner = first if results[0].status == "ok" else second
    [path] = list(tmp_path.iterdir())
    assert path.read_text() == winner.content


async def test_cancelled_write_does_not_publish_prepared_file(tmp_path, mocker):
    loop = asyncio.get_running_loop()
    writing, finished = asyncio.Event(), asyncio.Event()
    resume = Event()
    write_file = file_actions._write_new_file

    def wait_during_flush(fd):
        loop.call_soon_threadsafe(writing.set)
        assert resume.wait(2)

    def notify_when_finished(*args):
        try:
            return write_file(*args)
        finally:
            loop.call_soon_threadsafe(finished.set)

    mocker.patch("clawsona.file_actions.os.fsync", side_effect=wait_during_flush)
    mocker.patch(
        "clawsona.file_actions._write_new_file", side_effect=notify_when_finished
    )
    service = FileActions(tmp_path)
    command = FileCommand(action="create", target="draft.txt", content="A draft.")
    task = asyncio.create_task(service.run(command))
    try:
        await asyncio.wait_for(writing.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        resume.set()
    await asyncio.wait_for(finished.wait(), 2)
    assert not list(tmp_path.iterdir())


async def test_failed_open_reports_partial_success_after_a_save(tmp_path, mocker):
    open_file = mocker.patch(
        "clawsona.file_actions.open_file", side_effect=OSError("No viewer")
    )
    result = await FileActions(tmp_path).run(
        FileCommand(
            action="create", target="draft.txt", content="Demo.", open_after=True
        )
    )

    assert result.status == "partial"
    assert result.path.read_text() == "Demo."
    open_file.assert_called_once_with(result.path)
