"""Tests for the command line. Nothing is downloaded or generated."""

import pytest

from pokedex_rag import cli


def test_ask_parses_question_and_debug():
    args = cli.parser().parse_args(["ask", "Who is fastest?", "--debug"])
    assert args.fn is cli.cmd_ask and args.question == "Who is fastest?" and args.debug


def test_serve_defaults_and_port():
    args = cli.parser().parse_args(["serve"])
    assert (args.host, args.port) == ("127.0.0.1", 8000)
    assert cli.parser().parse_args(["serve", "--port", "9000"]).port == 9000


def test_command_is_required():
    with pytest.raises(SystemExit):
        cli.parser().parse_args([])


def fake_answers(monkeypatch, make):
    monkeypatch.setattr(cli, "print_answer", lambda q, history, debug: make(q, list(history)))


def run_chat(monkeypatch, lines):
    feed = iter(lines)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(feed))
    cli.cmd_chat(cli.parser().parse_args(["chat"]))


def test_chat_passes_history(monkeypatch):
    seen = []

    def make(q, history):
        seen.append(history)
        yield f"answer to {q}"

    fake_answers(monkeypatch, make)
    run_chat(monkeypatch, ["first", "second", ""])
    assert seen[1] == [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer to first"}]


def test_chat_history_is_capped(monkeypatch):
    seen = []

    def make(q, history):
        seen.append(history)
        yield "ok"

    fake_answers(monkeypatch, make)
    run_chat(monkeypatch, [str(i) for i in range(10)] + [""])
    assert len(seen[-1]) == cli.MAX_HISTORY


def test_ctrl_c_stops_answer_not_chat(monkeypatch, capsys):
    calls = []

    def make(q, history):
        calls.append(q)
        yield "part"
        if q == "slow":
            raise KeyboardInterrupt

    fake_answers(monkeypatch, make)
    run_chat(monkeypatch, ["slow", "next", ""])
    assert calls == ["slow", "next"]
    assert "(stopped)" in capsys.readouterr().out
