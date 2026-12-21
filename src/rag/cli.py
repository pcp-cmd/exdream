"""Command-line conversation, diagnostics and offline index synchronization."""
import argparse
import json
import sys
import uuid
import time
from .request_fields import MODES
from .config import load_config


def parser():
    p = argparse.ArgumentParser(prog="rag", description="Local evidence-based question answering")
    p.add_argument("--config", required=True, metavar="FILE")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="Synchronize the indexes in a separate foreground job")
    for cmd in ("ask", "chat"):
        s = sub.add_parser(cmd, help="Ask once" if cmd == "ask" else "Start a local conversation")
        if cmd == "ask":
            s.add_argument("question")
            s.add_argument("--message-id")
            s.add_argument("--source", help="Read a known path directly")
            s.add_argument("--start", type=int, default=1)
            s.add_argument("--end", type=int)
            s.add_argument("--json", action="store_true")
        s.add_argument("--scope", type=json.loads, help="Structured source filters as a JSON object")
        s.add_argument("--session", default=None)
        s.add_argument("--mode", choices=MODES, default="auto")
        s.add_argument("--harness", choices=("python", "node"))
        s.add_argument("--publication-as-of", help="Policy effective date (YYYY-MM-DD) in an enrolled library")
    s = sub.add_parser("search", help="Search through the knowledge MCP")
    s.add_argument("query")
    s.add_argument("--mode", choices=(*MODES[1:],"metadata"), default="hybrid")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--scope", type=json.loads, help="Structured source filters as a JSON object")
    s.add_argument("--scope-query", help="Legacy round_archive profile only")
    s.add_argument("--publication-as-of", help="Policy effective date (YYYY-MM-DD)")
    s = sub.add_parser("read", help="Read original lines through the knowledge MCP")
    s.add_argument("path")
    s.add_argument("--start", type=int, default=1)
    s.add_argument("--end", type=int)
    s.add_argument("--scope", type=json.loads, help="Structured source filters as a JSON object")
    s.add_argument("--publication-as-of", help="Policy effective date from search")
    s.add_argument("--publication-revision", help="Publication snapshot from search")
    s.add_argument("--expected-version")
    s.add_argument("--context", choices=("lines","passage"), default="lines")
    proof = sub.add_parser("verify-evidence", help="Verify revision-pinned original evidence through the knowledge MCP")
    proof.add_argument("packet", nargs="?", default="-", help="Path to a JSON packet. Use - for stdin.")
    s = sub.add_parser("verify-percentages", help="Check percentage bindings against pinned originals from JSON stdin")
    s.add_argument("--scope", type=json.loads, required=True, help="Source restrictions fixed by the caller")
    s.add_argument("--remaining-reads", type=int, help="Remaining original reads in the host request")
    s.add_argument("--remaining-ms", type=int, help="Remaining milliseconds in the host request")
    sub.add_parser("pending", help="Read pending messages through the message MCP")
    s = sub.add_parser("drain", help="Explicitly process pending messages")
    s.add_argument("--limit", type=int, default=20)
    s = sub.add_parser("receive", help="Queue a message without triggering the agent")
    s.add_argument("question")
    s.add_argument("--session", required=True)
    s.add_argument("--message-id", required=True)
    return p


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def citation_label(number, cite):
    location = f"{cite['path']} L{cite['start']}–L{cite['end']}"
    revision = " ".join(filter(None, (cite.get("round"), cite.get("edition"), str(cite.get("version") or "")[:12])))
    return f"[{number}] {location} {revision}".rstrip()


def compact_reply(reply):
    citations = reply.get("citations", [])
    tools = [step.get("tool") for step in reply.get("trace", []) if "tool" in step]
    if not citations or tools == ["read_source"] or reply.get("answer_policy") != "passages-v2":
        return reply["answer"]
    text = reply["answer"]
    for i, cite in reversed(list(enumerate(citations, 1))):
        marker = f"[{i}] {cite['label']} · {cite['path']} L{cite['start']}–L{cite['end']}"
        start = text.rfind("\n\n" + marker)
        if start < 0 and text.startswith(marker):
            start = 0
        if start >= 0:
            body = text.find("\n", start + (2 if start else 0))
            if body >= 0 and text.startswith(cite["text"], body + 1):
                text = text[:start] + text[body + 1 + len(cite["text"]):]
    sources = "\n".join(citation_label(i, c) for i, c in enumerate(citations, 1))
    return "\n\n".join(filter(None, (text.strip(), sources)))


def full_sources(reply):
    citations = reply.get("citations", []) if reply else []
    if not citations:
        return "本次会话尚无可展开的引用。"
    return "\n\n".join(f"{citation_label(i, c)}\n{c['text']}" +
                       (f"\n后续原文可从 L{c['next_start']} 续读。" if c.get("next_start") else "")
                       for i, c in enumerate(citations, 1))


def main(argv=None):
    args = parser().parse_args(argv)
    config = load_config(args.config)
    cmd = args.command
    if cmd in ("ask","chat","drain","receive"):
        from .handler import Handler, MessageStore
    if cmd == "verify-evidence":
        from .evidence_proof import MAX_PACKET_BYTES, TOOL, strict_json
        from .transport import Client
        if args.packet == "-":
            raw = sys.stdin.buffer.read(MAX_PACKET_BYTES + 1)
        else:
            with open(args.packet, "rb") as stream:
                raw = stream.read(MAX_PACKET_BYTES + 1)
        if len(raw) > MAX_PACKET_BYTES:
            raise ValueError("Evidence packet exceeds the local input limit")
        packet = strict_json(raw)
        with Client(args.config, "knowledge", time.monotonic() + config["timeout"]) as client:
            print_json(client.call(TOOL, packet))
        return 0
    if cmd == "verify-percentages":
        from .verify_percentages import verify
        code,report = verify(args.config,config,args.scope,sys.stdin.buffer,args.remaining_reads,args.remaining_ms)
        print_json(report)
        return code
    if cmd == "index":
        from .knowledge import Knowledge
        report = Knowledge(config).sync(vectors=bool(config["embedding"].get("model")))
        print_json(report)
        return 2 if report["status"] == "partial" else 0
    elif cmd in ("ask", "chat"):
        handler = Handler(args.config)
        session = args.session or str(uuid.uuid4())
        if cmd == "ask":
            row = handler.ask(session, args.message_id or str(uuid.uuid4()), args.question, mode=args.mode,
                              harness=args.harness, scope=args.scope, source=args.source, start=args.start, end=args.end,
                              publication_as_of=args.publication_as_of)
            if args.json:
                print_json(row)
            else:
                print(f"[{row['session_id']} / {row['message_id']}]\n{compact_reply(row['reply'])}")
        else:
            print(f"会话 {session}。输入 /sources 查看上次引用的完整段落，输入 /exit 结束。")
            previous_reply = None
            while True:
                try:
                    question = input("> ").strip()
                except EOFError:
                    break
                if question == "/exit":
                    break
                if question == "/sources":
                    print(full_sources(previous_reply))
                    continue
                if question:
                    row = handler.ask(session, str(uuid.uuid4()), question, mode=args.mode, harness=args.harness, scope=args.scope,
                                      publication_as_of=args.publication_as_of)
                    previous_reply = row["reply"]
                    print(compact_reply(previous_reply))
    elif cmd in ("pending", "search", "read"):
        from .transport import Client
        timeout = time.monotonic() + config.get("timeout", 60)
        with Client(args.config, "messages" if cmd == "pending" else "knowledge", timeout) as client:
            tool, fields = {
                "search": ("search", ("query", "mode", "limit", "scope", "scope_query", "publication_as_of")),
                "read": ("read_source", ("path", "start", "end", "expected_version", "context", "scope",
                                        "publication_as_of", "publication_revision")),
                "pending": ("list_pending", ()),
            }[cmd]
            params = {key: vars(args)[key] for key in fields if vars(args)[key] is not None}
            if params.get("scope_query") == "":
                del params["scope_query"]
            print_json(client.call(tool, params))
    elif cmd == "receive":
        request = {"question": args.question, "mode": "auto", "harness": config.get("harness", "python")}
        print_json(MessageStore(config).receive(args.session, args.message_id, request))
    elif cmd == "drain":
        handler = Handler(args.config)
        for message in handler.store.list_pending(args.limit)["messages"]:
            print_json(handler.process(message["session_id"], message["message_id"]))


if __name__ == "__main__":
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"rag: {exc}")
