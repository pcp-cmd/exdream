"""Synthetic local CLI and knowledge-stdio smoke; no model or service setup."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class NativeEntrySmoke(unittest.TestCase):
    def test_local_keyword_and_stdio(self):
        with tempfile.TemporaryDirectory(prefix="exdream-smoke-") as tmp:
            root = Path(tmp)
            vault = root / "vault"
            vault.mkdir()
            (vault / "note.md").write_text(
                "# Synthetic evidence\nThe calibration marker is amberquartzlens.\n",
                encoding="utf-8",
            )
            config = root / "local.json"
            config.write_text(
                json.dumps(
                    {
                        "library": "local",
                        "vault": "vault",
                        "state": "state",
                        "extensions": [".md", ".txt"],
                        "embedding": {},
                    }
                ),
                encoding="utf-8",
            )
            cli = [sys.executable, "-m", "rag.cli", "--config", str(config)]
            index = self.run_child([*cli, "index"], root)
            report = json.loads(index)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["files"], 1)

            output = self.run_child(
                [*cli, "search", "amberquartzlens", "--mode", "keyword", "--limit", "5"],
                root,
            )
            search = json.loads(output)
            self.assertEqual(search["mode"], "keyword")
            self.assertIs(search["degraded"], False)
            self.assertEqual(len(search["results"]), 1)
            hit = search["results"][0]
            self.assertEqual(hit["path"], "note.md")
            self.assertRegex(hit["version"], r"^[0-9a-f]{64}$")

            frames = [
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "exdream-smoke", "version": "1"},
                    },
                },
                {"method": "notifications/initialized"},
                {"id": 2, "method": "ping"},
                {"id": 3, "method": "tools/list"},
                {
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "read_source",
                        "arguments": {
                            "path": hit["path"],
                            "start": 2,
                            "end": 2,
                            "expected_version": hit["version"],
                        },
                    },
                },
            ]
            data = "".join(json.dumps({"jsonrpc": "2.0", **frame}) + "\n" for frame in frames)
            mcp = [sys.executable, "-m", "rag.mcp", "--config", str(config), "knowledge"]
            lines = self.run_child(mcp, root, data=data).splitlines()
            replies = [json.loads(line) for line in lines]
            self.assertEqual([reply["id"] for reply in replies], [1, 2, 3, 4])
            self.assertTrue(all(reply["jsonrpc"] == "2.0" and "result" in reply for reply in replies))
            self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-11-25")
            self.assertEqual(replies[1]["result"], {})
            tools = {tool["name"] for tool in replies[2]["result"]["tools"]}
            self.assertTrue({"search", "read_source"}.issubset(tools))
            read = replies[3]["result"]["structuredContent"]
            self.assertEqual(read["path"], "note.md")
            self.assertEqual(read["version"], hit["version"])
            self.assertEqual((read["start"], read["end"]), (2, 2))
            self.assertEqual(read["text"].strip(), "The calibration marker is amberquartzlens.")

    def run_child(self, command, cwd, *, data=""):
        process = subprocess.run(
            command,
            cwd=cwd,
            input=data,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        return process.stdout


if __name__ == "__main__":
    unittest.main()
