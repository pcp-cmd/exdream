# Exdream 2.0

A local evidence retrieval engine. Index a folder, find relevant passages, and read the original lines behind a result. Run it from the command line or as a Model Context Protocol (MCP) server over stdin and stdout.

## Start here

Use Python 3.12 or later with SQLite FTS5. Run these commands from the source directory:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
mkdir vault
printf '# A note\nThe observatory records amber light.\n' > vault/note.md
```

Save this example as `exdream.local.json`. The vault must exist. Keep the state directory outside the vault.

```json
{
  "library": "local",
  "vault": "vault",
  "state": "state",
  "extensions": [".md", ".txt"],
  "embedding": {}
}
```

```sh
exdream --config exdream.local.json index
exdream --config exdream.local.json search "observatory" --mode keyword --limit 5
exdream --config exdream.local.json read note.md --start 1 --end 2
```

The index is a separate foreground job. Run it again after changing the vault. Search returns paths, source revisions and line ranges; read the source before relying on a passage. The application does not decide whether a claim follows from that source.

## MCP

Configure your MCP host to launch the knowledge process. Use an absolute config path if the host sets a different working directory.

```sh
exdream-mcp --config exdream.local.json knowledge
```

Keep stdin and stdout connected to the host. The server exchanges JSON-RPC messages over stdio, not HTTP. Use it with a trusted host and a configuration you control. The process uses the caller's filesystem permissions; it is not a sandbox, an authentication layer or a multi-user service.

## Scope

The documented local workflow does not require a model, endpoint, API key or third-party runtime package. Model files, agent setup, offline contextual enrichment and evaluation data are not included. Legacy commands outside the documented local workflow are not part of this package's supported setup.

Run the synthetic smoke test after installing with `python -m unittest discover -s tests`.

MIT licensed. See [LICENSE](LICENSE).
