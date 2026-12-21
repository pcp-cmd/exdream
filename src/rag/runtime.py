"""Run the configured GGUF locally. The child inherits no HTTP listener settings."""
import argparse
import json
import os
import subprocess
import time
from urllib.parse import urlsplit

from .config import load_config
from .embedding import Embedder, model_digest, request
from .local_model import endpoint


class AnswerRuntime:
    def __init__(self, settings):
        self.settings = settings
        url = endpoint(settings)
        self.base = f"{url.scheme}://{url.netloc}"
        self.alias = settings["model"]
        self.fingerprint = "weights-" + settings["sha256"]

    def check(self):
        rows = request(self.base, "/v1/models", timeout=3)["data"]
        aliases = {value for row in rows for value in [row["id"], *row.get("aliases", [])]}
        if self.alias not in aliases or self.fingerprint not in aliases:
            raise RuntimeError("local answer endpoint does not serve the configured model identity")

    def launch(self, quiet):
        settings = self.settings
        if model_digest(settings["model_file"]) != settings["sha256"]:
            raise ValueError("answer GGUF failed its SHA-256 check")
        address = urlsplit(self.base)
        args = [settings["binary"], "-m", settings["model_file"], "--alias", self.alias + "," + self.fingerprint,
                "--host", address.hostname, "--port", str(address.port), "--offline", "--no-webui",
                "-c", str(settings.get("context_size", 16384)), "-np", "1", "-b", "512", "-ub", "256",
                "-ngl", str(settings.get("gpu_layers", 99)), "--flash-attn", "on", "--jinja"]
        return _spawn(args, quiet)


def launch(config, quiet=False):
    emb = config["embedding"]
    worker = Embedder(emb)
    address = urlsplit(worker.endpoint)
    args = [emb["binary"], "-m", emb["model"], "--alias", worker.alias,
            "--host", address.hostname, "--port", str(address.port), "--offline",
            "--embedding", "--no-webui", "-c", "8192", "-b", "4096", "-ub", "4096",
            "-np", "2", "-ngl", str(emb.get("gpu_layers", 99))]
    return _spawn(args, quiet)


def _spawn(args, quiet):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "HF_TOKEN"))}
    return subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL if quiet else None,
                            stderr=subprocess.DEVNULL if quiet else None,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=("embedding", "answer"), default="embedding")
    args = parser.parse_args()
    config = load_config(args.config)
    start = time.perf_counter()
    client = AnswerRuntime(config["local_planner"]) if args.role == "answer" else Embedder(config["embedding"])
    try:
        client.check()
    except ConnectionRefusedError:
        pass
    else:
        print(json.dumps({"already_running":True,"alias":client.alias}),flush=True)
        return 0
    proc = client.launch(quiet=False) if args.role == "answer" else launch(config)
    try:
        while proc.poll() is None and time.perf_counter() - start < 120:
            try:
                client.check()
                break
            except (OSError, RuntimeError):
                time.sleep(.1)
        else:
            raise RuntimeError(f"local GGUF did not become ready (exit={proc.poll()})")
        print(json.dumps({"model_pid":proc.pid,"ready_seconds":round(time.perf_counter()-start,3),
                          "alias":client.alias}), flush=True)
        return proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
