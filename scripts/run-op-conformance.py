#!/usr/bin/env python3
"""Run skills-private's unmodified op_conformance.py against org-memory --remote + live memory-gateway.

Usage:
  python3 scripts/run-op-conformance.py \
    --skills-workflow-dir /path/to/skills-private/management/organization/skills/workflow \
    --gateway-bin target/debug/memory-gateway \
    --embed-bin target/debug/memory-embed \
    --cli-bin target/debug/org-memory
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.1)
    raise RuntimeError(f"timed out waiting for {url}: {last_err}")


def post_json(url: str, token: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skills-workflow-dir", required=True)
    parser.add_argument("--gateway-bin", required=True)
    parser.add_argument("--embed-bin", required=True)
    parser.add_argument("--cli-bin", required=True)
    args = parser.parse_args()

    workflow_dir = Path(args.skills_workflow_dir).resolve()
    sys.path.insert(0, str(workflow_dir))
    sys.path.insert(0, str(workflow_dir / "scripts"))

    import op_conformance  # type: ignore  # noqa: PLC0415
    from bindings.memory import SubprocessMemoryAdapter  # type: ignore  # noqa: PLC0415

    pg_bin = os.environ.get("PG_BIN_DIR", "")
    initdb = str(Path(pg_bin) / "initdb") if pg_bin else "initdb"
    pg_ctl = str(Path(pg_bin) / "pg_ctl") if pg_bin else "pg_ctl"

    tmp = Path(tempfile.mkdtemp(prefix="amconf-"))
    pgdata = tmp / "pgdata"
    pglog = tmp / "postgres.log"
    tokdir = tmp / "tokens"
    tokdir.mkdir()

    pg_port = free_port()
    embed_port = free_port()
    human_port = free_port()
    sandbox_port = free_port()
    admin_tok = "op-conformance-admin-token-32bytes!"

    procs: list[subprocess.Popen] = []
    try:
        subprocess.run(
            [initdb, "-D", str(pgdata), "-U", "postgres", "--auth=trust", "--no-locale", "-E", "UTF8"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                pg_ctl,
                "-D",
                str(pgdata),
                "-l",
                str(pglog),
                "-o",
                f"-F -p {pg_port} -h 127.0.0.1 -k {tmp} -c shared_buffers=16MB -c max_connections=20",
                "-w",
                "start",
            ],
            check=True,
        )

        embed_env = {
            **os.environ,
            "EMBED_BIND_ADDR": f"127.0.0.1:{embed_port}",
            "EMBED_BACKEND": "deterministic-test",
        }
        procs.append(subprocess.Popen([args.embed_bin], env=embed_env))
        wait_http(f"http://127.0.0.1:{embed_port}/healthz")

        gw_env = {
            **os.environ,
            "HUMAN_BIND_ADDR": f"127.0.0.1:{human_port}",
            "SANDBOX_BIND_ADDR": f"127.0.0.1:{sandbox_port}",
            "DATABASE_URL": f"postgres://postgres@127.0.0.1:{pg_port}/postgres",
            "EMBED_URL": f"http://127.0.0.1:{embed_port}",
            "MEMORY_ADMIN_TOKEN": admin_tok,
            "MEMORY_INSECURE_LOOPBACK": "1",
        }
        procs.append(subprocess.Popen([args.gateway_bin], env=gw_env))
        wait_http(f"http://127.0.0.1:{human_port}/healthz")

        base_url = f"http://127.0.0.1:{human_port}"
        for bank in ("conformance/repo-docs", "conformance/working-context"):
            post_json(f"{base_url}/v2/banks", admin_tok, {"bank": bank, "tier": "working"})

        role_mounts = {
            "writer": [
                {"bank": "conformance/repo-docs", "mode": "rw"},
                {"bank": "conformance/working-context", "mode": "rw"},
            ],
            "reader": [
                {"bank": "conformance/repo-docs", "mode": "ro"},
                {"bank": "conformance/working-context", "mode": "ro"},
            ],
            "ungranted": [],
        }
        for role, mounts in role_mounts.items():
            minted = post_json(
                f"{base_url}/v2/tokens",
                admin_tok,
                {
                    "principal": f"conf:{role}",
                    "role": role,
                    "mounts": mounts,
                    "trust_stamp": "trusted",
                    "run_id": "conf-default",
                    "ttl_secs": 3600,
                },
            )
            (tokdir / f"{role}.token").write_text(minted["bearer_token"], encoding="utf-8")

        contract = json.loads((workflow_dir / "contracts" / "memory.json").read_text(encoding="utf-8"))
        adapter = SubprocessMemoryAdapter([
            args.cli_bin,
            "--remote",
            base_url,
            "--token-dir",
            str(tokdir),
            "--bank",
            "conformance",
            "--v1-compat",
        ])

        failures = op_conformance.run_port(contract, adapter)
        if failures:
            for item in failures:
                print(f"FAIL: {item}", file=sys.stderr)
            return 1
        print("OK: op_conformance.py Memory port passed with 0 failures over org-memory --remote")
        return 0
    finally:
        for p in procs:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        subprocess.run([pg_ctl, "-D", str(pgdata), "-m", "immediate", "stop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
