from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_deployment_dockerfiles_and_jdk_use_digest_pins():
    for path in (
        "Dockerfile",
        "deploy/agent-sandbox/Dockerfile.proxy",
        "deploy/agent-sandbox/Dockerfile.agent",
    ):
        from_lines = [
            line.strip()
            for line in _read(path).splitlines()
            if line.strip().upper().startswith("FROM ")
        ]
        assert from_lines
        assert all("@sha256:" in line for line in from_lines)

    packer = _read("deploy/packer/review-bot.pkr.hcl")
    assert re.search(r"amazoncorretto:21(?!@sha256:)", packer) is None


def test_deployment_python_installs_require_hashes_and_locked_requirements():
    for path in (
        "deploy/scripts/build_lambda_zip.sh",
        "deploy/packer/review-bot.pkr.hcl",
    ):
        text = _read(path)
        assert "--require-hashes" in text
        assert re.search(
            r"\bpip(?:3)? install\b[^\n]*\b(?:boto3|pydantic)\b",
            text,
        ) is None


def test_pi_agent_uses_exact_locked_npm_dependencies():
    package = json.loads(_read("deploy/agent-sandbox/pi-agent/package.json"))
    package_lock = json.loads(_read("deploy/agent-sandbox/pi-agent/package-lock.json"))
    source = _read("src/review_bot/adapters/pi_agent_docker.py")
    dockerfile = _read("deploy/agent-sandbox/Dockerfile.agent")

    version = re.search(r'^PI_VERSION = "([^"]+)"$', source, re.MULTILINE).group(1)
    docker_version = re.search(r"PI_AGENT_VERSION=([^\s]+)", dockerfile).group(1)
    assert package["dependencies"]["@mariozechner/pi-coding-agent"] == version
    assert package["dependencies"]["@mariozechner/pi-coding-agent"] == docker_version
    assert package_lock["lockfileVersion"] >= 2
    assert re.search(r"\bnpm ci\b[^\n]*--ignore-scripts", dockerfile)
    assert re.search(r"\bnpm install\b", dockerfile) is None

    entries = {
        name: entry
        for name, entry in package_lock["packages"].items()
        if name.startswith("node_modules/")
    }
    assert entries
    assert all(
        isinstance(entry.get("resolved"), str)
        and isinstance(entry.get("integrity"), str)
        and entry["integrity"].startswith("sha512-")
        for entry in entries.values()
    )


def test_packer_disables_cloud_init_user_data():
    assert "allow_userdata: false" in _read("deploy/packer/review-bot.pkr.hcl")


def test_uv_lock_contains_non_default_lambda_and_build_groups():
    pyproject = tomllib.loads(_read("pyproject.toml"))
    lock = tomllib.loads(_read("uv.lock"))
    groups = {"lambda-runtime", "build"}

    assert groups <= pyproject["dependency-groups"].keys()
    uv_settings = pyproject.get("tool", {}).get("uv", {})
    default_groups = set(uv_settings.get("default-groups", ["dev"]))
    assert groups.isdisjoint(default_groups)

    root_package = next(
        package for package in lock["package"] if package["name"] == pyproject["project"]["name"]
    )
    assert groups <= root_package["dev-dependencies"].keys()
