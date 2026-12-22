"""Static checks for fail-closed AWS installation allowlist configuration."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]


class CloudFormationLoader(yaml.SafeLoader):
    pass


CloudFormationLoader.add_multi_constructor("!", lambda _loader, _tag, _node: None)


def test_terraform_installation_allowlist_is_required():
    variables = (ROOT / "deploy/terraform/variables.tf").read_text()
    match = re.search(r'(?ms)^variable "allowed_installations"\s*\{(?P<body>.*?)(?=^\})', variables)
    assert match is not None
    assert not re.search(r"(?m)^\s*default\s*=", match["body"])
    assert "length(var.allowed_installations) > 0" in match["body"]


def test_cloudformation_installation_allowlist_requires_ids():
    template = yaml.load((ROOT / "deploy/aws/template.yaml").read_text(), Loader=CloudFormationLoader)
    parameter = template["Parameters"]["AllowedInstallations"]

    assert "Default" not in parameter
    pattern = re.compile(parameter["AllowedPattern"])
    assert pattern.fullmatch("11")
    assert pattern.fullmatch("11,22")
    assert not pattern.fullmatch("")
    assert not pattern.fullmatch("abc")


def test_localstack_example_does_not_set_empty_installation_allowlist():
    example = (ROOT / "deploy/terraform/examples/localstack/main.tf").read_text()
    assert "allowed_installations   = []" not in example
