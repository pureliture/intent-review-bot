"""Static checks for intake capacity guardrails in AWS deployment configuration."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]


class CloudFormationLoader(yaml.SafeLoader):
    pass


CloudFormationLoader.add_multi_constructor("!", lambda _loader, _tag, _node: None)


def _block(text: str, kind: str, name: str) -> str:
    match = re.search(rf'(?ms)^{kind} "{name}"\s*\{{(?P<body>.*?)(?=^\}})', text)
    assert match is not None
    return match["body"]


def test_terraform_intake_capacity_has_safe_defaults_and_opt_in_alarms():
    variables = (ROOT / "deploy/terraform/variables.tf").read_text()
    lambda_tf = (ROOT / "deploy/terraform/lambda.tf").read_text()

    intake = _block(lambda_tf, "resource", 'aws_lambda_function" "intake')
    recovery = _block(lambda_tf, "resource", 'aws_lambda_function" "recovery')
    function_url = _block(lambda_tf, "resource", 'aws_lambda_function_url" "intake')
    assert re.search(r"(?m)^\s*reserved_concurrent_executions\s*=\s*var\.intake_reserved_concurrency\s*$", intake)
    assert re.search(r"(?m)^\s*reserved_concurrent_executions\s*=\s*1\s*$", recovery)
    assert re.search(r'(?m)^\s*authorization_type\s*=\s*"NONE"\s*$', function_url)

    concurrency = _block(variables, "variable", "intake_reserved_concurrency")
    assert re.search(r"(?m)^\s*default\s*=\s*10\s*$", concurrency)
    assert "var.intake_reserved_concurrency >= 0" in concurrency
    assert "var.intake_reserved_concurrency <= 100" in concurrency
    assert "floor(var.intake_reserved_concurrency) == var.intake_reserved_concurrency" in concurrency
    assert "not total spend" in concurrency
    assert "charges still grow with request volume and duration" in concurrency

    topic = _block(variables, "variable", "intake_alarm_topic_arn")
    assert re.search(r"(?m)^\s*default\s*=\s*null\s*$", topic)
    threshold = _block(variables, "variable", "intake_4xx_alarm_threshold")
    assert re.search(r"(?m)^\s*default\s*=\s*100\s*$", threshold)
    assert "var.intake_4xx_alarm_threshold >= 1" in threshold
    assert "floor(var.intake_4xx_alarm_threshold) == var.intake_4xx_alarm_threshold" in threshold

    for alarm in ("intake_throttles", "intake_url_4xx"):
        body = _block(lambda_tf, "resource", f'aws_cloudwatch_metric_alarm" "{alarm}')
        assert "var.intake_alarm_topic_arn == null ? 0 : 1" in body


def test_cloudformation_intake_capacity_defaults_and_alarm_condition():
    template_text = (ROOT / "deploy/aws/template.yaml").read_text()
    template = yaml.load(template_text, Loader=CloudFormationLoader)
    parameters = template["Parameters"]

    concurrency = parameters["IntakeReservedConcurrency"]
    assert concurrency["Default"] == 10
    assert concurrency["MinValue"] == 0
    assert concurrency["MaxValue"] == 100
    assert parameters["IntakeAlarmTopicArn"]["Default"] == ""
    assert template["Resources"]["IntakeThrottlesAlarm"]["Condition"] == "HasIntakeAlarmTopic"
    assert template["Resources"]["IntakeUrl4xxAlarm"]["Condition"] == "HasIntakeAlarmTopic"
    assert 'HasIntakeAlarmTopic: !Not [!Equals [!Ref IntakeAlarmTopicArn, ""]]' in template_text
    assert "ReservedConcurrentExecutions: !Ref IntakeReservedConcurrency" in template_text
    assert re.search(r"(?m)^\s*ReservedConcurrentExecutions: 1\s*$", template_text)
    assert "AuthType: NONE" in template_text
