"""Moto helpers: an isolated fake account and the project's resources in it.

No test here reaches AWS: :func:`isolate` points boto3 at dummy credentials and empty
config files, and every client is created inside ``moto.mock_aws``.
"""

from __future__ import annotations

import json
from pathlib import Path

import boto3
import pytest

ACCOUNT = "123456789012"
REGION = "us-east-1"
PROJECT = "rl-inventory"
BUCKET = f"{PROJECT}-{ACCOUNT}-{REGION}"
ROLE_ARN = f"arn:aws:iam::{ACCOUNT}:role/{PROJECT}-sagemaker-execution"
IMAGE = f"763104351884.dkr.ecr.{REGION}.amazonaws.com/pytorch-inference:2.5-cpu"
TAG = [{"Key": "project", "Value": PROJECT}]


def isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Dummy credentials, no shared config, no instance metadata."""
    for key in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))


def session() -> boto3.Session:
    """A session in the test region (call inside ``mock_aws``)."""
    return boto3.Session(region_name=REGION)


def stack(sess: boto3.Session, *, bucket: str = BUCKET) -> None:
    """A stand-in for ``infra/stack.yaml``: a stack owning the project bucket."""
    template = {
        "Resources": {"Bucket": {"Type": "AWS::S3::Bucket", "Properties": {"BucketName": bucket}}},
        "Outputs": {"BucketName": {"Value": {"Ref": "Bucket"}}},
    }
    sess.client("cloudformation").create_stack(StackName=PROJECT, TemplateBody=json.dumps(template))


def objects(sess: boto3.Session, n: int, *, bucket: str = BUCKET) -> None:
    """``n`` small objects under several prefixes."""
    s3 = sess.client("s3")
    for i in range(n):
        prefix = ("code", "data", "output", "checkpoints")[i % 4]
        s3.put_object(Bucket=bucket, Key=f"{prefix}/file-{i}.bin", Body=b"x" * (i + 1))


def serving(sess: boto3.Session, name: str = f"{PROJECT}-policy", *, tags: bool = False) -> None:
    """A model, an endpoint config and an endpoint, all called ``name``."""
    sm = sess.client("sagemaker")
    extra = {"Tags": TAG} if tags else {}
    sm.create_model(
        ModelName=name, ExecutionRoleArn=ROLE_ARN, PrimaryContainer={"Image": IMAGE}, **extra
    )
    sm.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[
            {
                "VariantName": "primary",
                "ModelName": name,
                "InitialInstanceCount": 1,
                "InstanceType": "ml.m5.large",
            }
        ],
        **extra,
    )
    sm.create_endpoint(EndpointName=name, EndpointConfigName=name, **extra)


def notebook(sess: boto3.Session, name: str = f"{PROJECT}-notebook") -> None:
    """A running notebook instance."""
    sess.client("sagemaker").create_notebook_instance(
        NotebookInstanceName=name, InstanceType="ml.t3.medium", RoleArn=ROLE_ARN, Tags=TAG
    )


def everything(sess: boto3.Session, n_objects: int = 7) -> None:
    """Stack, bucket with objects, serving resources and a notebook."""
    stack(sess)
    objects(sess, n_objects)
    serving(sess)
    notebook(sess)
