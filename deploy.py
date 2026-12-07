#!/usr/bin/env python3
"""
Deploy the multi-tier-cache document agent to Amazon Bedrock AgentCore.

Packages the source, uploads it to an S3 source bucket (created if missing),
and creates or updates the CloudFormation stack. The stack builds the ARM64
container with CodeBuild and provisions the AgentCore Runtime, and — when
--enable-redis is set (default) — an Amazon ElastiCache cluster, a VPC, and the
VPC endpoints the runtime needs in VPC mode.

Usage:
    python deploy.py                      # deploy with Redis (default)
    python deploy.py --no-redis           # deploy without Redis (public runtime)
    STACK=my-stack REGION=us-west-2 python deploy.py

Requires: boto3, and AWS credentials with permission to create the stack's
resources (CloudFormation, S3, ECR, CodeBuild, IAM, ElastiCache, EC2/VPC,
Bedrock AgentCore).
"""
import argparse
import hashlib
import io
import os
import sys
import zipfile

import boto3

STACK = os.environ.get("STACK", "multi-tier-cache-agent")
PREFIX = os.environ.get("STACK_PREFIX", STACK)
REGION = os.environ.get("REGION", os.environ.get("AWS_REGION", "us-east-1"))
MODEL = os.environ.get("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
SRC_KEY = "source/agent-source.zip"

# Files to include in the source zip (what the container needs at runtime).
INC_EXT = {".py", ".txt"}
INC_FILES = {"Dockerfile"}
EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", "docs", "screenshots"}


def _include(path: str) -> bool:
    base = os.path.basename(path)
    if base.startswith("_") or base.startswith("."):
        return False
    if base in INC_FILES:
        return True
    return os.path.splitext(base)[1] in INC_EXT


def _package(src_dir: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            for f in files:
                full = os.path.join(root, f)
                if _include(full):
                    zf.write(full, os.path.relpath(full, src_dir))
    return buf.getvalue()


def _ensure_bucket(s3, bucket: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        print(f"Creating source bucket {bucket} ...")
        if REGION == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": REGION},
            )


def _stack_exists(cfn, name: str) -> bool:
    try:
        cfn.describe_stacks(StackName=name)
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-redis", action="store_true",
                    help="Deploy without ElastiCache/VPC (public runtime).")
    ap.add_argument("--artifact-mcp-arn", default=os.environ.get("ARTIFACT_MCP_ARN", ""),
                    help="Optional Artifact MCP runtime ARN.")
    args = ap.parse_args()

    enable_redis = "false" if args.no_redis else "true"
    acct = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
    src_bucket = f"{PREFIX}-src-{acct}"

    s3 = boto3.client("s3", region_name=REGION)
    cfn = boto3.client("cloudformation", region_name=REGION)

    _ensure_bucket(s3, src_bucket)

    src_dir = os.path.dirname(os.path.abspath(__file__))
    zip_bytes = _package(src_dir)
    version = hashlib.sha256(zip_bytes).hexdigest()[:12]
    s3.put_object(Bucket=src_bucket, Key=SRC_KEY, Body=zip_bytes)
    print(f"Packaged source: version={version} ({len(zip_bytes)} bytes) -> s3://{src_bucket}/{SRC_KEY}")

    params = [
        {"ParameterKey": "StackPrefix", "ParameterValue": PREFIX},
        {"ParameterKey": "BedrockModelId", "ParameterValue": MODEL},
        {"ParameterKey": "ArtifactMcpArn", "ParameterValue": args.artifact_mcp_arn},
        {"ParameterKey": "SourceBucket", "ParameterValue": src_bucket},
        {"ParameterKey": "SourceKey", "ParameterValue": SRC_KEY},
        {"ParameterKey": "SourceVersion", "ParameterValue": version},
        {"ParameterKey": "EnableRedis", "ParameterValue": enable_redis},
    ]
    template = open(os.path.join(src_dir, "template.yaml")).read()
    action = cfn.update_stack if _stack_exists(cfn, STACK) else cfn.create_stack
    verb = "Updating" if action is cfn.update_stack else "Creating"
    print(f"{verb} stack {STACK} in {REGION} (redis={enable_redis}) ...")
    try:
        action(StackName=STACK, TemplateBody=template, Parameters=params,
               Capabilities=["CAPABILITY_NAMED_IAM"])
    except Exception as exc:
        if "No updates are to be performed" in str(exc):
            print("No changes to deploy.")
            return 0
        print(f"Deploy failed: {exc}", file=sys.stderr)
        return 1
    print(f"Stack {verb.lower()} started. Track progress in the CloudFormation console "
          f"or with:\n  aws cloudformation wait stack-{'update' if verb=='Updating' else 'create'}-complete "
          f"--stack-name {STACK} --region {REGION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
