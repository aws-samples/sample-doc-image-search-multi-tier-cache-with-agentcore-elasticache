#!/usr/bin/env python3
"""
Tear down the multi-tier-cache document agent stack to stop all charges.

Deletes the CloudFormation stack (AgentCore Runtime, Amazon ElastiCache, the VPC
and its endpoints, security groups, ECR repo, CodeBuild, IAM roles). Optionally
empties and removes the source bucket. The documents bucket is left in place by
default because it may hold data you want to keep; pass --delete-buckets to
remove it too.

Usage:
    python cleanup.py                 # delete the stack
    python cleanup.py --delete-buckets  # also empty+delete source and docs buckets
    STACK=my-stack REGION=us-west-2 python cleanup.py
"""
import argparse
import os
import sys

import boto3

STACK = os.environ.get("STACK", "multi-tier-cache-agent")
PREFIX = os.environ.get("STACK_PREFIX", STACK)
REGION = os.environ.get("REGION", os.environ.get("AWS_REGION", "us-east-1"))


def _empty_and_delete_bucket(s3, bucket: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        print(f"Bucket {bucket} not found — skipping.")
        return
    print(f"Emptying bucket {bucket} ...")
    paginator = s3.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket):
        to_delete = []
        for key in ("Versions", "DeleteMarkers"):
            for obj in page.get(key, []):
                to_delete.append({"Key": obj["Key"], "VersionId": obj["VersionId"]})
        if to_delete:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": to_delete})
    try:
        s3.delete_bucket(Bucket=bucket)
        print(f"Deleted bucket {bucket}.")
    except Exception as exc:
        print(f"Could not delete {bucket}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-buckets", action="store_true",
                    help="Also empty and delete the source and documents buckets.")
    args = ap.parse_args()

    acct = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
    cfn = boto3.client("cloudformation", region_name=REGION)

    print(f"Deleting stack {STACK} in {REGION} ...")
    try:
        cfn.delete_stack(StackName=STACK)
        print("Delete started. Wait for completion with:\n"
              f"  aws cloudformation wait stack-delete-complete --stack-name {STACK} --region {REGION}")
    except Exception as exc:
        print(f"delete_stack failed: {exc}", file=sys.stderr)
        return 1

    if args.delete_buckets:
        s3 = boto3.client("s3", region_name=REGION)
        _empty_and_delete_bucket(s3, f"{PREFIX}-src-{acct}")
        _empty_and_delete_bucket(s3, f"{PREFIX}-docs-{acct}")
    else:
        print("\nBuckets left in place. To remove them and their contents, re-run "
              "with --delete-buckets (this permanently deletes uploaded documents).")

    print("\nTip: confirm nothing bills after deletion:\n"
          "  aws elasticache describe-cache-clusters --region " + REGION + "\n"
          "  aws ec2 describe-vpc-endpoints --region " + REGION)
    return 0


if __name__ == "__main__":
    sys.exit(main())
