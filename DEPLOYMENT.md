# Deployment runbook

This runbook walks you through deploying the multi-tier document and image cache
agent into your own AWS account, verifying it, running the demo UI, and tearing it
down. Follow it top to bottom the first time.

Estimated time: 20–30 minutes (most of it waiting for CloudFormation and the
CodeBuild image build). Estimated standing cost while running: roughly $45–50 per
month for a single-node cache plus interface VPC endpoints — delete the stack when
you are done (see [Teardown](#7-teardown)).

---

## 1. Prerequisites

### 1.1 Tools on your machine

| Tool | Version | Check |
|---|---|---|
| Python | 3.12+ | `python3 --version` |
| pip | recent | `pip --version` |
| AWS CLI | v2 | `aws --version` |
| boto3 | 1.35+ | `pip install boto3` |

Docker is **not** required locally. The container image is built in AWS CodeBuild.

### 1.2 AWS account and credentials

- An AWS account where you can create IAM roles, VPCs, and ElastiCache.
- Credentials configured (`aws configure`, SSO, or environment variables).
- Confirm the identity you will deploy with:

  ```bash
  aws sts get-caller-identity
  ```

### 1.3 Amazon Bedrock model access

Enable access to the foundation models the agent uses, in the Region you will
deploy to:

- The answering model (default `us.anthropic.claude-sonnet-5`).
- The summarization model (default `us.anthropic.claude-haiku-4-5-20251001-v1:0`).

In the Amazon Bedrock console, go to **Model access** and enable the Anthropic
Claude models, or verify with:

```bash
aws bedrock list-foundation-models --region us-east-1 \
  --query "modelSummaries[?contains(modelId,'claude')].modelId" --output text
```

If a model is not enabled, deployment succeeds but the first invocation fails with
an access error.

### 1.4 IAM permissions to deploy

The identity running `deploy.py` needs permission to create the stack's resources.
For a first deployment in a sandbox account, an administrator or power-user role is
simplest. For a least-privilege setup, the deployer needs to create and manage:
CloudFormation stacks, S3 buckets, ECR repositories, CodeBuild projects, IAM roles
and policies, Lambda functions, ElastiCache clusters, EC2/VPC resources (VPC,
subnets, route tables, security groups, VPC endpoints), Bedrock AgentCore Runtime
and Memory, and CloudWatch Logs.

---

## 2. Choose your Region and Availability Zones

> **Important:** Amazon Bedrock AgentCore Runtime supports only specific
> Availability Zones. The template pins the private subnets to two AZs via the
> `AgentSubnetAZA` and `AgentSubnetAZB` parameters. The defaults
> (`us-east-1a`, `us-east-1c`) are valid for **us-east-1 only**.

If you deploy in a different Region, find two supported AZs first. List the AZ
name-to-zone-id mapping for your Region:

```bash
aws ec2 describe-availability-zones --region <your-region> \
  --query "AvailabilityZones[].{name:ZoneName,id:ZoneId}" --output table
```

AgentCore supports specific zone-ids (in us-east-1 these are `use1-az1`,
`use1-az2`, `use1-az4`). Pick two AZ **names** that map to supported zone-ids and
pass them as parameters (see step 4.2). Using an unsupported AZ causes the runtime
to fail during creation and the stack to roll back.

---

## 3. Get the code

Clone or copy this folder, then change into it:

```bash
cd 15-multi-tier-cache-agent
pip install boto3
```

Optionally copy the environment template and adjust:

```bash
cp .env.example .env
```

---

## 4. Deploy

### 4.1 Standard deploy (with Amazon ElastiCache)

```bash
python deploy.py
```

This packages the source, creates an S3 source bucket if needed, uploads the zip,
and creates the CloudFormation stack. CodeBuild builds the ARM64 image, then the
stack provisions the runtime, the VPC, the ElastiCache cluster, and the VPC
endpoints.

### 4.2 Deploying in a non-default Region or with custom names

`deploy.py` reads settings from environment variables:

```bash
STACK=my-cache-agent \
REGION=us-west-2 \
BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-5 \
python deploy.py
```

To set the Availability Zones for a non-us-east-1 Region, deploy the template
directly with the AZ parameters (the helper script uses template defaults):

```bash
# Package + upload first with deploy.py in --no-redis mode to create the bucket,
# or upload the zip yourself, then:
aws cloudformation create-stack \
  --stack-name my-cache-agent \
  --template-body file://template.yaml \
  --capabilities CAPABILITY_NAMED_IAM \
  --region us-west-2 \
  --parameters \
    ParameterKey=StackPrefix,ParameterValue=my-cache-agent \
    ParameterKey=SourceBucket,ParameterValue=<your-source-bucket> \
    ParameterKey=SourceKey,ParameterValue=source/agent-source.zip \
    ParameterKey=SourceVersion,ParameterValue=<hash> \
    ParameterKey=EnableRedis,ParameterValue=true \
    ParameterKey=AgentSubnetAZA,ParameterValue=us-west-2a \
    ParameterKey=AgentSubnetAZB,ParameterValue=us-west-2b
```

### 4.3 Quick trial without the cache

To try the agent without provisioning the VPC and ElastiCache (public runtime,
no cross-session cache):

```bash
python deploy.py --no-redis
```

### 4.4 Wait for completion

```bash
aws cloudformation wait stack-create-complete \
  --stack-name multi-tier-cache-agent --region us-east-1
```

The first deploy takes longer than later updates because ElastiCache and the VPC
endpoints are slow to create. Expect 10–20 minutes.

---

## 5. Verify the deployment

### 5.1 Stack status and outputs

```bash
aws cloudformation describe-stacks --stack-name multi-tier-cache-agent \
  --query "Stacks[0].StackStatus" --output text
# expect: CREATE_COMPLETE

aws cloudformation describe-stacks --stack-name multi-tier-cache-agent \
  --query "Stacks[0].Outputs" --output table
```

Note the `AgentRuntimeArn` and `RedisEndpoint` outputs.

### 5.2 Smoke-test the runtime

```bash
python - <<'PY'
import json, hashlib, boto3
REGION = "us-east-1"
STACK = "multi-tier-cache-agent"
cfn = boto3.client("cloudformation", REGION)
out = {o["OutputKey"]: o["OutputValue"]
       for o in cfn.describe_stacks(StackName=STACK)["Stacks"][0]["Outputs"]}
arn, bucket = out["AgentRuntimeArn"], out["DocumentsBucket"]
sid = ("smoke-" + hashlib.sha256(b"smoke").hexdigest())[:64]
rc = boto3.client("bedrock-agentcore", REGION)
r = rc.invoke_agent_runtime(
    agentRuntimeArn=arn, runtimeSessionId=sid, qualifier="DEFAULT",
    payload=json.dumps({"prompt": "Say hello in one sentence.", "user_id": "smoke"}).encode(),
    contentType="application/json", accept="application/json")
body = r["response"]; raw = body.read() if hasattr(body, "read") else bytes(body)
print(json.loads(raw.decode()).get("response", raw.decode())[:200])
PY
```

A one-sentence reply confirms the runtime is up and can reach Amazon Bedrock. If
you deployed with Redis (VPC mode), a successful reply also confirms the VPC
endpoints are routing traffic to Bedrock correctly.

### 5.3 Confirm the cache is serving (Redis deploys only)

Upload a document and ask two questions (the demo UI in step 6 is the easy way),
then check that ElastiCache recorded commands:

```bash
CID=$(aws elasticache describe-cache-clusters --region us-east-1 \
  --query "CacheClusters[?contains(CacheClusterId,'mtcache')].CacheClusterId | [0]" --output text)
aws cloudwatch get-metric-statistics --namespace AWS/ElastiCache \
  --metric-name GetTypeCmds --dimensions Name=CacheClusterId,Value=$CID \
  --start-time "$(date -u -v-15M +%Y-%m-%dT%H:%M:%S)" \
  --end-time "$(date -u +%Y-%m-%dT%H:%M:%S)" \
  --period 60 --statistics Sum --region us-east-1 \
  --query "Datapoints[].[Timestamp,Sum]" --output text
```

Non-zero `GetTypeCmds` when you run traffic confirms the runtime is using the
cache. Note: the `CurrItems` metric can lag and read 0 even when the cache is
working, so use the command counters.

---

## 6. Run the demo UI

```bash
pip install streamlit boto3
STACK=multi-tier-cache-agent streamlit run streamlit_app.py
```

Open the local URL Streamlit prints. Then:

1. Upload a PDF, image, or document in a chat.
2. Ask a question. This is the cold turn: the agent extracts text, pre-renders
   page images, and answers; the summary is built in the background.
3. Ask a follow-up. Watch the cache badge under the response show a summary hit.
4. Ask about a specific page ("describe page 3"). The Agent Activity panel shows a
   single page sent to vision.
5. Open the sidebar **Runtime logs** to see the tier-level cache events.

The UI discovers the runtime from the stack outputs, so no manual endpoint
configuration is needed.

---

## 7. Teardown

Amazon ElastiCache and the interface VPC endpoints bill hourly. Remove them when
finished.

```bash
python cleanup.py                    # delete the stack (keeps S3 buckets)
python cleanup.py --delete-buckets   # also empty and delete the S3 buckets
```

Wait for and confirm deletion:

```bash
aws cloudformation wait stack-delete-complete \
  --stack-name multi-tier-cache-agent --region us-east-1
aws elasticache describe-cache-clusters --region us-east-1 \
  --query "CacheClusters[].CacheClusterId"   # expect empty
aws ec2 describe-vpc-endpoints --region us-east-1 \
  --query "VpcEndpoints[].VpcEndpointId"     # expect no stack endpoints
```

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Stack rolls back with "unsupported availability zones" | An `AgentSubnetAZ*` maps to an AZ AgentCore does not support | Set `AgentSubnetAZA`/`AgentSubnetAZB` to two supported AZ names for your Region (step 2) |
| First invocation returns an access/validation error | Bedrock model access not enabled | Enable the Claude models in the Region (step 1.3) |
| Runtime is up but invocations hang (Redis deploy) | A required VPC endpoint is missing, so Bedrock/S3/Logs calls have no route | Confirm the stack created the S3 gateway endpoint and the Bedrock, AgentCore, Logs, and ECR interface endpoints |
| Stack never reaches CREATE_COMPLETE; CodeBuild still running | The image build is slow or failed | Check the CodeBuild project's latest build status and logs in the console |
| Second deploy does not roll out new code | Image tag unchanged | `deploy.py` hashes the source; a real code change produces a new tag. Confirm your edit was saved |
| UI shows "stack not found" | Wrong stack name or Region | Set `STACK` and `AWS_REGION`/`REGION` to match your deployment |
| Cache badge shows all misses in a new session | New session started on a fresh microVM before summary landed | Ask the follow-up in the same session; with Redis, tiers persist across microVMs by content hash |

### Where to find logs

- **Application logs (real errors):**
  `/aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT`
- **CodeBuild image build logs:** the CodeBuild project named `<prefix>-image-build`
- **ElastiCache metrics:** CloudWatch namespace `AWS/ElastiCache`

```bash
aws logs tail /aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT \
  --since 10m --region us-east-1 --format short
```

---

## 9. What gets created

| Resource | Purpose | Standing cost |
|---|---|---|
| AgentCore Runtime | hosts the agent | per-request |
| Amazon ElastiCache (single node) | the multi-tier cache | ~$12/mo |
| VPC, subnets, route table, security groups | network for the cache | free |
| S3 gateway endpoint | S3 access in VPC mode | free |
| 5 interface VPC endpoints (Bedrock, AgentCore, Logs, ECR api/dkr) | egress in VPC mode | ~$36/mo + data |
| S3 buckets (source, documents) | code + documents | storage only |
| ECR repository | container image | storage only |
| CodeBuild project | builds the image | per-build minutes |
| AgentCore Memory | durable cache-key manifest | per-use |
| IAM roles, Lambda (custom resource) | deployment plumbing | free |

Deleting the stack removes all of these except the S3 buckets (unless you pass
`--delete-buckets`).
