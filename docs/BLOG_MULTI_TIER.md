# High-performance document and image search using a multi-tiered cache with Amazon Bedrock AgentCore and Amazon ElastiCache

Conversational document agents spend most of their cost and latency in one place:
reading the document. A user uploads a PDF, asks a question, and the agent
downloads the file, runs vision extraction over every page, and answers. When the
user asks a follow-up, a naive agent repeats all of that work. For a 25-page
scanned report, that means re-downloading tens of megabytes and re-running vision
on content the agent processed one turn earlier.

In this post, we show how to remove that repeated work with a multi-tiered cache
built on Amazon Bedrock AgentCore and Amazon ElastiCache. The design extracts each
document once, answers follow-up turns from a cached summary and cached text, and
sends only the specific page images a question needs to the foundation model.
On an image-heavy document, warm follow-up turns respond in a fraction of the
cold-start time and skip the vision cost entirely.

## The challenge: every turn re-reads the document

A document agent handles a sequence of related questions about the same file. The
first turn is unavoidably expensive: the file must be fetched and its content
extracted. The problem is the turns after that. Three costs repeat on every naive
follow-up turn:

- **Re-download.** The raw file is pulled from Amazon Simple Storage Service
  (Amazon S3) again, often tens of megabytes.
- **Re-extraction.** Text is re-parsed, and scanned pages are re-run through
  optical character recognition (OCR) or a vision model.
- **Re-rasterization and re-vision.** To answer a question about a figure on page
  4, the agent renders the page to an image and calls a vision model, even if it
  did the same thing on the previous turn.

For a single-question interaction, none of this matters. For a multi-turn
conversation over an image-heavy document, it dominates both the latency the user
feels and the token cost.

## Solution overview

The core idea is to separate the work the agent does into tiers ordered by cost,
compute each tier once, and cache the result in Amazon ElastiCache so later turns
reuse it. The tiers, from cheapest to most expensive to produce, are:

1. **Full text** — the deterministically extracted text of the document.
2. **Summary** — a compact, structured summary of that text that includes a
   per-page inventory of which figures and images appear on each page.
3. **Page image encodings** — each page rendered once to a PNG bitmap, addressable
   by page number.
4. **Vision results** — a foundation model's answer about a specific page for a
   specific question.

A follow-up turn reads from the cheapest tier that can answer the question and
escalates to a more expensive tier only when the cheaper one is insufficient. The
escalation is an explicit tool call the agent makes, not an automatic behavior,
which keeps cheap turns cheap.

Amazon Bedrock AgentCore Runtime makes this practical for two reasons. First, it
routes the same `runtimeSessionId` to the same microVM instance for the life of a
session, so an open cache connection and warm state persist across turns. Second,
it provides a managed container contract — the agent serves `POST /invocations`
and `GET /ping` on port 8080, and AgentCore delivers the session id in the
`X-Amzn-Bedrock-AgentCore-Runtime-Session-Id` header — so the application code
focuses on agent logic while the runtime handles scaling and isolation.

Amazon ElastiCache holds every tier keyed by document content hash. Because the
cache is external to the microVM, it is durable across microVM recycles and shared
across sessions and replicas: a document opened by one user, or the same user in a
later session, resolves to the same cache entries and is never re-extracted.

The following diagram shows the architecture.

```
                 ┌───────────────────────────────────────────────┐
 user turn ─────▶│  Amazon Bedrock AgentCore Runtime             │
 {user_id,       │    Strands agent · Amazon Bedrock models      │
  prompt,        │                                               │
  s3_uri?,       │  Turn 1: extract + answer + async summarize   │
  model}         │  Turn 2+: answer from summary, escalate       │
                 └───────────────┬───────────────────────────────┘
                                 │ read/write per-tier keys
                 ┌───────────────▼───────────────────────────────┐
                 │  Amazon ElastiCache (shared, VPC-internal)    │
                 │   file:{id}:text      full extracted text     │
                 │   file:{id}:summary   compact summary         │
                 │   file:{id}:page:{n}:png    page encoding     │
                 │   file:{id}:page:{n}:vision:{qhash}  answer    │
                 └───────────────────────────────────────────────┘
                    ▲                                   ▲
                    │ raw documents                     │ models
              Amazon S3                            Amazon Bedrock
```

Figure 1 — Multi-tiered cache architecture. The agent runs on AgentCore Runtime;
each tier of extracted work is cached in Amazon ElastiCache and keyed by document
content hash.

## Prerequisites

To implement this solution, you need the following:

- An AWS account with access to Amazon Bedrock foundation models in your Region.
- An agent hosted on Amazon Bedrock AgentCore Runtime (this example uses the
  Strands Agents SDK).
- An Amazon S3 bucket for uploaded documents and generated artifacts.
- An Amazon ElastiCache cluster reachable from the runtime's Amazon Virtual
  Private Cloud (Amazon VPC).
- The runtime configured in VPC network mode, with a gateway VPC endpoint for
  Amazon S3 and interface VPC endpoints for Amazon Bedrock, AgentCore, Amazon
  CloudWatch Logs, and Amazon Elastic Container Registry (Amazon ECR).
- Familiarity with Python.

## Turn 1: extract once, cache every tier

The first time a document is referenced, the agent does the expensive work once
and populates every cache tier.

1. **Download and extract deterministically.** The agent fetches the file from
   Amazon S3 and extracts its full text using local libraries only, with no model
   call. Text-native PDFs use the PDF text layer, scanned pages fall through to
   OCR, and modern Office files (DOCX, PPTX, XLSX) are parsed by their respective
   Python libraries. The text is written to `file:{id}:text`.
2. **Cache page image encodings.** Every page is rendered once to a PNG bitmap and
   stored under `file:{id}:page:{n}:png` with its page number. Rasterization is
   the most CPU-intensive part of image handling, so doing it once up front means
   later image questions never pay for it again.
3. **Answer the turn-1 question** from the freshly extracted text.
4. **Summarize asynchronously.** In the background, a low-cost foundation model
   produces a compact summary of the text and writes it to `file:{id}:summary`.
   The summary includes a per-page image inventory: for each page, what it is
   about and which figures, charts, tables, or photographs appear on it, tagged
   with the page number. Summarizing does not block the turn-1 response.

Keys are content-addressed: `file_id` is a hash of the file bytes. Re-uploading
the same document resolves to the same keys, so extraction happens once per unique
document across the whole system.

## Turn 2 and beyond: answer from the cheapest sufficient tier

Follow-up turns read from the cache instead of re-reading the document.

1. **Answer from the summary.** The default path reads `file:{id}:summary` and
   answers against that compact summary using the user-selected model. No
   download, no re-extraction, no vision.
2. **Escalate to full text.** If the summary lacks the detail the question needs,
   a sentinel tool returns `file:{id}:text` from the cache — a pure cache read
   with no model extraction and no Amazon S3 access.
3. **Escalate to images.** If the answer requires visual inspection — a signature,
   a stamp, a chart shape, a photograph, or page layout — the agent calls the
   image sentinel. It resolves the file from the cache by its Amazon S3 URI,
   serves the cached page encoding, and runs vision only for the specific page and
   question. The result is cached under `file:{id}:page:{n}:vision:{qhash}`, so an
   identical question later is a pure cache read.

When a page's encoding is already cached, the agent serves it without downloading
the raw file from Amazon S3 and without re-opening the document. The raw file is
fetched only on a genuine cache miss.

## Selective image retrieval: send only the pages that matter

This is the central objective of the design. A naive multimodal agent that needs
to inspect a document sends every page image to the model. For a 30-page report,
that is 30 large image payloads in the context window, most of them irrelevant to
the question, which raises token cost and latency and dilutes the model's
attention across pages it does not need.

The multi-tiered cache avoids this by using the summary as an index into the
images. The per-page image inventory records which pages exist, what each page is
about, and the figures on each page with their page numbers. That inventory is
cheap text and is always in context because it lives in the summary tier.

When a question needs visual detail, the agent reads the inventory, identifies the
specific pages whose figures are relevant, and requests only those page encodings.
The model receives the extracted text plus a small, targeted set of page images.
For a 30-page financial report where the user asks about a revenue chart, the
inventory records that the chart is figure 2 on page 6. The agent requests the
page 6 encoding alone. One image enters the context instead of thirty, and the
answer is grounded in exactly the page that contains the chart.

This makes retrieval accurate and compact at the same time. It is accurate because
the inventory tells the agent precisely which pages carry the relevant visual. It
is compact because only the matching page encodings enter the context. And it
remains complete because the text tier still supplies the full narrative and the
inventory guarantees no relevant figure is missed.

### Measured: asking about one page sends one image

The following numbers come from the reference implementation on an 8-page
document, comparing a targeted question against a full-document visual inspection.
Each image request logs which pages it sends to the vision model and the total
image payload.

| Question | Pages sent to vision | Image payload | Share of document |
|----------|:--------------------:|--------------:|:-----------------:|
| "Describe page 3"                     | 1 of 8 (page 3 only) |  2.5 MB |  12% |
| "Inspect every page" (naive baseline) | 8 of 8               | 22.8 MB | 100% |

Asking about page 3 sent a single page image, 2.5 MB, to the model. Forcing a
whole-document inspection sent all eight pages, 22.8 MB. For the targeted question,
the agent put roughly one-ninth of the visual payload into the context, and the
answer was grounded in exactly the page that held the photographs. The saving
scales with document size: on a 30-page report where a question touches one figure,
the selective path sends about 3% of the image payload a naive agent would load.

Each image request emits a log line that makes the saving auditable per turn:

```
[imgsel] request  total_pages=8  requested='3'  pages_sent=[3]  n_images=1
[imgsel] sent     pages_sent=1/8  image_bytes=2,588,170  pct_of_doc=12%
```

## The cache key schema

Every tier maps to a content-addressed key in Amazon ElastiCache. Text-heavy
tiers key on the file content hash alone so they deduplicate across conversations;
a per-conversation index tracks which files a given chat can reference.

```
conv:{conversation_id}:files          set of file_ids referenced in this chat
conv:{conversation_id}:{file_id}:meta filename, page count, content type, S3 URI
file:{file_id}:text                   deterministic full extracted text
file:{file_id}:summary                async compact summary (turn-2 default)
file:{file_id}:pdf                     normalized document bytes (skips S3 re-read)
file:{file_id}:page:{n}:png           rasterized page encoding, per page number
file:{file_id}:page:{n}:vision:{qh}   vision answer; qh = hash of the question
```

Two hashing rules keep results correct. Page encodings are prompt-independent, so
a page's rendered PNG is keyed by page number alone and reused across every
question about that page. Vision results are prompt-dependent, so the question
hash is part of the key: two different questions about the same page never
collide, and an identical question reuses the cached answer.

## How the cache is implemented

The cache logic is small and sits behind a narrow interface so the agent's tools
never know which store backs it. Every expensive tier is served through the same
get-or-compute pattern: check the cache, and on a miss acquire a short distributed
lock, re-check, compute once, and store. The lock (`SET NX PX`) stops two
concurrent turns from rendering or vision-processing the same page twice.

```python
def get_or_rasterize(conversation_id, file_id, page, raster_fn) -> bytes:
    """Return the cached PNG for a page, or render once via raster_fn() on miss."""
    key = f"file:{file_id}:page:{page}:png"
    cached = cache.get(key)
    if cached is not None:
        log_cache("HIT", "raster", file_id, page=page)
        return cached
    got = cache.acquire_lock(key)          # SET NX PX
    try:
        cached = cache.get(key)            # re-check after acquiring the lock
        if cached is not None:
            return cached
        log_cache("MISS", "raster", file_id, page=page)
        data = raster_fn()                 # expensive render, done once
        cache.set(key, data)
        return data
    finally:
        if got:
            cache.release_lock(key)
```

Vision results reuse the rendered page across every question but key on the prompt
hash, because the model's answer depends on what was asked:

```python
def get_or_vision(conversation_id, file_id, ref, prompt, vision_fn) -> str:
    ph = sha256(prompt)[:12]                       # answer depends on the question
    key = f"file:{file_id}:{ref}:vision:{ph}"      # ref = "page:4" or "region:<h>"
    cached = cache.get(key)
    if cached is not None:
        return cached
    result = vision_fn()                           # the multi-second Bedrock call
    cache.set(key, result)
    return result
```

The image sentinel is the only tool that pulls pixels. On a warm turn it resolves
the file by its Amazon S3 URI through the conversation index and serves the cached
page encoding, so it never re-downloads or re-opens the document:

```python
@tool
def request_document_image(s3_uri, pages="", regions="", question=""):
    """SENTINEL: inspect specific pages/regions visually. Call ONLY when the text
    cannot answer (signatures, stamps, chart shapes, photos, layout)."""
    conv = current_conversation()
    meta = find_file_by_s3_uri(conv, s3_uri)       # resolve id from cache, no S3 GET
    file_id = meta["file_id"] if meta else None
    for page in parse_pages(pages, total=meta["pages"]):
        png = get_or_rasterize(conv, file_id, page, lambda: render_on_miss(s3_uri, page))
        answer = get_or_vision(conv, file_id, f"page:{page}", question,
                               lambda: vision_call(png, question))
```

Amazon ElastiCache stores bytes, so a one-byte type tag lets the backend
reconstruct the original Python type on read:

```python
@staticmethod
def _encode(value) -> bytes:
    if isinstance(value, (bytes, bytearray)): return b"b" + bytes(value)
    if isinstance(value, str):                return b"s" + value.encode("utf-8")
    if isinstance(value, set):                return b"x" + json.dumps(sorted(value)).encode()
    return b"j" + json.dumps(value, default=str).encode("utf-8")
```

## Durable keys with Amazon Bedrock AgentCore Memory

When a document is first registered, the agent writes a small manifest to Amazon
Bedrock AgentCore Memory recording the file's cache keys, its Amazon S3 URI, and
its page count. If the microVM is later recycled, a new session retrieves the
manifest from AgentCore Memory and reads the tiers straight from the durable
Amazon ElastiCache cache, so the document is never re-extracted. The manifest is
the durable pointer; ElastiCache holds the durable data.

```python
store_cache_manifest(conversation_id, user_id, {
    "file_id": file_id, "filename": filename, "s3_uri": s3_uri, "pages": pages,
    "keys": {
        "text":     "file:{id}:text",
        "summary":  "file:{id}:summary",
        "pdf":      "file:{id}:pdf",
        "page_png": "file:{id}:page:{n}:png",
    },
})
```

## Results

We measured per-operation cost across three documents of different sizes with the
Amazon ElastiCache backend. The numbers isolate the cost of each operation the
cache serves, so the saving from a cache hit is the difference between the cold
operation and a warm cache read.

| Document        | S3 download | Text extract | Page raster (cold) | ElastiCache read (warm) | Vision call (cold) |
|-----------------|------------:|-------------:|-------------------:|------------------------:|-------------------:|
| 23 MB, 8 pages  |       1,537 |           65 |                482 |                    ~0.5 |              6,018 |
| 275 KB, 9 pages |         220 |           35 |                 57 |                    ~0.5 |              5,472 |
| 2 MB flyer      |         171 |          219 |                155 |                    ~0.5 |              4,909 |

All times are median milliseconds. Amazon ElastiCache reported server-side command
latency of roughly 2 microseconds for GET and 8 microseconds for SET during the
test; including the VPC network hop, the end-to-end read is well under a
millisecond (approximately 0.5 ms). That is four orders of magnitude cheaper than
the 5–6 second vision call it replaces.

The vision tier dominates, which is why the sentinel gate matters. The
architecture pays the multi-second vision cost only when a question genuinely
needs pixels, and only once per unique page-and-question. Every repeat is a
sub-millisecond cache read. On an image-heavy document with several follow-up
image questions, avoiding even a handful of redundant vision calls saves tens of
seconds of cumulative latency and the corresponding token cost. The extracted
text and summary reads are similarly sub-millisecond and, because they live in
Amazon ElastiCache, survive a microVM recycle and are shared across sessions.

The end-to-end turn time a user sees also includes the answering model generating
its response, which is independent of the cache. The cache removes the retrieval
and extraction cost; it does not change how long the model takes to write its
answer.

## Observability

Each tool emits a structured cache event on every read: the tier (summary, text,
raster, or vision), whether it was a hit or miss, and the file it referenced.
These events land in Amazon CloudWatch and drive a live cache activity panel, so a
per-turn badge shows which tiers were hit:

```
CACHE  2 hit / 0 miss (100%)  ·  summary: 1/1  ·  text: 1/1
CACHE  1 hit / 1 miss (50%)   ·  raster: 1/1   ·  vision: 0/1
```

The second line is the signature of a first-time image question: the page encoding
is a hit because turn 1 pre-rendered it, and the vision result is a miss because
the specific question has not been asked before. To confirm the runtime is using
the cache, watch the Amazon ElastiCache `SetTypeCmds` and `GetTypeCmds` metrics,
which track actual command volume.

## Trying it out: the Streamlit application

The reference implementation ships with a Streamlit chat application that
exercises every tier of the cache and surfaces what the agent did on each turn.

- **Uploading a document.** Each chat has its own uploader for PDFs, images, and
  audio or video files. Uploaded files are scoped to the conversation, so
  switching chats never mixes documents. The first question about a new file is
  the cold turn: the agent extracts text, pre-renders page encodings, and answers
  while the summary generates in the background.
- **Per-chat backend and model.** Two dropdowns at the top of each chat control
  the turn. The model selector chooses which foundation model answers, sent to
  the runtime in the request payload, so different chats can use different models.
- **Cache activity per turn.** Under each response, an Agent Activity panel lists
  the tools called and their timings, and a cache badge summarizes which tiers
  were hit. A summary-answered turn shows a summary hit and no vision call; a
  first-time image question shows a page-encoding hit and a single vision miss,
  then both hit on a repeat.
- **Selective image retrieval.** Asking about a specific page shows the image
  sentinel firing for that page alone in the activity trace.
- **Runtime logs.** The sidebar includes a runtime logs viewer that streams the
  structured cache and image-selection events, so you can correlate the UI with
  tier-level activity without leaving the application.

## Sizing and deployment considerations

- **Cluster size.** A single-node cache is enough for a team-scale deployment.
  Page encodings are the largest entries; size the node for the number of
  concurrently active documents times their page count, not the total corpus.
- **Networking.** Reaching Amazon ElastiCache requires the runtime in VPC network
  mode. VPC mode removes default egress, so add a gateway VPC endpoint for Amazon
  S3 and interface VPC endpoints for Amazon Bedrock, AgentCore, Amazon CloudWatch
  Logs, and Amazon ECR to preserve access to those services.
- **Availability zones.** AgentCore Runtime supports only specific Availability
  Zones. Pin the private subnets to supported zones explicitly rather than relying
  on automatic selection, or the runtime update fails.
- **Eviction.** Configure a `maxmemory` policy of `allkeys-lru` so the least
  recently used entries are evicted first under pressure.
- **Security.** Enable in-transit and at-rest encryption on the cache, and scope
  the runtime's security group so only the agent can reach the cache port.

## Clean up

To avoid ongoing charges, delete the resources you created when you are finished.
The Amazon ElastiCache node and the interface VPC endpoints incur hourly charges
whether or not the agent is handling traffic, so remove them promptly.

1. **Delete the CloudFormation stack.** If you deployed with the provided
   template, deleting the stack removes the AgentCore Runtime, the Amazon
   ElastiCache cluster, the VPC endpoints, the VPC and subnets, and the security
   groups in one operation:

   ```bash
   aws cloudformation delete-stack --stack-name <your-stack-name>
   aws cloudformation wait stack-delete-complete --stack-name <your-stack-name>
   ```

   Alternatively, to stop the recurring cache and networking charges but keep the
   agent running, redeploy with the Redis option disabled. That reverts the
   runtime to public networking and tears down the Amazon ElastiCache cluster and
   the VPC endpoints.
2. **Confirm the Amazon ElastiCache cluster is gone** — it is the largest
   standing cost: `aws elasticache describe-cache-clusters`.
3. **Confirm the interface VPC endpoints are gone** — each bills hourly:
   `aws ec2 describe-vpc-endpoints`.
4. **Empty and remove the Amazon S3 bucket** if you no longer need the uploaded
   documents and generated artifacts.
5. **Delete the Amazon Bedrock AgentCore Memory resource** if it was created
   outside the stack, and remove the Amazon CloudWatch log groups if you do not
   need the retained logs.

Amazon Bedrock model invocations are billed per request, so they stop incurring
cost as soon as you stop sending traffic; there is no standing charge to remove
for the models themselves.

## Conclusion

Combining Amazon Bedrock AgentCore Runtime with a multi-tiered cache in Amazon
ElastiCache turns a document agent from something that re-reads the file on every
turn into one that does the expensive work once and reuses it. AgentCore keeps
each session pinned to a warm microVM with an open cache connection; Amazon
ElastiCache holds the extracted text, summary, page encodings, and vision results
across sessions and replicas; and Amazon Bedrock AgentCore Memory keeps a durable
manifest of the cache keys. The agent answers from the cheapest sufficient tier
and gates the expensive vision path behind an explicit decision, sending only the
page images a question actually needs.

The result is an agent that stays fast and cost-efficient on the workload where
naive implementations fall down: long conversations over large, image-heavy
documents. The same tiering principle extends to other retrieval-heavy agents —
cache each unit of expensive work once, address it by content, and let the agent
climb the tiers only as far as each question requires.
