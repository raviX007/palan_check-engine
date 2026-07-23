# PDF Document Processing & RAG Pipeline — Complete Guide

> **Project:** RegulationCheck
> **Audience:** Ravi (fresher-friendly — assumes zero prior context)
> **Last Updated:** May 2026

---

## What Are We Building?

When a user uploads a PDF document, two things need to happen:

**Part A — Data Ingestion (happens once per upload, in the background):**
1. **Extract** all text, tables, and images from the PDF — section by section
2. **Save** the extracted data in a structured relational database (PostgreSQL)
3. **Create embeddings** (mathematical representations of the text) so we can search semantically
4. **Store embeddings** in a vector database (Qdrant) for fast search

**Part B — Search & Retrieval (happens on every user query):**
5. **Search** Qdrant using hybrid search (keyword + semantic)
6. **Rerank** results using Cohere for precision
7. **Fetch** full content from PostgreSQL and return to user

---

## Part A: The Ingestion Pipeline

```mermaid
flowchart TD
    A["1. PDF Upload"]
    B["2. Marker API"]
    C["3. PostgreSQL"]
    D["4. OpenAI Embedding"]
    E["5. Qdrant DB"]

    A --> B --> C --> D --> E
```

**Think of it like a factory assembly line:**
- Station 1 (Marker API): Reads the PDF and breaks it into sections
- Station 2 (PostgreSQL): Saves each section with its metadata
- Station 3 (OpenAI Embedding): Converts text into numbers (vectors) that capture meaning
- Station 4 (Qdrant): Stores those vectors so we can search by meaning later

---

### Step 1: PDF Extraction via Marker Datalab API

#### What is Marker?

Marker is an API by Datalab that reads PDFs and returns **structured JSON** output. Unlike a simple text extractor, Marker understands document structure — it identifies headings, sections, paragraphs, tables, and images.

#### How We Call Marker

```
POST https://www.datalab.to/api/v1/marker
```

We send the PDF file, Marker processes it and returns a JSON response.

#### What Marker Returns (Simplified Example)

> **Note:** The JSON below is simplified for illustration. The actual Marker API response may have additional fields, different nesting, or different field names. Always refer to the [Marker API documentation](https://www.datalab.to/docs) for the exact schema. The key concept — flat blocks with `block_type` and `text` — is accurate.

```json
{
  "success": true,
  "result": {
    "blocks": [
      {
        "id": "block_0",
        "block_type": "SectionHeader",
        "html": "<h1>1. Introduction</h1>",
        "text": "1. Introduction"
      },
      {
        "id": "block_1",
        "block_type": "Text",
        "html": "<p>This document outlines the data protection requirements...</p>",
        "text": "This document outlines the data protection requirements..."
      },
      {
        "id": "block_2",
        "block_type": "Table",
        "html": "<table>...</table>",
        "text": "| Column1 | Column2 |\n|---------|---------|"
      },
      {
        "id": "block_3",
        "block_type": "Picture",
        "html": "<img src='data:image/png;base64,...' />",
        "text": ""
      },
      {
        "id": "block_4",
        "block_type": "SectionHeader",
        "html": "<h2>1.1 Scope</h2>",
        "text": "1.1 Scope"
      },
      {
        "id": "block_5",
        "block_type": "Text",
        "html": "<p>The scope of this policy covers all personal data...</p>",
        "text": "The scope of this policy covers all personal data..."
      }
    ]
  }
}
```

#### Post-Processing: Building the Hierarchy

Marker gives us **flat blocks**. We need to **group them into sections** based on the heading hierarchy. This is the post-processing step.

**How the grouping works:**
1. Walk through blocks top to bottom
2. When you hit a `SectionHeader`, start a new section
3. All subsequent `Text`, `Table`, `Picture` blocks belong to that section
4. Until you hit the next `SectionHeader`

**Example: Flat blocks → Grouped sections**

```
FLAT BLOCKS FROM MARKER:              GROUPED INTO SECTIONS:
─────────────────────────              ─────────────────────
block_0: SectionHeader "1. Intro"  ──► Section: "1. Introduction"
block_1: Text "This document..."   ──►   ├── Text: "This document..."
block_2: Table "| Col1 | Col2 |"   ──►   ├── Table: "| Col1 | Col2 |"
block_3: Picture base64...         ──►   └── Image: <IMAGE>base64</IMAGE>

block_4: SectionHeader "1.1 Scope" ──► Section: "1.1 Scope"
block_5: Text "The scope of..."    ──►   └── Text: "The scope of..."
```

The section content is stored as a single string. Images are embedded inline using special `<IMAGE>` tags:

```
This document outlines the data protection requirements...

| Column1 | Column2 |
|---------|---------|

<IMAGE>base64_encoded_bytes_here</IMAGE>
```

---

### Step 2: Save to PostgreSQL

#### Why PostgreSQL First?

- It's our **source of truth** — the complete, unaltered extracted content
- It stores the full section content **including images** (as `<IMAGE>` tags)
- It maintains the **hierarchical relationship** between documents and sections
- It stores **metadata** (page numbers, section type, processing status)
- Qdrant only stores text + embeddings, NOT images — so PostgreSQL is the master record

#### Database Schema Design

##### `document` table

| Type | Column | Key | Description |
|------|--------|-----|-------------|
| uuid | `id` | PK | Primary Key |
| uuid | `project_id` | FK | Which project this belongs to |
| string | `file_name` | | Original filename e.g. privacy-policy.pdf |
| string | `file_url` | | Cloud Storage URL (gs://bucket/file.pdf) |
| string | `status` | | UPLOADED / PROCESSING / EXTRACTED / EMBEDDED / FAILED |
| int | `total_pages` | | Number of pages in PDF |
| int | `total_sections` | | Number of sections extracted |
| jsonb | `marker_metadata` | | Raw metadata from Marker API |
| uuid | `created_by` | FK | User who uploaded the document |
| uuid | `updated_by` | FK | User who last modified the record |
| boolean | `is_deleted` | | Soft delete flag (default: false) |
| timestamp | `created_at` | | Auto-set on creation |
| timestamp | `updated_at` | | Auto-set on update |

**Status transitions:**
```
UPLOADED → PROCESSING → EXTRACTED → EMBEDDED
    │          │             │
    └──────────┴─────────────┴──────► FAILED (any stage can fail)
```

- `UPLOADED` — file received, record created, queue message sent
- `PROCESSING` — Lambda has picked up the message, Marker extraction in progress
- `EXTRACTED` — sections saved to PostgreSQL, embeddings not yet created
- `EMBEDDED` — embeddings created and stored in Qdrant, document is searchable
- `FAILED` — something went wrong at any stage

##### `document_section` table

| Type | Column | Key | Description |
|------|--------|-----|-------------|
| uuid | `id` | PK | Primary Key (also used as the Qdrant point ID) |
| uuid | `document_id` | FK | Which document this section belongs to |
| string | `section_heading` | | e.g. "1. Introduction" |
| text | `section_content` | | Full content: text + tables + `<IMAGE>` tags |
| int | `section_order` | | Order within document: 1, 2, 3... |
| int | `section_level` | | Heading level: 1 = H1, 2 = H2, 3 = H3 |
| uuid | `parent_section_id` | FK | Parent section for nesting (nullable) |
| int | `start_page` | | Page where section starts |
| int | `end_page` | | Page where section ends |
| text[] | `block_types` | | PostgreSQL array: `{'text','table','picture'}` |
| string | `embedding_status` | | PENDING / PROCESSING / COMPLETED / FAILED |
| uuid | `created_by` | FK | User who triggered the upload |
| boolean | `is_deleted` | | Soft delete flag (default: false) |
| timestamp | `created_at` | | Auto-set on creation |
| timestamp | `updated_at` | | Auto-set on update |

**Why no `qdrant_point_id` column?** We use the section's `id` (UUID) as the Qdrant point ID directly. They're always the same value, so storing it separately would be redundant and could get out of sync.

**Why no `updated_by` on sections?** Sections are created by an automated pipeline, not edited by users manually. If a document is re-processed, we delete the old sections and create new ones. There's no "update" flow for individual sections.

**Why `block_types` is a PostgreSQL array (`text[]`) instead of a comma-separated string?** Storing `'text,table,picture'` as a string is an anti-pattern — you can't query it efficiently (`WHERE 'table' = ANY(block_types)` is clean, `WHERE block_types LIKE '%table%'` is fragile and slow). Always use native array types when the database supports them.

##### Understanding `parent_section_id` (Section Nesting)

Sections form a tree based on heading levels. Here's an example:

```
Document: privacy-policy.pdf

Section "1. Introduction"        → section_level: 1, parent_section_id: NULL
  Section "1.1 Scope"            → section_level: 2, parent_section_id: <id of "1. Introduction">
  Section "1.2 Definitions"      → section_level: 2, parent_section_id: <id of "1. Introduction">
    Section "1.2.1 Personal Data" → section_level: 3, parent_section_id: <id of "1.2 Definitions">
Section "2. Data Collection"     → section_level: 1, parent_section_id: NULL
```

Top-level sections (H1) have `parent_section_id = NULL`. Sub-sections point to their parent. This lets you reconstruct the document's table of contents and navigate the hierarchy.

##### Table Relationship

```mermaid
erDiagram
    document ||--o{ document_section : "has many"
    document_section ||--o| document_section : "parent-child"
```

#### Why `created_by`, `is_deleted`?

- `created_by` — audit trail. You always want to know **who** created a record, especially in a multi-tenant system.
- `is_deleted` — soft delete. We never physically delete rows. Instead we set `is_deleted = true`. This preserves data integrity, allows undo, and is required for audit compliance.

#### Handling IMAGE Tags for Embeddings

We store only one content field: `section_content` (which includes `<IMAGE>` tags).

**We do NOT store a separate clean column.** Instead, we strip the `<IMAGE>` tags at runtime — right before sending the text to the embedding API. Here's why:

- **No data duplication** — storing the same text twice (with and without images) wastes storage and creates sync issues
- **Single source of truth** — one column, one version of the content
- **Stripping is cheap** — a simple regex runs in microseconds
- **It only happens during embedding creation** — which is a background job anyway, not a user-facing request

```python
import re

def strip_image_tags(content: str) -> str:
    """Remove <IMAGE>base64...</IMAGE> tags before sending to embedding API."""
    return re.sub(r'<IMAGE>.*?</IMAGE>', '', content, flags=re.DOTALL).strip()
```

#### Example SQL Insert

```sql
-- Insert the document record
INSERT INTO document (id, project_id, file_name, file_url, status, total_pages, created_by)
VALUES (
  'doc-uuid-001',
  'project-uuid-001',
  'privacy-policy.pdf',
  'gs://bucket/privacy-policy.pdf',
  'PROCESSING',
  42,
  'user-uuid-001'
);

-- Insert a section (block_types is a PostgreSQL array)
INSERT INTO document_section (
  id, document_id, section_heading, section_content,
  section_order, section_level, parent_section_id,
  start_page, end_page, block_types, embedding_status, created_by
)
VALUES (
  'sec-uuid-001',
  'doc-uuid-001',
  '1. Introduction',
  'This document outlines...\n\n| Col1 | Col2 |\n\n<IMAGE>base64data</IMAGE>',
  1,
  1,
  NULL,  -- top-level section, no parent
  1,
  3,
  ARRAY['text', 'table', 'picture'],
  'PENDING',
  'user-uuid-001'
);
```

---

### Step 3: Create Embeddings via OpenAI API

#### What Are Embeddings?

Embeddings convert text into a list of numbers (a **vector**) that captures the **meaning** of the text. Similar texts produce similar vectors.

**Example:**

| Input Text | Output Vector | Notes |
|------------|---------------|-------|
| "Data protection policy" | [0.023, -0.541, 0.892, ..., 0.134] | 1536 numbers |
| "Privacy compliance rules" | [0.019, -0.538, 0.887, ..., 0.129] | Very similar to above (close in vector space) |
| "Recipe for chocolate cake" | [-0.891, 0.234, -0.012, ..., 0.765] | Very different (far apart in vector space) |

Even though "data protection policy" and "privacy compliance rules" use completely different words, their vectors are almost identical because the **meaning** is similar. This is what makes semantic search possible.

#### Embedding Model ≠ LLM (Important Distinction!)

| | Embedding Model | LLM (Large Language Model) |
|---|---|---|
| **What it does** | Takes text IN, gives a fixed-size number array OUT | Takes text IN, gives text OUT |
| **Output** | A vector: `[0.023, -0.541, ...]` (always exactly 1536 numbers) | Natural language: "The policy states that..." |
| **Purpose** | Representing meaning as numbers for search/comparison | Generating human-readable responses |
| **Analogy** | A fingerprint scanner — converts identity into a unique code | A human writer — reads and writes back |
| **Example** | `text-embedding-3-small` | `gpt-4o`, `gpt-4.1-nano` |
| **Cost** | Very cheap ($0.02 per 1M tokens) | Expensive ($0.15–$15 per 1M tokens) |
| **Can it chat?** | No. It only produces numbers. | Yes. That's its job. |

**We use the embedding model to SEARCH, and the LLM to ANSWER.** The embedding model finds the relevant sections, then the LLM reads those sections and generates a human answer.

#### What Does "Dimensions" Mean?

When we say `text-embedding-3-small` produces **1536-dimensional** vectors, it means:

- Every piece of text is converted into a list of **exactly 1536 numbers**
- Each number represents some learned aspect of the text's meaning
- Think of it like GPS coordinates, but instead of 2 dimensions (latitude, longitude), you have 1536 dimensions to pinpoint the exact "location" of a text's meaning in a mathematical space
- More dimensions = more precision = can distinguish between more subtle differences in meaning
- `text-embedding-3-small` uses 1536 dimensions, `text-embedding-3-large` uses 3072

#### Which Model?

**`text-embedding-3-small`** from OpenAI

| Property | Value |
|----------|-------|
| Model | `text-embedding-3-small` |
| Dimensions | 1536 |
| Max Input | 8191 tokens (~6000 words) |
| Cost | $0.02 per 1M tokens |
| Speed | Fast, suitable for batch processing |

#### Handling Oversized Sections

The embedding model accepts a maximum of **8191 tokens** (~6000 words) per input. Most document sections are well under this limit. But some PDFs have very long sections (e.g., a single "Terms and Conditions" section spanning 20 pages).

**What we do when a section exceeds the token limit:**

```python
import tiktoken

MAX_TOKENS = 8000  # leave buffer below 8191

encoder = tiktoken.encoding_for_model("text-embedding-3-small")

def chunk_if_needed(text: str) -> list[str]:
    """Split oversized text into chunks that fit the token limit."""
    tokens = encoder.encode(text)
    if len(tokens) <= MAX_TOKENS:
        return [text]  # fits in one embedding, no splitting needed

    # Split into chunks of MAX_TOKENS with 200-token overlap
    chunks = []
    for i in range(0, len(tokens), MAX_TOKENS - 200):
        chunk_tokens = tokens[i:i + MAX_TOKENS]
        chunks.append(encoder.decode(chunk_tokens))
    return chunks
```

Each chunk gets its own embedding and its own Qdrant point, but they all share the same `section_id` reference back to PostgreSQL. When searching, if any chunk matches, we fetch the full section from PostgreSQL.

#### Batch Embedding with Error Handling

```python
import re
import openai
import time

client = openai.OpenAI(api_key="your-key")

def strip_image_tags(content: str) -> str:
    return re.sub(r'<IMAGE>.*?</IMAGE>', '', content, flags=re.DOTALL).strip()

def create_embeddings_batch(sections: list, max_retries: int = 3) -> list:
    """Create embeddings for a batch of sections with retry logic."""
    texts = [strip_image_tags(s.section_content) for s in sections]

    for attempt in range(max_retries):
        try:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=texts
            )
            return [data.embedding for data in response.data]

        except openai.RateLimitError:
            wait_time = 2 ** attempt  # exponential backoff: 1s, 2s, 4s
            print(f"Rate limited. Retrying in {wait_time}s...")
            time.sleep(wait_time)

        except openai.APIError as e:
            print(f"OpenAI API error: {e}")
            if attempt == max_retries - 1:
                raise  # exhausted retries, propagate error
            time.sleep(1)

    raise Exception("Failed to create embeddings after max retries")
```

#### Contextual Retrieval: Context Augmentation Before Embedding

In September 2024, Anthropic published a technique called **Contextual Retrieval** that significantly improves search quality. The problem it solves:

A section containing "The company's revenue grew by 3% over the previous quarter" is meaningless in isolation — which company? which quarter? The embedding captures the generic concept of "revenue growth" but misses the specific context.

**The fix:** Before embedding, use a cheap LLM to prepend a short context summary that situates the section within the document.

**Before contextual augmentation:**
```
"The company's revenue grew by 3% over the previous quarter."
```

**After contextual augmentation:**
```
"This section is from ACME Corp's Q2 2023 SEC filing, discussing quarterly financial performance.
The company's revenue grew by 3% over the previous quarter."
```

Now the embedding captures "ACME Corp Q2 2023 revenue growth" — much more specific and searchable.

**How we implement it:**

```python
import openai

context_client = openai.OpenAI(api_key="your-key")

def augment_with_context(section_content: str, document_text: str) -> str:
    """Prepend contextual summary to a section before embedding."""
    response = context_client.chat.completions.create(
        model="gpt-4.1-nano",  # cheap, fast model for context generation
        messages=[{
            "role": "user",
            "content": f"""<document>
{document_text[:6000]}
</document>
Here is the section we want to situate within the document:
<section>
{section_content[:2000]}
</section>
Give a short succinct context (2-3 sentences) to situate this section
within the overall document for improving search retrieval.
Answer only with the context, nothing else."""
        }],
        max_tokens=150
    )
    context = response.choices[0].message.content.strip()
    return f"{context}\n\n{section_content}"
```

**The pipeline becomes:** Extract → Save to PostgreSQL → **Augment with context** → Strip IMAGE tags → Embed → Store in Qdrant.

The augmented text is what gets embedded and stored in Qdrant's payload. The original un-augmented content stays in PostgreSQL as the source of truth.

**Results from Anthropic's testing:**

| Technique | Retrieval failure reduction |
|-----------|---------------------------|
| Contextual Embeddings alone | 35% |
| Contextual Embeddings + Contextual BM25 | 49% |
| Contextual Embeddings + BM25 + Reranking | 67% |

**Cost:** ~$1.02 per million document tokens (one-time cost during ingestion using a cheap model like gpt-4.1-nano or Claude Haiku). This is a one-time ingestion cost, not a per-search cost.

---

### Step 4: Store in Qdrant for Search

#### What is Qdrant?

Qdrant is a **vector database** — it's optimized for storing and searching embeddings. Think of it as a database where instead of searching by exact text match, you search by **meaning similarity**.

#### Why One Collection Per Project?

The code creates a separate Qdrant collection for each project: `project_{project_id}_sections`.

**Why not a single collection for all projects?**

| Approach | Pros | Cons |
|----------|------|------|
| One collection per project | Tenant isolation (no data leaks), easy to delete a project's data, better performance (smaller index per search) | More collections to manage |
| Single collection with project_id filter | Simpler management | Risk of cross-tenant data leaks if filter is missing, slower search on large datasets, harder to delete all data for one project |

For a multi-tenant compliance system handling sensitive documents, **tenant isolation wins.** One collection per project is the correct choice.

#### Qdrant Collection Schema

Each section becomes a **point** in Qdrant with a vector and a payload:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Same as `document_section.id` from PostgreSQL (UUID) |
| `vector` | float[1536] | The embedding from OpenAI |
| `payload.section_id` | string | Links back to PostgreSQL |
| `payload.document_id` | string | Which document |
| `payload.section_heading` | string | e.g. "1. Introduction" |
| `payload.section_content_clean` | string | Text WITHOUT image tags (for BM25 search) |
| `payload.section_order` | int | Order in document |
| `payload.section_level` | int | Heading level |
| `payload.start_page` | int | Page number |
| `payload.file_name` | string | Source file name |

#### Collection Configuration with Error Handling

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance,
    TextIndexParams, TokenizerType
)

client = QdrantClient(url="http://qdrant-host:6333")

def create_collection_if_not_exists(project_id: str):
    """Create Qdrant collection for a project. Skip if it already exists."""
    collection_name = f"project_{project_id}_sections"

    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        return  # already exists, skip

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=1536,
            distance=Distance.COSINE
        ),
    )

    # Enable BM25 full-text index on content field
    client.create_payload_index(
        collection_name=collection_name,
        field_name="section_content_clean",
        field_schema=TextIndexParams(
            type="text",
            tokenizer=TokenizerType.WORD,
            lowercase=True,
        )
    )
```

#### Upserting Points to Qdrant

```python
from qdrant_client.models import PointStruct

def upsert_sections_to_qdrant(project_id: str, sections: list, embeddings: list):
    """Upsert section embeddings to Qdrant. Idempotent — safe to re-run."""
    collection_name = f"project_{project_id}_sections"

    points = [
        PointStruct(
            id=str(section.id),  # section UUID = Qdrant point ID
            vector=embedding,
            payload={
                "section_id": str(section.id),
                "document_id": str(section.document_id),
                "section_heading": section.section_heading,
                "section_content_clean": strip_image_tags(section.section_content),
                "section_order": section.section_order,
                "section_level": section.section_level,
                "start_page": section.start_page,
                "file_name": section.document.file_name,
            }
        )
        for section, embedding in zip(sections, embeddings)
    ]

    # Qdrant upsert is idempotent — if a point with the same ID exists,
    # it is overwritten. This means re-processing is safe.
    client.upsert(
        collection_name=collection_name,
        points=points
    )
```

---

### Step 5: Background Processing (Queue + Lambda)

#### Why Background Processing?

PDF extraction and embedding creation are **long-running operations**:

| Operation | Time per Document |
|-----------|------------------|
| Marker API extraction | 30 seconds – 5 minutes |
| Post-processing + DB save | 2 – 10 seconds |
| OpenAI embedding (all sections) | 5 – 30 seconds |
| Qdrant upsert | 1 – 5 seconds |
| **Total** | **~1 – 6 minutes per document** |

You **cannot** make the user wait 6 minutes after uploading a PDF. So we process in the background using a **message queue**.

#### Why Queue + Lambda?

| Approach | Problem |
|----------|---------|
| Process in the API request | User waits 6 minutes, HTTP timeout risk |
| Background thread in API | If API server restarts, processing is lost |
| Cron job | Not real-time, introduces delay |
| **Queue + Lambda** | **Decoupled, auto-scales, retries on failure, no timeout limits** |

#### AWS vs GCP Mapping

Our application uses GCP, but since Ravi works with AWS, here is the mapping:

| Concept | AWS | GCP (what we use) |
|---------|-----|-------------------|
| Message Queue | **SQS** (Simple Queue Service) | **Pub/Sub** |
| Serverless Compute | **Lambda** | **Cloud Functions** |
| Dead Letter Queue | **SQS DLQ** | **Pub/Sub DLQ Topic** |
| File Storage | **S3** | **Cloud Storage (gs://)** |

The architecture is identical — only the service names change. If you've used SQS + Lambda, you already understand Pub/Sub + Cloud Functions.

#### Ingestion Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI
    participant DB as PostgreSQL
    participant Queue as SQS / Pub-Sub
    participant Lambda as Lambda / Cloud Fn
    participant Marker as Marker API
    participant OAI as OpenAI Embed API
    participant Qdrant as Qdrant

    User->>API: Upload PDF
    API->>DB: Create doc record, status UPLOADED
    API->>Queue: Publish message
    API-->>User: 202 Accepted

    Note over Queue,Lambda: Async processing begins

    Queue->>Lambda: Triggered by message
    Lambda->>DB: Set status PROCESSING

    rect rgb(230, 240, 255)
        Note over Lambda: Phase 1 — Extraction
        Lambda->>Lambda: Check idempotency
        Lambda->>Marker: Send PDF
        Marker-->>Lambda: Return JSON blocks
        Lambda->>Lambda: Build section hierarchy
        Lambda->>DB: Save sections
        Lambda->>DB: Status EXTRACTED
    end

    rect rgb(240, 230, 255)
        Note over Lambda: Phase 2 — Embedding
        Lambda->>DB: Read all sections
        Lambda->>Lambda: Strip IMAGE tags
        Lambda->>OAI: Batch embed text
        OAI-->>Lambda: 1536-dim vectors
    end

    rect rgb(255, 245, 230)
        Note over Lambda: Phase 3 — Storage
        Lambda->>Qdrant: Upsert points
        Lambda->>DB: Status EMBEDDED
    end

    Lambda->>Queue: ACK message
```

#### Idempotency: What If the Same Message Is Processed Twice?

Queues can re-deliver messages (network issues, timeout before ACK, etc.). Our pipeline must be **idempotent** — processing the same message twice should produce the same result, not duplicate data.

**How we ensure idempotency:**

```python
def process_document(document_id: str):
    """Main pipeline entry point. Idempotent — safe to call multiple times."""

    doc = db.get_document(document_id)

    # Guard: skip if already fully processed
    if doc.status == "EMBEDDED":
        print(f"Document {document_id} already embedded. Skipping.")
        return

    # Guard: if sections already exist, delete them before re-extracting
    # This prevents duplicate sections from re-delivery
    if doc.status in ("EXTRACTED", "PROCESSING"):
        old_section_ids = db.get_section_ids_for_document(document_id)
        db.delete_sections_for_document(document_id)
        # Clean up orphan Qdrant points (including chunk points from oversized sections)
        # Chunks use IDs like "sec-uuid-001_chunk_0", "sec-uuid-001_chunk_1"
        # so we delete by section_id filter, not just point ID
        cleanup_qdrant_points(doc.project_id, old_section_ids)

    doc.status = "PROCESSING"
    db.save(doc)

    # Phase 1: Extract
    blocks = marker_api.extract(doc.file_url)
    sections = post_process_blocks(blocks)
    db.save_sections(sections)
    doc.status = "EXTRACTED"
    db.save(doc)

    # Phase 2: Embed
    embeddings = create_embeddings_batch(sections)

    # Phase 3: Store (Qdrant upsert is naturally idempotent — same ID = overwrite)
    upsert_sections_to_qdrant(doc.project_id, sections, embeddings)
    doc.status = "EMBEDDED"
    db.save(doc)
```

#### Queue Message Format

```json
{
  "action": "process_document",
  "document_id": "doc-uuid-001",
  "project_id": "project-uuid-001",
  "file_url": "gs://bucket/privacy-policy.pdf",
  "environment": "stage",
  "timestamp": "2026-05-18T10:30:00Z"
}
```

#### Failure Handling

```mermaid
flowchart TD
    MSG["Queue Message"] --> LAMBDA["Lambda"]
    LAMBDA --> SUCCESS{"Success?"}
    SUCCESS -->|Yes| ACK["ACK + Done"]
    SUCCESS -->|No| RETRY{"Retries left?"}
    RETRY -->|Yes| NACK["NACK + Retry"]
    RETRY -->|No| DLQ["Dead Letter Queue"]
    NACK --> LAMBDA
```

When a message hits the Dead Letter Queue: the document's status is set to FAILED, and the team is alerted (via CloudWatch/Stackdriver alert) to investigate manually.

---

## Part B: Search & Retrieval

Everything above happens **once per upload**. Everything below happens **on every user search query**.

---

### What is Hybrid Search?

Hybrid search combines two search methods and merges their results:

| Method | How It Works | Finds | Misses |
|--------|-------------|-------|--------|
| **BM25 (Keyword)** | Looks for exact/partial word matches | "data retention period" when searching "data retention" | "how long we store information" (different words, same meaning) |
| **Vector (Semantic)** | Compares meaning using embeddings | "how long we store information" when searching "data retention" | Exact policy numbers like "Section 4.2.1" or "GDPR Article 17" |
| **Hybrid (Both)** | Runs both, merges with Reciprocal Rank Fusion | Everything — semantic understanding + keyword precision | Very little |

### Why Cohere Rerank After RRF?

RRF is a simple mathematical formula — it merges two ranked lists by combining their positions. It's fast but it doesn't actually read the content to judge relevance.

Cohere Rerank is a **cross-encoder** — it takes the user's query and each candidate section, reads them together, and scores how relevant that section truly is to the query. It's slower but much more accurate.

| Stage | What It Does | Speed | Accuracy | Cost |
|-------|-------------|-------|----------|------|
| BM25 | Keyword matching | Fast | Low | Free (Qdrant) |
| Vector | Meaning similarity | Fast | Medium | Free (Qdrant) |
| RRF | Merge both ranked lists | Instant | Medium | Free (Qdrant) |
| **Cohere Rerank** | **Deep relevance scoring** | **~200ms** | **High** | **$2 per 1M tokens** |

Rerank pricing is **token-based**, not per-search. The total tokens = query tokens + all document tokens combined. A typical search reranking 20 sections of ~300 tokens each = ~6,000 tokens per search. At $2/1M tokens, that's roughly **$0.012 per search** — extremely cheap. Even at 10,000 searches/month, you'd pay ~$0.12/month for reranking.

> **Note:** Cohere also offers a free trial tier with 1,000 API calls/month for non-production use. No credit card required. Enough for development and testing.

The pattern is: **cast a wide net first (BM25 + Vector → 20 results each), merge (RRF → top 20), then precision-rank (Cohere Rerank → top 5).**

```mermaid
flowchart TD
    Q["User Query"]
    Q --> BM25["BM25 Keyword"]
    Q --> VEC["Vector Semantic"]
    BM25 --> R1["Exact word matches"]
    VEC --> R2["Meaning matches"]
    R1 --> FUSE["Rank Fusion RRF"]
    R2 --> FUSE
    FUSE --> RERANK["Cohere Rerank"]
    RERANK --> FINAL["Final Results"]
```

### Search Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI
    participant Qdrant as Qdrant
    participant Cohere as Cohere Rerank
    participant DB as PostgreSQL

    User->>API: Search query
    API->>Qdrant: Hybrid search BM25 + vector + RRF
    Qdrant-->>API: Top 20 merged results
    API->>Cohere: Rerank top 20 by relevance
    Cohere-->>API: Top 5 precision-ranked
    API->>DB: Fetch full content with images
    DB-->>API: Complete section data
    API-->>User: Return rich results
```

### Search Code with Error Handling

```python
import cohere
from qdrant_client.models import Prefetch, Query, FusionQuery

co = cohere.Client(api_key="your-cohere-key")

def search_documents(project_id: str, query: str, top_n: int = 5) -> list:
    """Hybrid search with Cohere reranking."""

    # Step 1: Embed the query
    query_response = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    query_embedding = query_response.data[0].embedding

    # Step 2: Hybrid search in Qdrant (BM25 + vector + RRF)
    collection_name = f"project_{project_id}_sections"
    results = qdrant_client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(
                query=Query(text=query),  # BM25
                using="section_content_clean",
                limit=20
            ),
            Prefetch(
                query=query_embedding,  # Vector
                limit=20
            ),
        ],
        query=FusionQuery(fusion="rrf"),
        limit=20
    )

    if not results.points:
        return []

    # Step 3: Cohere Rerank for precision
    try:
        rerank_response = co.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=[p.payload["section_content_clean"] for p in results.points],
            top_n=top_n
        )
        ranked_points = [results.points[r.index] for r in rerank_response.results]
    except Exception as e:
        print(f"Cohere rerank failed: {e}. Falling back to RRF order.")
        ranked_points = results.points[:top_n]  # graceful degradation

    # Step 4: Fetch full content from PostgreSQL (with images)
    section_ids = [p.payload["section_id"] for p in ranked_points]
    full_sections = db.get_sections_by_ids(section_ids)

    return full_sections
```

Note the **graceful degradation** — if Cohere is down, we fall back to the RRF-ranked results instead of failing the entire search. The user still gets results, just with slightly less precise ranking.

### Step 3: LLM Answer Generation (The Final RAG Step)

Search retrieval gives us the top 5 most relevant sections. But the user asked a **question** — they want an **answer**, not a list of document excerpts. This is where the LLM comes in.

The LLM (gpt-4.1-nano or similar) reads the retrieved sections and generates a natural language answer grounded in the document content.

```mermaid
flowchart TD
    Q["User: What are the data retention policies?"]
    Q --> SEARCH["Hybrid Search + Rerank"]
    SEARCH --> SECTIONS["Top 5 relevant sections"]
    SECTIONS --> LLM["LLM reads sections + query"]
    LLM --> ANSWER["Answer with citations"]
```

```python
def generate_answer(query: str, sections: list) -> str:
    """Generate a grounded answer from retrieved sections using the LLM."""

    # Build context from retrieved sections
    context_parts = []
    for i, section in enumerate(sections):
        context_parts.append(
            f"[Source {i+1}: {section.section_heading}, "
            f"Page {section.start_page}]\n{section.section_content}"
        )
    context = "\n\n---\n\n".join(context_parts)

    response = openai_client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a compliance analyst. Answer the user's question "
                    "based ONLY on the provided document sections. "
                    "Cite your sources using [Source N] format. "
                    "If the answer is not in the sections, say so."
                )
            },
            {
                "role": "user",
                "content": f"## Document Sections:\n\n{context}\n\n"
                           f"## Question:\n{query}"
            }
        ],
        max_tokens=1000,
        temperature=0.1  # low temperature for factual, grounded answers
    )

    return response.choices[0].message.content
```

**The complete search flow is now:**

| Step | What Happens | Component |
|------|-------------|-----------|
| 1 | User asks a question | Frontend |
| 2 | Embed the query | OpenAI Embedding API |
| 3 | Hybrid search (BM25 + vector + RRF) | Qdrant |
| 4 | Precision rerank | Cohere Rerank |
| 5 | Fetch full section content | PostgreSQL |
| 6 | **Generate grounded answer with citations** | **LLM (gpt-4.1-nano)** |
| 7 | Return answer + source citations to user | Frontend |

Without step 6, you'd just show raw document sections to the user. With step 6, you give them a synthesized, cited answer — that's the difference between a search engine and a RAG-powered assistant.

---

## How PostgreSQL and Qdrant Relate to Each Other

### What Lives Where?

| Data | PostgreSQL | Qdrant |
|------|-----------|--------|
| Full content WITH images | Yes | No |
| Document metadata (file_name, status, pages) | Yes | No |
| Processing status and audit trail | Yes | No |
| File URLs | Yes | No |
| Hierarchical parent-child relationships | Yes | No |
| Embedding vectors (1536 floats) | No | Yes |
| BM25 full-text index | No | Yes |
| Fast similarity search | No | Yes |
| section_id | Yes | Yes (links both DBs) |
| section_heading | Yes | Yes (duplicated for search payload) |
| Clean text content (no images) | Derived at runtime | Yes (stored in payload) |
| Page numbers | Yes | Yes (duplicated for search payload) |

### How They Link

```mermaid
flowchart TD
    subgraph PG["PostgreSQL"]
        DOC["document"]
        SEC["document_section"]
        DOC --> SEC
    end

    subgraph QD["Qdrant"]
        COL["sections collection"]
    end

    SEC -- "section_id" --> COL
    COL -. "section_id" .-> SEC
```

### The Golden Rule

> **PostgreSQL is the source of truth. Qdrant is the search index.**
>
> If Qdrant data is lost, we can always re-generate embeddings from PostgreSQL and rebuild.
> If PostgreSQL data is lost, we cannot reconstruct the original content from Qdrant.

---

## Complete End-to-End Flow Summary

**Ingestion (once per upload):**

| Step | What Happens |
|------|-------------|
| 1 | User uploads PDF via frontend |
| 2 | FastAPI creates document record in PostgreSQL, status: UPLOADED |
| 3 | FastAPI publishes message to queue (Pub-Sub / SQS) |
| 4 | Lambda/Cloud Function triggered, sets status: PROCESSING |
| 5 | Lambda checks idempotency (skip if already EMBEDDED) |
| 6 | Lambda sends PDF to Marker Datalab API |
| 7 | Marker returns structured JSON blocks |
| 8 | Lambda post-processes blocks into hierarchical sections |
| 9 | Lambda saves sections to PostgreSQL, status: EXTRACTED |
| 10 | Lambda strips IMAGE tags from section content |
| 11 | Lambda augments each section with contextual summary (cheap LLM call) |
| 12 | Lambda chunks oversized sections if > 8000 tokens |
| 13 | Lambda batch-sends augmented text to OpenAI embedding API |
| 14 | OpenAI returns 1536-dimensional vectors for each section |
| 14 | Lambda upserts vectors + payloads to Qdrant |
| 15 | Lambda updates PostgreSQL, status: EMBEDDED |

**Search (on every query):**

| Step | What Happens |
|------|-------------|
| 17 | User submits search query |
| 18 | FastAPI embeds the query via OpenAI |
| 19 | Qdrant runs BM25 + vector search, merges via RRF (top 20) |
| 20 | Cohere Rerank re-scores top 20, returns top 5 |
| 21 | FastAPI fetches full content (with images) from PostgreSQL |
| 22 | LLM generates a grounded answer with source citations |
| 23 | Answer + citations returned to user |

---

## Quick Reference Card

| Component | Purpose | Technology | Cost |
|-----------|---------|------------|------|
| PDF Extractor | Extract text, tables, images | Marker Datalab API | Per-page pricing |
| Primary Database | Source of truth, full content | PostgreSQL | Infra cost |
| Context Augmentation | Enrich sections before embedding | LLM (gpt-4.1-nano) | ~$1.02 / 1M doc tokens (one-time) |
| Embedding Model | Convert text → vectors (NOT an LLM) | OpenAI text-embedding-3-small | $0.02 / 1M tokens |
| Vector Database | Semantic + keyword search | Qdrant | Infra cost |
| Reranker | Precision re-ranking of results | Cohere Rerank v3 | $2 / 1M tokens (~$0.012 per search) |
| Answer Generator | Generate grounded answers with citations | LLM (gpt-4.1-nano) | ~$0.01–0.05 per answer |
| Observability | Tracing, monitoring, cost tracking | Langfuse (free tier or self-hosted) | Free / infra cost |
| Message Queue | Async background processing | GCP Pub-Sub (or AWS SQS) | Negligible |
| Compute | Run the pipeline | GCP Cloud Functions (or AWS Lambda) | Pay per invocation |

---

## Observability: Tracing with Langfuse

A production RAG pipeline calls multiple external APIs (Marker, OpenAI Embedding, Qdrant, Cohere, LLM). When something breaks or slows down, you need to know **exactly which step failed and why**. This is observability.

### Why Langfuse?

| | LangSmith | Langfuse |
|---|---|---|
| Free tier | 5,000 traces/month | 50,000 units/month (10x more) |
| Credit card required | No | No |
| Per-seat pricing | Yes ($39/seat on paid) | No (unlimited users on all paid tiers) |
| Self-host option | Enterprise only | MIT-licensed, free, unlimited |
| Framework dependency | Best with LangChain/LangGraph | Framework-agnostic (works with FastAPI) |

Our stack uses FastAPI + OpenAI + Qdrant + Cohere — not LangChain. Langfuse's framework-agnostic approach fits perfectly. If we ever outgrow the free cloud tier (50K units/month), we can self-host on GCP for unlimited tracing at zero license cost.

### What We Trace

**Ingestion pipeline traces:**
- Marker API call: latency, success/failure, pages extracted
- Post-processing: sections created, hierarchy depth
- OpenAI Embedding: tokens consumed, cost, latency, batch size
- Contextual augmentation LLM calls: tokens, cost per section
- Qdrant upsert: points created, latency

**Search pipeline traces:**
- Query embedding: latency, tokens
- Qdrant hybrid search: latency, results count
- Cohere Rerank: latency, cost, score distribution
- LLM answer generation: tokens in/out, cost, latency, model used
- Total end-to-end latency per search

### Integration Example

```python
from langfuse import Langfuse
from langfuse.decorators import observe

langfuse = Langfuse(
    public_key="your-public-key",
    secret_key="your-secret-key",
    host="https://cloud.langfuse.com"  # or your self-hosted URL
)

@observe()  # automatically traces this function
def search_documents(project_id: str, query: str, top_n: int = 5) -> dict:

    # Each sub-step is automatically captured as a span
    query_embedding = embed_query(query)        # traced: latency, tokens
    results = hybrid_search(query_embedding)     # traced: latency, results
    ranked = rerank_results(query, results)      # traced: latency, cost
    sections = fetch_from_db(ranked)             # traced: latency
    answer = generate_answer(query, sections)    # traced: tokens, cost

    return {"answer": answer, "sources": sections}
```

In the Langfuse dashboard, each search becomes a single **trace** with nested **spans** for each sub-step. You can see exactly where time is spent, what each API call cost, and where failures occurred.

### What to Monitor

| Metric | Alert If | Why |
|--------|----------|-----|
| Search P95 latency | > 3 seconds | User experience degrades |
| Embedding cost per day | > $5 | Unexpected usage spike |
| Cohere Rerank failures | > 5% | Reranker service degradation |
| LLM answer cost per query | > $0.05 | Model or prompt inefficiency |
| Marker extraction failures | > 2 per hour | PDF processing issues |

---

## FAQ for Ravi

**Q: Why don't we store images in Qdrant?**
A: Qdrant is a search engine for text and vectors. Images are binary data that don't help with text search. We keep them in PostgreSQL and retrieve them when displaying results to the user.

**Q: Why two databases (PostgreSQL + Qdrant)?**
A: PostgreSQL is great for structured data and relationships but terrible at semantic search. Qdrant is great at vector similarity search but terrible at storing complex relationships. We use each for what it's best at.

**Q: What happens if the Lambda crashes mid-processing?**
A: The queue re-delivers the message automatically. Our pipeline is idempotent — it checks the document status before processing and cleans up partial data before re-running. After 3 failures, the message goes to the Dead Letter Queue and the team is alerted.

**Q: Why not just use chunks instead of sections?**
A: Marker gives us document-aware sections (respecting headings, paragraphs, tables). Naive chunking (splitting every 500 words) breaks tables mid-row and splits paragraphs mid-sentence. Section-based splitting preserves semantic boundaries.

**Q: Can we rebuild Qdrant from PostgreSQL?**
A: Yes! Run a migration script that reads all sections from PostgreSQL, strips IMAGE tags, generates fresh embeddings via OpenAI, and upserts to Qdrant. This is why PostgreSQL is the source of truth.

**Q: Why `text-embedding-3-small` and not `text-embedding-3-large`?**
A: Small is cheaper ($0.02 vs $0.13 per 1M tokens), faster, and the quality difference is marginal for our document search use case. We can always migrate to large later if search quality needs improvement.

**Q: Is the embedding model the same as GPT-4?**
A: No! The embedding model (`text-embedding-3-small`) only converts text into numbers. It cannot chat, answer questions, or generate text. GPT-4 is an LLM that generates text responses. We use the embedding model for searching and the LLM for answering.

**Q: Why no separate `section_content_clean` column?**
A: Storing the same text twice (with and without images) wastes storage and creates sync issues. We strip the `<IMAGE>` tags at runtime using a simple regex before sending to the embedding API. It runs in microseconds and keeps the database clean with a single source of truth.

**Q: What if a section is too long for the embedding model?**
A: The embedding model accepts max 8191 tokens (~6000 words). If a section exceeds this, we split it into overlapping chunks. Each chunk gets its own embedding and Qdrant point, but they all share the same `section_id` back to PostgreSQL. When any chunk matches a search, we fetch the full section.

**Q: What if Cohere Rerank is down during a search?**
A: We fall back gracefully to the RRF-ranked results. The user still gets results — just with slightly less precise ranking. Never let a reranker outage break the entire search flow.

**Q: Why one Qdrant collection per project instead of one big collection?**
A: Tenant isolation. In a multi-tenant compliance system, one customer's documents must never leak into another customer's search results. Separate collections make this impossible by design. It also makes it easy to delete all data for a project — just drop the collection.

**Q: What is contextual retrieval and why do we need it?**
A: Anthropic's 2024 technique. Before embedding a section, we use a cheap LLM to prepend a short context summary (e.g., "This section is from ACME Corp's privacy policy, discussing data retention"). This enriches the embedding so it captures not just the section's content but its context within the document. Reduces retrieval failures by 35–67% depending on the full pipeline.

**Q: Doesn't contextual augmentation add cost and latency to ingestion?**
A: Yes, but it's a one-time cost per document (~$1.02 per million document tokens using a cheap model). Ingestion happens in the background, so the added latency doesn't affect users. The search quality improvement far outweighs the small ingestion cost.

**Q: Why do we need an LLM to generate answers? Can't we just show the retrieved sections?**
A: You could, but the user experience is much worse. Showing raw document sections forces the user to read 5 excerpts and synthesize the answer themselves. The LLM reads the sections and produces a concise, cited answer — that's the difference between a search engine and a RAG assistant.

**Q: Why Langfuse for observability instead of LangSmith?**
A: Our stack uses FastAPI, not LangChain. LangSmith's main advantage is deep LangChain integration, which we don't use. Langfuse is framework-agnostic, gives 10x more free traces (50K vs 5K), has no per-seat pricing, and can be self-hosted for free under MIT license. For our use case, Langfuse is the clear choice.
