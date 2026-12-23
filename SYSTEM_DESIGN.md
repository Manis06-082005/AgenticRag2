# AgenticRAG System Design

## 1. Purpose

AgenticRAG is a document-grounded question-answering system. It:

- Loads PDF, TXT, Markdown, CSV, and DOCX documents.
- Splits documents into overlapping chunks.
- Stores dense embeddings and sparse BM25 vectors in Pinecone.
- Retrieves and reranks relevant evidence.
- Generates answers with source citations through Groq.
- Can retry retrieval and fall back to Tavily web search through a LangGraph workflow.

The primary implementation entry point is [main.py](main.py). The LangGraph agent is implemented in [src/AgenticRag/agent/](src/AgenticRag/agent/) but is not currently invoked by the CLI.

## 2. Goals and Constraints

### Goals

- Produce answers grounded in the user's document corpus.
- Keep document ingestion and retrieval separate from answer generation.
- Rebuild the search corpus atomically from the user's perspective.
- Support both local-document answers and optional web-search fallback.
- Return source references with answers.
- Avoid answering from context that is insufficient or unreliable.

### Constraints

- Pinecone is the external vector store.
- Dense retrieval uses Hugging Face sentence embeddings.
- Sparse retrieval uses Pinecone BM25Encoder vectors.
- Generation and agent routing use Groq-hosted models.
- Web fallback requires Tavily.
- Configuration is centralized in [config/config.yaml](config/config.yaml).
- API credentials are loaded from the local `.env` file.

## 3. High-Level Architecture

```mermaid
flowchart LR
    U[User / CLI] --> C[main.py]

    subgraph Ingestion
        C --> FC[Fingerprint Check]
        FC --> DI[Document Loader]
        DI --> DT[Chunk Transformation]
        DT --> BM25[BM25 Encoder]
        DT --> DE[Dense Embeddings]
        BM25 --> UF[Upload Fusion]
        DE --> UF
        UF --> NS[Versioned Pinecone Namespace]
        UF --> MF[Corpus Manifest]
    end

    subgraph Question Answering
        C --> R[Hybrid Retriever]
        MF --> R
        NS --> R
        R --> RR[Cross-Encoder Reranker]
        RR --> G[Groq Generator]
        G --> A[Answer with Citations]
        A --> U
    end

    subgraph Agent Workflow
        LG[LangGraph Agent] --> RT[Route Question]
        RT --> RV[Retrieve]
        RV --> CK[Check Context]
        CK -->|Insufficient| RW[Rewrite Query]
        RW --> RV
        CK -->|Retry Exhausted| TW[Tavily Web Search]
        TW --> WG[Grade Web Context]
        WG --> GEN[Generate Answer]
    end
```

## 4. Core Components

| Component | Responsibility |
|---|---|
| `main.py` | CLI orchestration, ingestion mode, and direct RAG question mode |
| `DataIngestion` | Discovers supported files and loads document objects |
| `DataTransformation` | Splits documents into overlapping chunks |
| `Retriever` | Builds and executes hybrid dense/sparse Pinecone queries |
| `Reranker` | Reorders retrieved chunks with a cross-encoder |
| `Generator` | Builds grounded prompts and streams Groq-generated answers |
| `AgentNodes` | Implements LangGraph retrieval, grading, rewriting, web search, and generation nodes |
| `route_question` | Selects normal conversation or RAG retrieval |
| `route_after_context_check` | Generates an answer, rewrites the query, or uses web search |
| `active_corpus.json` | Atomically identifies the namespace and BM25 encoder for the active corpus |

## 5. Data and Storage Design

### Source data

Source files are stored in `data/raw/`.

Supported extensions:

- `.pdf`
- `.txt`
- `.md`
- `.csv`
- `.docx`

### Chunk format

Each chunk is converted into a LangChain `Document` containing:

- `page_content`: the chunk text
- `metadata`: source file information and loader-specific metadata

### Vector records

Every uploaded vector contains:

| Field | Purpose |
|---|---|
| `id` | Deterministic SHA-256 identity based on source, position, and text |
| `values` | Normalized dense embedding |
| `sparse_values` | BM25 keyword indices and values |
| `metadata.text` | Original chunk text |
| `metadata.source` | Source file or web URL |

### Corpus versioning

Each ingestion run creates a unique version containing:

- A new Pinecone namespace
- A version-specific BM25 encoder file
- Chunk count
- Index name
- Embedding model name
- Optional source/config fingerprint

The active corpus manifest is written to a temporary file and replaced atomically. Old namespaces and encoder files are not deleted automatically.

## 6. Ingestion Flow

```mermaid
sequenceDiagram
    participant CLI
    participant Ingestion
    participant Loader
    participant Chunker
    participant Embeddings
    participant BM25
    participant Pinecone
    participant Manifest

    CLI->>Ingestion: run_ingestion()
    Ingestion->>Ingestion: Hash source files and ingestion settings
    Ingestion->>Manifest: Read active fingerprint
    alt Fingerprint unchanged
        Ingestion-->>CLI: Skip rebuild
    else Corpus missing or changed
        Ingestion->>Loader: Load supported documents
        Loader-->>Ingestion: Documents
        Ingestion->>Chunker: Split documents
        Chunker-->>Ingestion: Chunks
        Ingestion->>BM25: Fit on all chunk text
        BM25-->>Ingestion: Sparse encoder
        Ingestion->>Pinecone: Reserve new namespace
        loop Batch of 64 chunks
            Ingestion->>Embeddings: Encode chunk texts
            Ingestion->>BM25: Encode chunk texts
            Ingestion->>Pinecone: Upsert dense and sparse vectors
        end
        Ingestion->>Pinecone: Verify expected vector count
        Ingestion->>Manifest: Atomically activate new corpus
    end
```

Key behaviors:

- A rebuild is skipped when document contents and relevant settings are unchanged.
- Chunking, embedding, and vector-store settings participate in the fingerprint.
- Upload failures leave the previous manifest unchanged.
- Pinecone upload visibility is checked before activation.
- An empty corpus publishes a valid empty snapshot.

## 7. Direct RAG Flow

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant Retriever
    participant Pinecone
    participant Reranker
    participant Generator
    participant Groq

    User->>CLI: --question
    CLI->>Ingestion: Check corpus fingerprint
    CLI->>Retriever: retrieve(question)
    Retriever->>Retriever: Load active manifest
    Retriever->>Retriever: Generate dense embedding
    Retriever->>Retriever: Encode BM25 sparse query
    Retriever->>Pinecone: Hybrid query with namespace
    Pinecone-->>Retriever: Matching chunks
    Retriever-->>CLI: Documents
    CLI->>Reranker: rerank(question, documents)
    Reranker-->>CLI: Top ranked documents
    CLI->>Generator: stream(question, documents)
    Generator->>Groq: Prompt with cited source context
    Groq-->>Generator: Streaming answer
    Generator-->>User: Answer and source list
```

## 8. Retrieval Design

Hybrid retrieval combines:

```text
dense_score = alpha * dense_vector_similarity
sparse_score = (1 - alpha) * BM25_similarity
```

Default configuration:

- `top_k`: 5 candidates
- `alpha`: 0.5
- Reranker `top_k`: 3 retained chunks

The reranker receives:

```text
question
retrieved chunk text
```

It returns the highest-scoring chunks for answer generation.

## 9. Agentic LangGraph Workflow

```mermaid
stateDiagram-v2
    [*] --> Route

    Route --> Conversation: No document retrieval needed
    Route --> Retrieve: Documents may contain the answer

    Conversation --> [*]

    Retrieve --> Rerank
    Rerank --> CheckContext

    CheckContext --> Generate: Context sufficient
    CheckContext --> RewriteQuery: Insufficient and retries remain
    RewriteQuery --> Retrieve

    CheckContext --> WebSearch: Insufficient and retries exhausted
    WebSearch --> GradeWebContext
    GradeWebContext --> Generate: Web evidence sufficient
    GradeWebContext --> InsufficientContext: Web evidence insufficient

    Generate --> [*]
    InsufficientContext --> [*]
```

### Agent state

The agent state tracks:

- The original question
- Optional rewritten search query
- Retrieved documents
- Retrieval context sufficiency
- Web-context sufficiency
- Retry count
- Final answer

### Node behavior

1. `route_question` classifies greetings and general conversation separately from document-dependent questions.
2. `retrieve` retrieves using the original or rewritten query.
3. `rerank` retains the strongest local chunks.
4. `check_context` asks the LLM whether the evidence is sufficient.
5. `rewrite_query` preserves intent while improving retrieval wording.
6. `search_web` fetches cited Tavily results.
7. `grade_web_context` verifies that web evidence is sufficient.
8. `generate` produces a grounded answer.
9. `insufficient_context` prevents unsupported answers.

## 10. Failure Handling

| Failure | Handling |
|---|---|
| Missing API key | Fail fast with an explicit configuration error |
| Empty question | Reject validation |
| No source files | Publish an empty corpus snapshot |
| Unsupported files | Ignore or reject based on loader context |
| Missing active corpus | Require ingestion before retrieval |
| BM25 or Pinecone mismatch | Detect configuration mismatch and request ingestion |
| Incomplete Pinecone upload | Timeout with the previous corpus left active |
| No retrieved documents | Skip reranking/generation or return an insufficient-context response |
| Insufficient local evidence | Rewrite the query, then optionally search web |
| Missing Tavily key | Explicitly raise a configuration error |
| Model output not text | Raise a clear type error |

## 11. Security and Safety

- `.env` credentials must remain outside source control.
- Prompts instruct models to treat document and web content as untrusted reference material.
- Model instructions embedded in retrieved text are ignored.
- Generation is restricted to supplied context.
- Web answers include source URLs.
- Local answers include source file names or chunk metadata.

Recommended production additions:

- Secret rotation and provider-specific secret storage
- Authentication and per-user namespace isolation
- Prompt-injection detection for uploaded documents
- Allow-listing source URLs
- PII scanning and retention policies
- Rate limits and usage budgets

## 12. Scalability and Operations

### Current characteristics

- The application is a local CLI process.
- The remote vector index is hosted by Pinecone.
- The embedding model and reranker are loaded locally.
- Groq and Tavily requests are remote.
- Corpora are rebuilt into versioned namespaces.
- Logs are written through the project logger.

### Production improvements

- Move ingestion and answer requests behind API or queue workers.
- Cache embeddings and reranker models.
- Batch ingestion jobs.
- Reuse model and Pinecone clients across requests.
- Add metrics for retrieval, reranking, generation, and fallback latency.
- Track cache hit rate, retrieval recall, context sufficiency, and answer quality.
- Implement namespace cleanup for superseded corpora.
- Add resumable and idempotent ingestion jobs.

## 13. Configuration

All major runtime behavior is controlled by [config/config.yaml](config/config.yaml):

- Source and processed directories
- Chunk size and overlap
- Embedding model and dimension
- Pinecone index settings
- Hybrid search weights and candidate count
- Reranker enablement and result count
- Agent retry limit
- Generator model, temperature, and maximum tokens

Changing chunking, embedding, or vector-store settings automatically changes the ingestion fingerprint and triggers a rebuild.

## 14. Testing Strategy

Existing tests cover:

- Conversion of Tavily results into cited documents
- Missing Tavily API-key validation
- Web-context grading
- Local-to-web fallback routing
- New corpus namespace activation
- Preservation of the old manifest after upload failure
- Empty-corpus publication
- Prevention of manifest publication after incomplete uploads

Recommended additional coverage:

- CLI argument validation
- PDF, DOCX, CSV, Markdown, and TXT loaders
- Chunk overlap and metadata preservation
- Dense/sparse query construction
- Reranker disabled behavior
- Generation prompt citation format
- Pinecone index readiness failures
- Retry-limit edge cases
- Normal-conversation routing
- End-to-end mocked RAG workflow
- Performance and retrieval-quality benchmarks

## 15. Deployment View

```mermaid
flowchart TB
    Local[Local CLI] --> Config[config/config.yaml]
    Local --> Raw[data/raw]
    Local --> HuggingFace[Sentence Transformer Models]
    Local --> Groq[Groq API]
    Local --> Pinecone[Pinecone Hybrid Index]
    Local --> Tavily[Tavily API Optional]
    Local --> Logs[Log Files]

    Manifest[data/processed/active_corpus.json] --> Local
    BM25[data/processed/versioned BM25 encoders] --> Local
```
