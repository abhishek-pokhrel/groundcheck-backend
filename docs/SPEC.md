# GroundCheck — Shared Specification

GroundCheck checks an AI-generated answer against a source document. It splits the
answer into claims, retrieves the most relevant passages for each claim, and uses an
NLI model to label each claim as **supported**, **contradicted** or **not_found**,
with evidence the user can click to see.

COSC 3506 Software Engineering, Algoma University. Team: Abhishek Pokhrel, Amulya Malla,
Pranish Khadgi.

## 1. Users
- **End users** (employees, support staff): log in, upload documents, run checks in the web UI.
- **Developers**: call the REST API directly to test their own RAG assistants.

## 2. Requirements

### Functional
| ID  | Requirement |
|-----|-------------|
| FR1 | Users can sign up, log in and log out (Supabase Auth, email + password). |
| FR2 | Accept a source document as PDF or plain text, up to 20 pages. |
| FR3 | Document library: list, view, rename, delete uploaded documents. |
| FR4 | Split an answer into separate claims (sentence-level). |
| FR5 | Retrieve the top 3 most related document chunks for each claim. |
| FR6 | Label each claim supported / contradicted / not_found with a confidence score. |
| FR7 | Show the answer with colour-coded claims; selecting a claim shows its evidence. |
| FR8 | Save every check; users can browse past checks on a history page. |

### Non-functional
| ID   | Requirement |
|------|-------------|
| NFR1 | A check finishes in < 10 s for an answer ≤ 300 words when the server is warm. |
| NFR2 | No document text is sent to external AI services. All ML runs in our backend. |
| NFR3 | Users see only their own documents and checks. The database connection string lives only in the backend. |
| NFR4 | A new user can complete a check without instructions. |
| NFR5 | Unreadable documents (e.g. scanned PDFs with no text) give a clear error, not a crash. |
| NFR6 | Backend has ≥ 70% test coverage; all tests pass before merge to `main`. |

## 3. Architecture

```
[React + Vite on Vercel] --(Supabase Auth: login, JWT)--> [Supabase Auth]
        |
        | HTTPS + "Authorization: Bearer <Supabase JWT>"
        v
[FastAPI on AWS Lambda (container image from ECR), via Function URL]
        |  pipeline: claim splitter -> retriever (MiniLM) -> NLI verifier (DeBERTa-v3) -> report
        v
[Supabase Postgres, direct connection from the backend (DATABASE_URL, transaction pooler)]
```

- The frontend uses Supabase **only for authentication**. All data reads and writes
  go through the backend API. This keeps one access path, which the developer API reuses.
- The backend verifies the Supabase JWT on every request and **always filters by `user_id`**,
  because it connects as the `postgres` role, which bypasses RLS. RLS is still **enabled with no
  policies** on every table, so the public Data API (anon key) can read nothing.

### Repos
- `groundcheck-backend`: Python 3.12, FastAPI, Mangum, sentence-transformers, PyTest, Docker.
- `groundcheck-frontend`: React 18 + Vite + TypeScript, Tailwind, React Router, TanStack Query, Vitest.

## 4. Data model (Supabase Postgres)

Migration SQL lives in the backend repo at `supabase/migrations/0001_init.sql`.

```sql
create table public.documents (
  id           uuid primary key default gen_random_uuid(),
  user_id      uuid not null references auth.users(id) on delete cascade,
  name         text not null,
  source_type  text not null check (source_type in ('pdf', 'txt')),
  page_count   int,
  char_count   int not null,
  content      text not null,                 -- extracted plain text
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);

create table public.document_chunks (
  id           uuid primary key default gen_random_uuid(),
  document_id  uuid not null references public.documents(id) on delete cascade,
  chunk_index  int  not null,
  text         text not null,
  start_char   int  not null,                 -- offsets into documents.content
  end_char     int  not null,
  page         int,                           -- 1-based, null for txt
  embedding    real[] not null,               -- 384 floats (all-MiniLM-L6-v2)
  unique (document_id, chunk_index)
);

create table public.checks (
  id                  uuid primary key default gen_random_uuid(),
  user_id             uuid not null references auth.users(id) on delete cascade,
  document_id         uuid references public.documents(id) on delete set null,
  document_name       text not null,          -- snapshot, so history survives deletion
  question            text,
  answer              text not null,
  grounded_score      real not null,          -- 0..100
  supported_count     int  not null,
  contradicted_count  int  not null,
  not_found_count     int  not null,
  settings            jsonb not null,         -- top_k, thresholds, model names
  latency_ms          int  not null,
  created_at          timestamptz not null default now()
);

create table public.claims (
  id           uuid primary key default gen_random_uuid(),
  check_id     uuid not null references public.checks(id) on delete cascade,
  claim_index  int  not null,
  text         text not null,
  start_char   int  not null,                 -- offsets into checks.answer
  end_char     int  not null,
  label        text not null check (label in ('supported', 'contradicted', 'not_found')),
  confidence   real not null,
  evidence     jsonb not null                 -- snapshot of top-k passages + NLI probs
);

create index on public.documents (user_id, created_at desc);
create index on public.checks (user_id, created_at desc);
create index on public.claims (check_id, claim_index);

alter table public.documents       enable row level security;
alter table public.document_chunks enable row level security;
alter table public.checks          enable row level security;
alter table public.claims          enable row level security;
-- No policies on purpose: only the backend (postgres role) touches these tables.
```

## 5. API contract (v1)

Base URL: the Lambda Function URL (frontend env `VITE_API_BASE_URL`). All routes are under `/v1`.
All routes except `/v1/health` require `Authorization: Bearer <Supabase access token>`.

### Error format (every non-2xx response)
```json
{ "error": { "code": "document_unreadable", "message": "We couldn't find any text in this PDF. It may be a scanned image." } }
```
| HTTP | code |
|------|------|
| 401 | `unauthorized` |
| 404 | `not_found` (also used for another user's resources, never 403) |
| 413 | `file_too_large` (> 5 MB; Lambda request bodies are capped at 6 MB) |
| 415 | `unsupported_file_type` |
| 422 | `document_unreadable`, `document_too_long` (> 20 pages or > 60,000 chars for txt), `answer_too_long` (> 600 words), `validation_error` |
| 500 | `internal_error` (never leak stack traces) |

### Endpoints

**GET /v1/health** → `200 { "status": "ok", "models_loaded": true }`

**POST /v1/documents** (multipart/form-data: `file`, optional `name`) → `201 Document`

**GET /v1/documents** → `200 { "items": [DocumentSummary] }`, newest first

**GET /v1/documents/{id}** → `200 Document` (includes `content`)

**PATCH /v1/documents/{id}** body `{ "name": "New name" }` → `200 DocumentSummary`

**DELETE /v1/documents/{id}** → `204`

**POST /v1/checks**
```json
{
  "document_id": "uuid",        // either document_id ...
  "document_text": "string",    // ... or raw text (developer API); exactly one is required
  "question": "How many leave days carry over?",   // optional
  "answer": "You can carry over 10 days. Unused days expire in March.",
  "top_k": 3                     // optional, 1-5, default 3
}
```
→ `201 CheckResult`

**GET /v1/checks?limit=20&offset=0** → `200 { "items": [CheckSummary], "total": 42 }`

**GET /v1/checks/{id}** → `200 CheckResult`

**DELETE /v1/checks/{id}** → `204`

### Schemas
```ts
type DocumentSummary = {
  id: string; name: string; source_type: "pdf" | "txt";
  page_count: number | null; char_count: number; created_at: string; updated_at: string;
};
type Document = DocumentSummary & { content: string };

type Label = "supported" | "contradicted" | "not_found";

type Evidence = {
  rank: number;                 // 1 = most similar
  chunk_text: string;
  page: number | null;
  start_char: number; end_char: number;   // offsets into document content
  similarity: number;           // cosine, 0..1
  nli: { entailment: number; neutral: number; contradiction: number };
};

type Claim = {
  index: number; text: string;
  start_char: number; end_char: number;   // offsets into the answer, for highlighting
  label: Label; confidence: number;       // 0..1
  evidence: Evidence[];                   // length top_k, sorted by rank
};

type CheckSummary = {
  id: string; document_id: string | null; document_name: string;
  question: string | null; answer_preview: string;   // first 160 chars
  grounded_score: number;                            // 0..100
  counts: { supported: number; contradicted: number; not_found: number };
  created_at: string;
};

type CheckResult = Omit<CheckSummary, "answer_preview"> & {
  answer: string; claims: Claim[];
  settings: { top_k: number; entail_threshold: number; contra_threshold: number;
              embed_model: string; nli_model: string };
  latency_ms: number;
};
```

Checks made with `document_text` (no `document_id`) are saved with
`document_name = "Pasted text"` and `document_id = null`.

**Changing this contract:** update this file in BOTH repos in the same day, and note the change in each PR.

## 6. Labelling rule

For each claim, with top-k evidence passages (default k = 3), each with a cosine similarity to the
claim and NLI probabilities:
- `E = max entailment` over the k passages. `C = max contradiction` over the passages whose cosine
  similarity to the claim is at least 0.4 (a passage on another topic cannot contradict the claim).
- `O` (guarded overlap) = the highest, over all sentences of the k passages, of the share of the
  claim's content words (words other than stop words) found in that sentence. A sentence scores 0
  when the claim contains a number the sentence lacks (number words equal their digits, so "ten" is
  not "five (5)") or when the claim and the sentence disagree on whether a negation word (not, no,
  never, cannot, ...) is present. Scoring sentence by sentence stops a passage that holds two facts
  from lending a claim the number of one and the words of the other.
- A claim is an **instruction** when it starts with an instruction verb ("Cut the bread", "Report
  lost devices"). NLI models are trained on statements and give unreliable "contradiction" answers
  for instructions.

Rules, in this order:
1. If the claim appears in a passage word for word (ignoring case and punctuation) → **supported**,
   confidence 1.0.
2. Else, let the *best passage* be the one with the highest entailment. If `E >= ENTAIL_THRESHOLD`
   (default 0.5), every number in the claim is stated in a sentence of the best passage that shares
   at least 20% of the claim's content words, and no passage at least as similar to the claim as the
   best passage has a higher contradiction than `E` → **supported**, confidence = E. If the number
   check fails, `E` earns no credit in rule 4.
3. Else if `C >= CONTRA_THRESHOLD` (default 0.7) and the claim is not an instruction →
   **contradicted**, confidence = C. A confident contradiction is never overridden by rule 4.
4. Else compute the support score `risk = 1 / (1 + exp(-z))` with
   `z = -1.124 - 1.257 * E - 2.175 * O`. If `risk < 0.09` → **supported**, confidence = 1 - risk.
   This covers paraphrases and near quotes that the NLI model is unsure about.
5. Else → **not_found**, confidence = 1 - max(E, C).

The constants of rule 4 and the 0.4 / 20% / 0.09 cut-offs are fixed in `app/pipeline/report.py` and
`lexical.py` (not configurable through the API). Rule 4 was fitted on the dev split of RAGTruth (QA
task) with `eval/fit_support.py`: logistic regression of "sentence is hallucinated" on `E` and `O`,
with the cut-off chosen for about 85% hallucination recall. Passages are 10-25 words (see
`chunking.py`); on a hand-labelled set of policy, contract and handbook claims
(`tests/fixtures/spotcheck/`), these chunk sizes labelled 24% correctly at 80-120 words and 94% at
10-25 words.

`grounded_score = 100 × supported / total_claims` (0 if there are no claims).

## 7. Timeline
| Date | Milestone |
|------|-----------|
| 24 Nov 2026 | Requirements & design (user stories, UML, DB design, backlog) |
| 25 Nov 2026 | Sprint 1: pipeline working locally with unit tests (backend) |
| 27 Nov 2026 | Sprint 2: FastAPI on Lambda, Supabase DB + auth, basic React UI |
| 28 Nov 2026 | Sprint 3: results page with evidence, document library, history, API docs |
| 29 Nov 2026 | RAGTruth evaluation vs baselines, usability test (5 users), bug fixes |
| 30 Nov 2026 | Final demo and report |
