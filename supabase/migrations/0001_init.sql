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
