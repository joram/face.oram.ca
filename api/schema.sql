create table if not exists sessions (
  id           text primary key,                 -- random secret, held in the browser cookie
  email        text,
  created_at   timestamptz not null default now(),
  email_set_at timestamptz
);

create table if not exists jobs (
  id            uuid primary key default gen_random_uuid(),
  session_id    text not null references sessions(id) on delete cascade,
  access_token  text not null,                   -- lets the emailed link open the result without the session
  status        text not null default 'collecting'
                check (status in ('collecting','queued','running','done','failed')),
  progress      real not null default 0,
  message       text,
  params        jsonb not null default '{}',
  folder        text not null,                   -- under DATA_DIR: <job id>[_<email slug>]
  worker_id     text,
  attempts      int not null default 0,
  error         text,
  emailed_at    timestamptz,
  email_error   text,
  created_at    timestamptz not null default now(),
  submitted_at  timestamptz,
  claimed_at    timestamptz,
  heartbeat_at  timestamptz,
  finished_at   timestamptz
);
create index if not exists jobs_queue_idx   on jobs (submitted_at) where status = 'queued';
create index if not exists jobs_session_idx on jobs (session_id, created_at desc);

create table if not exists job_files (
  job_id     uuid not null references jobs(id) on delete cascade,
  name       text not null,
  kind       text not null check (kind in ('photo','result')),
  bytes      bigint not null,
  created_at timestamptz not null default now(),
  primary key (job_id, name)
);

alter table job_files add column if not exists meta jsonb;   -- capture-time pose/quality data for photos

-- admin: sessions can be grouped; a group can be turned into one aggregate job fusing all its members' captures
create table if not exists groups (
  id         uuid primary key default gen_random_uuid(),
  name       text not null,
  created_at timestamptz not null default now()
);
create table if not exists group_members (
  session_id text primary key references sessions(id) on delete cascade,   -- a session is in at most one group
  group_id   uuid not null references groups(id) on delete cascade,
  added_at   timestamptz not null default now()
);
alter table jobs alter column session_id drop not null;                     -- aggregate jobs belong to a group, not a session
alter table jobs add column if not exists group_id uuid;
alter table jobs add column if not exists kind text not null default 'single';

-- a scan's per-run models (kept for merge jobs) live in job_files with kind 'members'
alter table job_files drop constraint if exists job_files_kind_check;
alter table job_files add constraint job_files_kind_check check (kind in ('photo','result','members'));

alter table jobs add column if not exists info jsonb;     -- merge self-check written by the worker when it finishes
