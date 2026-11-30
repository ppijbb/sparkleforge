-- SparkleForge Supabase Schema with agent_error_contexts

create table if not exists forge_jobs (
    id uuid primary key default gen_random_uuid(),
    topic text not null,
    status text not null default 'pending',
    user_id text,
    error_message text,
    created_at timestamptz default timezone('utc'::text, now()) not null,
    updated_at timestamptz default timezone('utc'::text, now()) not null
);

create table if not exists reports (
    id uuid primary key,
    topic text not null,
    user_id text,
    result jsonb not null,
    created_at timestamptz default timezone('utc'::text, now()) not null
);

create table if not exists agent_error_contexts (
    id uuid primary key default gen_random_uuid(),
    agent_name text not null,
    error_type text not null,
    error_message text not null,
    stack_trace text,
    context_data jsonb,
    resolved boolean default false,
    created_at timestamptz default timezone('utc'::text, now()) not null
);
