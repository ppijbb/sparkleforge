<<<<<<< ours
-- SQL Schema for SparkleForge Web Terminal & Live Browser Preview integration.
-- Copy-paste this script into the Supabase SQL editor to create the necessary tables and set up Row Level Security (RLS).
--
-- Security notes:
--   Row Level Security (RLS) is enabled on every table. Write operations
--   (INSERT/UPDATE) are restricted to authenticated principals only so that
--   unauthenticated clients cannot inject or mutate rows through the public
--   REST API. Anonymous reads are permitted for the public dashboard surface.

-- 1. Create a table for completed research reports (Gallery)
CREATE TABLE IF NOT EXISTS public.reports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    topic TEXT NOT NULL,                     -- Research topic/query
    summary TEXT,                            -- Executive summary of the report
    full_report TEXT NOT NULL,               -- Complete report in Markdown
    confidence_score FLOAT DEFAULT 0.0,      -- Confidence evaluation score (0.0 to 1.0)
    source_count INTEGER DEFAULT 0,          -- Count of verified sources/links
    sources JSONB DEFAULT '[]'::jsonb,       -- List of sources used: [{title, url, reliability,
                                              -- agent_name, timestamp, agent_log_id?}] --
                                              -- agent_log_id (#1620), when present, is a client-
                                              -- generated id from enqueue_log_event() (see
                                              -- supabase_realtime_logger.py) correlating this
                                              -- source to the agent_logs row that surfaced it.
    keywords TEXT[] DEFAULT '{}'::text[],    -- Tags/keywords associated with the topic
    user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,  -- Reference to the requesting user (optional)
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

-- 2. Create a table for research queue jobs (Request)
CREATE TABLE IF NOT EXISTS public.forge_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    topic TEXT,                              -- Topic requested for research (legacy)
    status TEXT NOT NULL DEFAULT 'pending',  -- pending, running, completed, failed
    priority INTEGER DEFAULT 0,
    worker_id TEXT,
    error_message TEXT,
    payload JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
    expires_at TIMESTAMP WITH TIME ZONE  -- #1619: set on completed/failed; cleanup_expired_jobs.py deletes past this
);

-- #1619: idempotent for databases where forge_jobs already existed before
-- expires_at was added -- CREATE TABLE IF NOT EXISTS above is a no-op there.
ALTER TABLE public.forge_jobs ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP WITH TIME ZONE;
CREATE INDEX IF NOT EXISTS idx_forge_jobs_expires_at ON public.forge_jobs(expires_at);

-- 3. Create a table for persistent agent logs (Live Broadcast backup)
CREATE TABLE IF NOT EXISTS public.agent_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),  -- #1620: may be client-supplied (see enqueue_log_event())
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
    job_id UUID REFERENCES public.forge_jobs(id) ON DELETE CASCADE,
    session_id TEXT,                         -- maps to objective_id
    agent_name TEXT,                         -- planner, executor, verifier, generator, terminal
    level TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    timestamp TIMESTAMP WITH TIME ZONE
);

-- Enable RLS on all tables
ALTER TABLE public.reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.forge_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.agent_logs ENABLE ROW LEVEL SECURITY;

-- #1106/#1105: these three agent_logs policies were dropped without
-- replacement when agent_error_contexts was added, which would strip all
-- SELECT/INSERT/UPDATE access on an existing database and break any
-- application code reading/writing agent_logs. Restored as they were.
DROP POLICY IF EXISTS "Public can read agent logs" ON public.agent_logs;
CREATE POLICY "Public can read agent logs"
    ON public.agent_logs FOR SELECT TO anon, authenticated USING (true);

DROP POLICY IF EXISTS "Authenticated users can insert agent logs" ON public.agent_logs;
CREATE POLICY "Authenticated users can insert agent logs"
    ON public.agent_logs FOR INSERT TO authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "Authenticated users can update agent logs" ON public.agent_logs;
CREATE POLICY "Authenticated users can update agent logs"
    ON public.agent_logs FOR UPDATE TO authenticated USING (true) WITH CHECK (true);

-- reports policies: public read, authenticated-only writes.
DROP POLICY IF EXISTS "Allow public read access to reports" ON public.reports;
CREATE POLICY "Allow public read access to reports" 
    ON public.reports FOR SELECT USING (true);

DROP POLICY IF EXISTS "Allow authenticated insert to reports" ON public.reports;
CREATE POLICY "Allow authenticated insert to reports" 
    ON public.reports FOR INSERT TO authenticated WITH CHECK (true);

-- forge_jobs policies: public read, authenticated-only writes.
DROP POLICY IF EXISTS "Public can read forge jobs" ON public.forge_jobs;
CREATE POLICY "Public can read forge jobs"
    ON public.forge_jobs FOR SELECT TO anon, authenticated USING (true);

DROP POLICY IF EXISTS "Authenticated users can insert forge jobs" ON public.forge_jobs;
CREATE POLICY "Authenticated users can insert forge jobs"
    ON public.forge_jobs FOR INSERT TO authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "Authenticated users can update forge jobs" ON public.forge_jobs;
CREATE POLICY "Authenticated users can update forge jobs"
    ON public.forge_jobs FOR UPDATE TO authenticated USING (true) WITH CHECK (true);

-- 4. Create a table for historical agent error contexts & failure analysis (Root Cause Engine)
CREATE TABLE IF NOT EXISTS public.agent_error_contexts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
    session_id TEXT,                         -- objective_id or run_id
    scenario_name TEXT,                      -- e.g., scheduled_summary, security_scan, swebench
    error_type TEXT NOT NULL,                -- e.g., ToolBindingGap, LoopStagnation, ModelTimeout, TestFailure
    user_query TEXT,                         -- initial goal / query
    failed_tool_name TEXT,                   -- name of tool that failed
    error_message TEXT NOT NULL,             -- raw error message
    stack_trace TEXT,                        -- full un-truncated traceback
    execution_context JSONB DEFAULT '{}'::jsonb, -- active context, parameters, workspace state
    root_cause_analysis TEXT,                -- system architect / LLM diagnostic analysis
    remediation_status TEXT DEFAULT 'pending', -- pending, analyzing, resolved, ignored
    resolved_at TIMESTAMP WITH TIME ZONE,
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Enable RLS on agent_error_contexts
ALTER TABLE public.agent_error_contexts ENABLE ROW LEVEL SECURITY;

-- #1106/#1105: agent_error_contexts stores full un-truncated stack traces,
-- raw error messages, and workspace state -- anon read access here is a
-- data exfiltration risk, unlike the intentionally-public reports/forge_jobs
-- tables above.
DROP POLICY IF EXISTS "Public can read agent error contexts" ON public.agent_error_contexts;
DROP POLICY IF EXISTS "Authenticated can read agent error contexts" ON public.agent_error_contexts;
CREATE POLICY "Authenticated can read agent error contexts"
    ON public.agent_error_contexts FOR SELECT TO authenticated USING (true);

DROP POLICY IF EXISTS "Authenticated users can insert agent error contexts" ON public.agent_error_contexts;
CREATE POLICY "Authenticated users can insert agent error contexts"
    ON public.agent_error_contexts FOR INSERT TO authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "Authenticated users can update agent error contexts" ON public.agent_error_contexts;
CREATE POLICY "Authenticated users can update agent error contexts"
    ON public.agent_error_contexts FOR UPDATE TO authenticated USING (true) WITH CHECK (true);

-- 5. SparkleForge-wide work/conversation history (autofix CI, REPL, forge_master
--    sessions). A dedicated pair of tables rather than folding into
--    agent_logs/logs -- those are a live broadcast backup for the research
--    orchestrator specifically, whereas this exists to let any subsystem
--    persist "what happened" as a first-class session with a defined
--    start/end, independent of whether real-time streaming is involved.
CREATE TABLE IF NOT EXISTS public.sparkleforge_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source TEXT NOT NULL,                    -- autofix | repl | forge_master | autonomous_orchestrator
    external_ref TEXT,                       -- e.g. GitHub issue number/URL, REPL session id
    title TEXT,
    status TEXT NOT NULL DEFAULT 'running',  -- running, succeeded, failed
    metadata JSONB DEFAULT '{}'::jsonb,
    started_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
    ended_at TIMESTAMP WITH TIME ZONE
);

CREATE TABLE IF NOT EXISTS public.sparkleforge_history_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES public.sparkleforge_sessions(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,                -- message | log | llm_call | tool_call | commit | error
    role TEXT,                               -- user | assistant | system | tool
    backend TEXT,                            -- e.g. "nvidia:nemotron-3-ultra-550b-a55b", "openrouter:z-ai/glm-5.2:free"
    level TEXT,                              -- info | warning | error (for log-shaped events)
    content TEXT,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sparkleforge_sessions_source ON public.sparkleforge_sessions(source);
CREATE INDEX IF NOT EXISTS idx_sparkleforge_sessions_started_at ON public.sparkleforge_sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_sparkleforge_history_events_session_id ON public.sparkleforge_history_events(session_id);
CREATE INDEX IF NOT EXISTS idx_sparkleforge_history_events_created_at ON public.sparkleforge_history_events(created_at);

ALTER TABLE public.sparkleforge_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.sparkleforge_history_events ENABLE ROW LEVEL SECURITY;

-- Work/conversation history can contain repository content, diffs, and
-- internal reasoning -- authenticated-only, no anonymous read (unlike the
-- intentionally-public reports/forge_jobs/agent_logs tables above).
DROP POLICY IF EXISTS "Authenticated can read sparkleforge sessions" ON public.sparkleforge_sessions;
CREATE POLICY "Authenticated can read sparkleforge sessions"
    ON public.sparkleforge_sessions FOR SELECT TO authenticated USING (true);

DROP POLICY IF EXISTS "Authenticated can insert sparkleforge sessions" ON public.sparkleforge_sessions;
CREATE POLICY "Authenticated can insert sparkleforge sessions"
    ON public.sparkleforge_sessions FOR INSERT TO authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "Authenticated can update sparkleforge sessions" ON public.sparkleforge_sessions;
CREATE POLICY "Authenticated can update sparkleforge sessions"
    ON public.sparkleforge_sessions FOR UPDATE TO authenticated USING (true) WITH CHECK (true);

DROP POLICY IF EXISTS "Authenticated can read sparkleforge history events" ON public.sparkleforge_history_events;
CREATE POLICY "Authenticated can read sparkleforge history events"
    ON public.sparkleforge_history_events FOR SELECT TO authenticated USING (true);

DROP POLICY IF EXISTS "Authenticated can insert sparkleforge history events" ON public.sparkleforge_history_events;
CREATE POLICY "Authenticated can insert sparkleforge history events"
    ON public.sparkleforge_history_events FOR INSERT TO authenticated WITH CHECK (true);

=======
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
>>>>>>> theirs
