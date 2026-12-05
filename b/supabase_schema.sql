-- SparkleForge Supabase Schema Extension

CREATE TABLE IF NOT EXISTS agent_error_contexts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id TEXT,
    error_type TEXT NOT NULL,
    error_message TEXT NOT NULL,
    stack_trace TEXT,
    context_json JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_error_contexts_job_id ON agent_error_contexts(job_id);
CREATE INDEX IF NOT EXISTS idx_agent_error_contexts_type ON agent_error_contexts(error_type);
