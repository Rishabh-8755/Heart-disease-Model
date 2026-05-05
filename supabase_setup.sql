-- Run this SQL in your Supabase project → SQL Editor

CREATE TABLE IF NOT EXISTS patients (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text,
    age         integer,
    sex         text,
    risk        text,           -- 'High' or 'Low'
    probability float,          -- e.g. 72.5  (percentage)
    notes       text,
    created_at  timestamptz DEFAULT now()
);

-- Optional: Enable Row Level Security (RLS) for production
-- ALTER TABLE patients ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY "Allow all" ON patients FOR ALL USING (true);
