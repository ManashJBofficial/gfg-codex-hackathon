CREATE TABLE IF NOT EXISTS source (
    id TEXT PRIMARY KEY, path TEXT NOT NULL, fingerprint TEXT NOT NULL,
    size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, origin INTEGER NOT NULL,
    duration INTEGER NOT NULL, streams TEXT NOT NULL, video_stream INTEGER NOT NULL,
    visual_version TEXT NOT NULL, encoder TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued', visual_error TEXT,
    context_status TEXT NOT NULL DEFAULT 'pending', context_error TEXT, context_version TEXT,
    audio_status TEXT NOT NULL DEFAULT 'pending', audio_error TEXT, audio_version TEXT,
    revision INTEGER NOT NULL DEFAULT 0, created TEXT DEFAULT CURRENT_TIMESTAMP, display_name TEXT
);
CREATE INDEX IF NOT EXISTS source_path ON source(path);
CREATE INDEX IF NOT EXISTS source_fingerprint ON source(fingerprint, visual_version);
CREATE TABLE IF NOT EXISTS project (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    auto_ingest INTEGER NOT NULL DEFAULT 1 CHECK(auto_ingest IN (0,1)),
    automatic_reasoning INTEGER NOT NULL DEFAULT 1 CHECK(automatic_reasoning IN (0,1)),
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS project_video (
    project TEXT NOT NULL REFERENCES project ON DELETE CASCADE,
    source TEXT NOT NULL REFERENCES source ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK(position > 0),
    recorded_on TEXT,
    explicitly_ordered INTEGER NOT NULL DEFAULT 0 CHECK(explicitly_ordered IN (0,1)),
    PRIMARY KEY(project, source)
);
CREATE INDEX IF NOT EXISTS project_video_order ON project_video(project, position);
CREATE INDEX IF NOT EXISTS project_video_source ON project_video(source);
CREATE TABLE IF NOT EXISTS dashboard_migration (name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS chunk (
    source TEXT REFERENCES source ON DELETE CASCADE, start INTEGER, end INTEGER,
    anchors INTEGER NOT NULL, changes INTEGER NOT NULL, elapsed REAL NOT NULL,
    PRIMARY KEY (source, start)
);
CREATE TABLE IF NOT EXISTS image (
    hash TEXT PRIMARY KEY, jpeg BLOB NOT NULL, is_thumbnail INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS embedding (
    image TEXT REFERENCES image, model TEXT, vector BLOB NOT NULL, dtype TEXT NOT NULL DEFAULT 'f32',
    PRIMARY KEY (image, model)
);
CREATE TABLE IF NOT EXISTS frame (
    id TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE,
    time INTEGER NOT NULL, pts INTEGER NOT NULL, time_base TEXT NOT NULL,
    image TEXT NOT NULL REFERENCES image, flags INTEGER NOT NULL,
    UNIQUE (source, pts, time_base)
);
CREATE INDEX IF NOT EXISTS frame_time ON frame(source, time);
CREATE INDEX IF NOT EXISTS frame_image ON frame(image);
CREATE TABLE IF NOT EXISTS screen_text (
    frame TEXT NOT NULL REFERENCES frame ON DELETE CASCADE,
    fingerprint TEXT NOT NULL, text TEXT NOT NULL, normalized TEXT NOT NULL,
    engine TEXT NOT NULL, samples INTEGER NOT NULL CHECK(samples>=1),
    PRIMARY KEY(frame, normalized)
);
CREATE TABLE IF NOT EXISTS semantic_evidence (
    frame TEXT PRIMARY KEY REFERENCES frame ON DELETE CASCADE, jpeg BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS transcript (
    id TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE,
    track INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    text TEXT NOT NULL, details TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS transcript_time ON transcript(source, start);
CREATE TABLE IF NOT EXISTS audio_chunk (
    source TEXT REFERENCES source ON DELETE CASCADE, track INTEGER, start INTEGER,
    PRIMARY KEY (source, track, start)
);
CREATE TABLE IF NOT EXISTS speech_checkpoint (
    source TEXT REFERENCES source ON DELETE CASCADE, track INTEGER, start INTEGER, end INTEGER,
    status TEXT NOT NULL, details TEXT NOT NULL, PRIMARY KEY(source,track,start)
);
CREATE TABLE IF NOT EXISTS ingestion_job (
    source TEXT PRIMARY KEY REFERENCES source ON DELETE CASCADE,
    state TEXT NOT NULL,
    stages TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    retry_at REAL,
    retries INTEGER NOT NULL DEFAULT 0,
    reasoning INTEGER CHECK(reasoning IN (0,1)),
    enhanced INTEGER NOT NULL DEFAULT 0 CHECK(enhanced IN (0,1)),
    started_at REAL, active_since REAL, active_seconds REAL NOT NULL DEFAULT 0,
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ingestion_queue ON ingestion_job(state, retry_at, updated);
CREATE TABLE IF NOT EXISTS transcript_embedding (
    transcript TEXT REFERENCES transcript ON DELETE CASCADE, model TEXT, vector BLOB NOT NULL,
    PRIMARY KEY(transcript,model)
);
CREATE TABLE IF NOT EXISTS multimodal (
    source TEXT REFERENCES source ON DELETE CASCADE, context_key TEXT, body TEXT NOT NULL,
    PRIMARY KEY(source,context_key)
);
CREATE TABLE IF NOT EXISTS observation (
    id TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE,
    start INTEGER NOT NULL, end INTEGER NOT NULL, body TEXT NOT NULL,
    model TEXT NOT NULL, context_key TEXT NOT NULL DEFAULT '', UNIQUE (source, context_key, start)
);
CREATE TABLE IF NOT EXISTS observation_embedding (
    observation TEXT REFERENCES observation ON DELETE CASCADE,
    model TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY (observation, model)
);
CREATE TABLE IF NOT EXISTS summary (
    id TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE,
    level INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    body TEXT NOT NULL, root INTEGER NOT NULL, covered INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS summary_source ON summary(source, root);
CREATE TABLE IF NOT EXISTS event (
    id TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE,
    claim TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, body TEXT NOT NULL,
    model TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verification (
    key TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS investigation (
    source TEXT REFERENCES source ON DELETE CASCADE,
    key TEXT, revision INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY (source, key)
);
CREATE TABLE IF NOT EXISTS overview (
    source TEXT REFERENCES source ON DELETE CASCADE,
    context_key TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (source, context_key)
);
CREATE TABLE IF NOT EXISTS consent (
    source TEXT REFERENCES source ON DELETE CASCADE, fingerprint TEXT,
    scope TEXT, modalities TEXT NOT NULL, PRIMARY KEY (source, fingerprint, scope)
);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(
    text, kind UNINDEXED, source UNINDEXED, ref UNINDEXED, start UNINDEXED, end UNINDEXED
);
CREATE TABLE IF NOT EXISTS knowledge_dirty (
    source TEXT PRIMARY KEY REFERENCES source ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS knowledge_source (
    source TEXT PRIMARY KEY REFERENCES source ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS knowledge_item (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL REFERENCES source ON DELETE CASCADE,
    kind TEXT NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    text TEXT NOT NULL,
    body TEXT NOT NULL,
    speech INTEGER NOT NULL,
    UNIQUE(id,source)
);
CREATE INDEX IF NOT EXISTS knowledge_source_kind ON knowledge_item(source,kind,start);
CREATE TABLE IF NOT EXISTS knowledge_term (
    term TEXT NOT NULL,
    item TEXT NOT NULL REFERENCES knowledge_item ON DELETE CASCADE,
    PRIMARY KEY(term,item)
);
CREATE INDEX IF NOT EXISTS knowledge_term_item ON knowledge_term(item);
CREATE TABLE IF NOT EXISTS project_knowledge_seen (
    project TEXT NOT NULL,
    source TEXT NOT NULL,
    item TEXT NOT NULL,
    PRIMARY KEY(project,item),
    FOREIGN KEY(project,source) REFERENCES project_video(project,source) ON DELETE CASCADE,
    FOREIGN KEY(item,source) REFERENCES knowledge_item(id,source) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS project_relation (
    project TEXT NOT NULL,
    left_item TEXT NOT NULL,
    right_item TEXT NOT NULL,
    kind TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('candidate','supported','contradicted','unresolved')),
    body TEXT NOT NULL,
    PRIMARY KEY(project,left_item,right_item,kind),
    FOREIGN KEY(project,left_item) REFERENCES project_knowledge_seen(project,item) ON DELETE CASCADE,
    FOREIGN KEY(project,right_item) REFERENCES project_knowledge_seen(project,item) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS project_relation_right ON project_relation(project,right_item);
CREATE TABLE IF NOT EXISTS project_knowledge_dirty (
    project TEXT PRIMARY KEY REFERENCES project ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS project_order_dirty (
    project TEXT NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY(project,source),
    FOREIGN KEY(project,source) REFERENCES project_video(project,source) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS project_order_cursor (
    project TEXT PRIMARY KEY REFERENCES project ON DELETE CASCADE,
    left_item TEXT NOT NULL,
    right_item TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS project_knowledge_summary (
    project TEXT NOT NULL REFERENCES project ON DELETE CASCADE,
    version INTEGER NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY(project,version)
);
CREATE TABLE IF NOT EXISTS conversation (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL REFERENCES project ON DELETE CASCADE,
    name TEXT NOT NULL,
    scope TEXT NOT NULL CHECK(scope IN ('video','selected','project')),
    video_ids TEXT NOT NULL,
    include_speech INTEGER NOT NULL CHECK(include_speech IN (0,1)),
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS conversation_project ON conversation(project,created);
CREATE TABLE IF NOT EXISTS conversation_turn (
    conversation TEXT NOT NULL REFERENCES conversation ON DELETE CASCADE,
    turn INTEGER NOT NULL,
    user_text TEXT NOT NULL,
    assistant TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    request_key TEXT,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(conversation,turn)
);
CREATE TABLE IF NOT EXISTS conversational_cache (
    project TEXT NOT NULL REFERENCES project ON DELETE CASCADE,
    key TEXT NOT NULL,
    body TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(project,key)
);
CREATE TABLE IF NOT EXISTS conversation_stream_request (
    conversation TEXT NOT NULL REFERENCES conversation ON DELETE CASCADE,
    request_key TEXT NOT NULL,
    digest TEXT NOT NULL,
    payload TEXT NOT NULL,
    retry_keys TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL CHECK(state IN ('running','complete','failed','cancelled','interrupted','dismissed')),
    error TEXT,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(conversation,request_key)
);
CREATE TABLE IF NOT EXISTS conversation_failure_diagnostics (
    conversation TEXT NOT NULL,
    request_key TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY(conversation,request_key),
    FOREIGN KEY(conversation,request_key)
        REFERENCES conversation_stream_request(conversation,request_key) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS workspace_cloud_consent (
    slot INTEGER PRIMARY KEY CHECK(slot=1),
    provider TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    version TEXT NOT NULL,
    modalities TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS application_setup (
    slot INTEGER PRIMARY KEY CHECK(slot=1),
    step INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0,
    default_mode TEXT NOT NULL DEFAULT 'auto' CHECK(default_mode IN ('auto','local')),
    provider_profile TEXT,
    verified_identity TEXT
);
CREATE TABLE IF NOT EXISTS provider_request (
    id INTEGER PRIMARY KEY, day TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
    reserved INTEGER NOT NULL, frames INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    input_tokens INTEGER, output_tokens INTEGER, cache_input_tokens INTEGER,
    request_bytes INTEGER, latency_ms REAL
);
CREATE INDEX IF NOT EXISTS provider_usage_day ON provider_request(day);

CREATE TABLE IF NOT EXISTS provider_account (endpoint TEXT PRIMARY KEY, blocked INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS screen_text_sample (
    frame TEXT NOT NULL REFERENCES frame ON DELETE CASCADE,
    engine TEXT NOT NULL,
    variant TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    text TEXT NOT NULL,
    normalized TEXT NOT NULL,
    word_boxes TEXT NOT NULL,
    confidence REAL,
    PRIMARY KEY(frame,engine,variant,line_number)
);

CREATE TABLE IF NOT EXISTS native_ocr_checkpoint (
    source TEXT NOT NULL REFERENCES source ON DELETE CASCADE,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    mode TEXT NOT NULL,
    attempted INTEGER NOT NULL,
    recognized INTEGER NOT NULL,
    state TEXT NOT NULL,
    PRIMARY KEY(source,start)
);
