from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).parent.parent
DEV_DATABASE_PASSWORD = "rag_password"  # compose default; never acceptable in production
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class BaseConfigSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
        case_sensitive=False,
    )


class ArxivSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="ARXIV__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    base_url: str = "https://export.arxiv.org/api/query"
    pdf_cache_dir: str = "./data/arxiv_pdfs"
    rate_limit_delay: float = 3.0
    timeout_seconds: int = 30
    max_results: int = 15
    search_category: str = "cs.AI"
    download_max_retries: int = 3
    download_retry_delay_base: float = 5.0
    max_concurrent_downloads: int = 5
    max_concurrent_parsing: int = 1

    # Rolling-window ingestion (Airflow DAG)
    # Days re-scanned before the last successful run. arXiv only exposes papers once
    # announced (Sun-Thu 20:00 ET), and papers submitted after the daily cutoff are
    # announced a day later, so a submission date must be queried again after its
    # stragglers appear. The overlap also absorbs timezone differences.
    fetch_overlap_days: int = 3
    page_size: int = 200  # Results per arXiv API request when paginating a window
    max_window_papers: int = 5000  # Safety cap on metadata fetched per run
    # PDFs downloaded and parsed per run. Metadata for every paper in the window is
    # stored regardless; unparsed papers form a backlog drained newest-first.
    max_pdfs_per_run: int = 50
    # The hourly arxiv_pdf_backlog DAG reads the rest with the quick parser for up to this
    # long. The 3-second rate limit is what bounds it: about 1,000 papers per run.
    pdf_backlog_minutes: float = 50
    # Failed PDF attempts before a paper leaves the backlog (permanent failures,
    # such as PDFs over the page limit, leave it immediately).
    max_pdf_attempts: int = 3
    # Also scan for papers *updated* since the window start, so revisions of papers
    # submitted long ago are applied (their submittedDate is the v1 date).
    fetch_revisions: bool = True

    namespaces: dict = {
        "atom": "http://www.w3.org/2005/Atom",
        "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
        "arxiv": "http://arxiv.org/schemas/atom",
    }


class PDFParserSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="PDF_PARSER__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    max_pages: int = 30
    max_file_size_mb: int = 20
    do_ocr: bool = False
    do_table_structure: bool = True
    # The quick parser takes well under a second, so it can take papers Docling cannot.
    quick_max_pages: int = 200
    quick_max_file_size_mb: int = 50


class ChunkingSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="CHUNKING__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    chunk_size: int = 600  # Target words per chunk
    overlap_size: int = 100  # Words to overlap between chunks
    min_chunk_size: int = 100  # Minimum words for a valid chunk
    section_based: bool = True  # Use section-based chunking when available


class OpenSearchSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="OPENSEARCH__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    host: str = "http://localhost:9200"
    timeout_seconds: float = 10.0  # Per-request timeout; a hung cluster fails fast with 503
    use_ssl: bool = False  # Set True with a proper CA cert in staging/production
    index_name: str = "arxiv-papers"
    chunk_index_suffix: str = "chunks"  # Creates single hybrid index: {index_name}-{suffix}
    max_text_size: int = 1000000

    # Vector search settings
    vector_dimension: int = 1024  # Jina embeddings dimension
    vector_space_type: str = "cosinesimil"  # cosinesimil, l2, innerproduct

    # Hybrid search settings
    rrf_pipeline_name: str = "hybrid-rrf-pipeline"
    # Candidates each hybrid subquery retrieves before RRF fusion. Must be constant
    # across pages of the same query; caps how deep hybrid results can be paginated.
    hybrid_pagination_depth: int = 100


class LangfuseSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="LANGFUSE__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    public_key: str = ""
    secret_key: str = ""
    host: str = "http://localhost:3000"  # Self-hosted Langfuse URL
    enabled: bool = True
    flush_at: int = 15  # Number of events before flushing
    flush_interval: float = 1.0  # Seconds between flushes
    max_retries: int = 3
    timeout: int = 30
    debug: bool = False


class RedisSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="REDIS__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    host: str = "localhost"
    port: int = 6379
    password: str = ""
    db: int = 0
    decode_responses: bool = True
    # Redis is optional (answer cache + session history). Short timeouts keep a slow
    # or unreachable Redis from adding more than about a second to a request; calls
    # fail open, and the circuit breaker skips Redis entirely while it is failing.
    socket_timeout: float = 0.5
    socket_connect_timeout: float = 1.0
    circuit_breaker_cooldown_seconds: float = 30.0

    # Optional second instance for state that must not be evicted: session history
    # and the corpus generation counter. The answer cache can then run with
    # allkeys-lru (evict freely) while state uses noeviction. Empty = use the
    # cache instance for both.
    state_host: str = ""
    state_port: int = 6379
    state_db: int = 0

    # Cache settings
    ttl_hours: int = 6  # Cache TTL in hours
    session_ttl_hours: int = 24  # Session history expires after 24 hours of inactivity
    session_max_messages: int = 10  # History kept per session (5 user/assistant turns)


class IndexingSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="INDEXING__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # Papers chunked, embedded and written together. One embedding call and one bulk
    # request per batch instead of per paper.
    papers_per_batch: int = 50
    # Upper bound per scheduled run; the rest stays pending for the next run.
    max_papers_per_run: int = 10_000



class EmbeddingSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="EMBEDDING__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # "jina" calls the Jina API. "local" runs local_model on this machine's CPU: no key
    # or quota, and it needs OPENSEARCH__VECTOR_DIMENSION=384 for the default model.
    provider: Literal["jina", "local"] = "jina"
    local_model: str = "BAAI/bge-small-en-v1.5"
    # bge models expect this in front of queries (not passages).
    local_query_prefix: str = "Represent this sentence for searching relevant passages: "
    local_batch_size: int = 4  # On a CPU, larger batches lose more to padding than they gain



class RerankerSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="RERANKER__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # A cross-encoder rescores the search candidates. Its best score also decides
    # whether the knowledge base can answer at all, which search scores cannot: hybrid
    # (RRF) scores only encode rank, so the top hit looks equally good for any question.
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Chunks rescored per question (at least the number requested). In evals/, 20 took
    # five times as long as 5 and was no more accurate.
    candidates: int = 5
    # Refuse to answer when the best chunk scores below this (raw logit). Chosen in evals/
    # so that about 5% of answerable questions are wrongly refused. Specific to the model.
    min_relevance: float = -1.67



class ApiKeyIdentity(BaseModel):
    user: str = Field(min_length=1)
    groups: List[str] = Field(default_factory=list)


class AuthSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="AUTH__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # {"<sha256 of the key>": {"user": "alice", "groups": ["research"]}}
    api_keys: Dict[str, ApiKeyIdentity] = Field(default_factory=dict)



class Settings(BaseConfigSettings):
    app_version: str = "0.1.0"
    debug: bool = True
    environment: Literal["development", "staging", "production"] = "development"
    service_name: str = "rag-api"

    postgres_database_url: str = f"postgresql://rag_user:{DEV_DATABASE_PASSWORD}@localhost:5432/rag_db"
    postgres_echo_sql: bool = False
    postgres_pool_size: int = 20
    postgres_max_overflow: int = 0

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_timeout: int = 300  # Generation can legitimately take minutes on CPU
    ollama_health_timeout: float = 5.0  # Health checks must answer well within the probe timeout
    ollama_temperature: float = 0.7
    ollama_top_p: float = 0.9
    # Tokens the model can hold: prompt plus answer. Ollama silently cuts the start of a
    # longer prompt, which is where the instructions are, so prompts are built to fit.
    ollama_num_ctx: int = Field(8192, ge=2048)
    ollama_max_answer_tokens: int = Field(512, ge=64)  # the prompt asks for at most 200 words
    # Models callers may request, besides ollama_model (the default).
    ollama_allowed_models: List[str] = ["llama3.2:1b", "llama3.2:3b", "llama3.1:8b", "qwen2.5:7b"]
    # Answers generated at once, and requests allowed to wait for a turn; any more get a 503
    # at once. Counted per API worker process. On a CPU, parallel answers only slow each other.
    ollama_max_concurrent: int = Field(1, ge=1)
    ollama_max_waiting: int = Field(4, ge=0)
    ollama_queue_timeout: float = Field(120.0, gt=0)  # seconds a request may wait for its turn

    # Jina AI embeddings configuration
    jina_api_key: str = ""
    jina_model: str = "jina-embeddings-v3"  # Output size is opensearch.vector_dimension

    arxiv: ArxivSettings = Field(default_factory=ArxivSettings)
    pdf_parser: PDFParserSettings = Field(default_factory=PDFParserSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    indexing: IndexingSettings = Field(default_factory=IndexingSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)

    @model_validator(mode="after")
    def leave_room_for_the_prompt(self) -> "Settings":
        if self.ollama_max_answer_tokens > self.ollama_num_ctx // 2:
            raise ValueError("OLLAMA_MAX_ANSWER_TOKENS must be at most half of OLLAMA_NUM_CTX")
        return self

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not (v.startswith("postgresql://") or v.startswith("postgresql+psycopg2://")):
            raise ValueError("Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'")
        return v

    @model_validator(mode="after")
    def reject_development_defaults_in_production(self) -> "Settings":
        """Fail at startup rather than run production with development defaults."""
        if self.environment != "production":
            return self
        problems = []
        if self.debug:
            problems.append("DEBUG must be false")
        if DEV_DATABASE_PASSWORD in self.postgres_database_url:
            problems.append("POSTGRES_DATABASE_URL uses the development password")
        if problems:
            raise ValueError(f"Unsafe production configuration: {'; '.join(problems)}")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Application settings, loaded once per process and shared by every component."""
    return Settings()
