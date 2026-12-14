from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "development"

    jobs_dir: str = "/data/jobs"
    reference_dir: str = "/data/reference"
    reference_osim: str = (
        "/data/reference/data/resources/unscaled_generic.osim"
    )

    redis_url: str = "redis://redis:6379/0"
    queue_name: str = "sipp_jobs"

    # Maximum RQ execution time for one processing job.
    # Default: 3 hours.
    job_timeout_seconds: int = 10800

    max_pkl_mb: int = 200
    max_osim_mb: int = 50
    max_image_mb: int = 25
    max_total_upload_mb: int = 280

    # Keep completed jobs for 14 days by default.
    job_ttl_hours: int = 336

    allowed_origins: str = (
        "http://localhost:8080,http://localhost:5173"
    )


settings = Settings()