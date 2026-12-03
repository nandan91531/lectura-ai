from dataclasses import dataclass, field
from typing import Optional

from src import config


@dataclass
class WorkspaceState:
    youtube_url: str = config.DEFAULT_YOUTUBE_URL
    media_file_path: Optional[str] = None
    chat_history: list[dict] = field(default_factory=list)
    is_processing: bool = False
    processing_step: str = "Idle"
    error_message: Optional[str] = None
    runtime_api_key: Optional[str] = None

    def resolve_api_key(self, override: Optional[str] = None) -> Optional[str]:
        if override:
            self.runtime_api_key = override
        return config.get_mistral_key(self.runtime_api_key)


workspace_state = WorkspaceState()
