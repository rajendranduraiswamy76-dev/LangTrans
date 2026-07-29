from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class KnowledgeChunk:
    english_term: str
    tamil_hint: str
    description: str
    domain: str

    @property
    def search_text(self) -> str:
        return (
            f"Term: {self.english_term}. Tamil: {self.tamil_hint}. "
            f"Description: {self.description}. Domain: {self.domain}."
        )


def load_knowledge_base(file_path: str | Path) -> list[KnowledgeChunk]:
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as file:
        raw_items = json.load(file)

    chunks: list[KnowledgeChunk] = []
    for item in raw_items:
        chunks.append(
            KnowledgeChunk(
                english_term=item["english_term"],
                tamil_hint=item["tamil_hint"],
                description=item["description"],
                domain=item["domain"],
            )
        )
    return chunks
