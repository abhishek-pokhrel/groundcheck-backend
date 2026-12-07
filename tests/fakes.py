"""In-memory stand-ins for the repository and the models (no database, no downloads)."""

import copy
import uuid
from datetime import UTC, datetime, timedelta

import numpy as np

VOCAB = ["five", "ten", "days", "march", "remote", "expense", "carry", "forfeited"]


class FakeEmbedder:
    """Bag-of-words vectors over a tiny vocabulary (8 dims), so similarity is predictable."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.encoded: list[str] = []

    def encode(self, texts, normalize_embeddings, batch_size):
        if self.fail:
            raise RuntimeError("model exploded: secret internals")
        self.encoded += list(texts)
        return np.array(
            [[float(w in t.lower()) + 0.01 for w in VOCAB] for t in texts], dtype=np.float32
        )


class FakeNLI:
    """contradiction: passage says "five" and claim says "ten"; entailment: both mention
    "march"; otherwise neutral."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = 0

    def predict(self, pairs):
        if self.fail:
            raise RuntimeError("nli exploded: secret internals")
        self.calls += 1
        out = []
        for premise, hypothesis in pairs:
            p, h = premise.lower(), hypothesis.lower()
            if "five" in p and "ten" in h:
                out.append([0.02, 0.04, 0.94])
            elif "march" in p and "march" in h:
                out.append([0.91, 0.07, 0.02])
            else:
                out.append([0.1, 0.8, 0.1])
        return np.array(out)


class FakeRepository:
    """Same public methods as app.db.Repository for documents; enforces per-user ownership."""

    def __init__(self):
        self.documents: dict[str, dict] = {}
        self.chunks: dict[str, list[dict]] = {}
        self.checks: dict[str, dict] = {}
        self.claims: dict[str, list[dict]] = {}
        self._tick = 0

    def _now(self) -> datetime:
        self._tick += 1
        return datetime(2026, 11, 25, tzinfo=UTC) + timedelta(seconds=self._tick)

    def create_document(self, user_id, *, name, source_type, page_count, content, chunks):
        now = self._now()
        doc = {
            "id": uuid.uuid4(), "user_id": user_id, "name": name, "source_type": source_type,
            "page_count": page_count, "char_count": len(content), "content": content,
            "created_at": now, "updated_at": now,
        }
        self.documents[str(doc["id"])] = doc
        self.chunks[str(doc["id"])] = copy.deepcopy(chunks)
        return dict(doc)

    def list_documents(self, user_id):
        rows = [d for d in self.documents.values() if d["user_id"] == user_id]
        rows.sort(key=lambda d: d["created_at"], reverse=True)
        return [{k: v for k, v in d.items() if k not in ("content", "user_id")} for d in rows]

    def get_document(self, user_id, document_id):
        d = self.documents.get(document_id)
        return dict(d) if d and d["user_id"] == user_id else None

    def rename_document(self, user_id, document_id, name):
        d = self.documents.get(document_id)
        if not d or d["user_id"] != user_id:
            return None
        d["name"], d["updated_at"] = name, self._now()
        return {k: v for k, v in d.items() if k not in ("content", "user_id")}

    def delete_document(self, user_id, document_id):
        d = self.documents.get(document_id)
        if not d or d["user_id"] != user_id:
            return False
        del self.documents[document_id]
        self.chunks.pop(document_id, None)
        for c in self.checks.values():  # ON DELETE SET NULL: history survives
            if str(c["document_id"]) == document_id:
                c["document_id"] = None
        return True

    def get_chunks(self, user_id, document_id):
        d = self.documents.get(document_id)
        return copy.deepcopy(self.chunks[document_id]) if d and d["user_id"] == user_id else []

    # ---- checks ----------------------------------------------------------------------------

    def create_check(self, user_id, *, document_id, document_name, question, answer,
                     grounded_score, counts, settings, latency_ms, claims):
        owned = document_id is not None and self.get_document(user_id, document_id) is not None
        check = {
            "id": uuid.uuid4(), "user_id": user_id,
            "document_id": uuid.UUID(document_id) if owned else None,
            "document_name": document_name, "question": question, "answer": answer,
            "grounded_score": grounded_score, "supported_count": counts["supported"],
            "contradicted_count": counts["contradicted"], "not_found_count": counts["not_found"],
            "settings": settings, "latency_ms": latency_ms, "created_at": self._now(),
        }
        self.checks[str(check["id"])] = check
        self.claims[str(check["id"])] = [
            {"claim_index": c["index"], **{k: v for k, v in c.items() if k != "index"}}
            for c in copy.deepcopy(claims)
        ]
        return dict(check)

    def list_checks(self, user_id, limit, offset):
        rows = sorted((c for c in self.checks.values() if c["user_id"] == user_id),
                      key=lambda c: c["created_at"], reverse=True)
        page = [{**c, "answer_preview": c["answer"][:160]} for c in rows[offset : offset + limit]]
        return page, len(rows)

    def get_check(self, user_id, check_id):
        c = self.checks.get(check_id)
        if not c or c["user_id"] != user_id:
            return None
        return dict(c), sorted(self.claims[check_id], key=lambda x: x["claim_index"])

    def delete_check(self, user_id, check_id):
        c = self.checks.get(check_id)
        if not c or c["user_id"] != user_id:
            return False
        del self.checks[check_id]
        self.claims.pop(check_id, None)
        return True
