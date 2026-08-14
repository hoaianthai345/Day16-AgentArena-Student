"""LỚP `nominated_docs_enforcer` — ép retrieve nominated docs.

VẤN ĐỀ: pub-03 + pub-09 không retrieve supporting docs của required_facts.
pub-03: doc-0023 có nominated nhưng model trích doc-0006
pub-09: doc-0101 có nominated nhưng model không retrieve

GIẢI PHÁP: Nếu model kết luận (FINAL) mà còn chưa retrieve tất cả
nominated docs, cắt FINAL → buộc search.

Khác với deep_search: chỉ check nominated_doc_ids, không check claims cover.
"""

from __future__ import annotations

from dataclasses import replace

from arena.model import parse_output

from harness.middleware import Middleware


class NominatedDocsEnforcer(Middleware):
    """Ép retrieve nominated supporting docs trước khi kết luận."""

    name = "nominated_docs_enforcer"

    def __init__(self) -> None:
        super().__init__()
        self.requery_attempted = False

    def before_agent(self, ctx) -> None:
        self.requery_attempted = False

    def after_model(self, ctx, response):
        """Nếu FINAL sớm (lần đầu) mà chưa cite nominated docs → buộc search."""
        if not isinstance(response.text, str):
            return response

        # Chỉ enforce nếu model chưa gọi tool nào (first turn)
        # Nếu đã gọi tool (có observation), để model tự quyết định
        if ctx.observations:
            # Model đã search rồi → đừng ép thêm
            return response

        parsed = parse_output(response.text)
        if parsed.kind != "final":
            return response

        final = parsed.final
        if not isinstance(final, dict):
            return response

        brief = ctx.brief
        required_facts = brief.get("required_facts", [])
        if not required_facts or not isinstance(required_facts, list):
            return response

        # Lấy nominated doc_ids
        nominated = set()
        for fact in required_facts:
            if isinstance(fact, dict):
                doc_ids = fact.get("supporting_doc_ids", [])
                if isinstance(doc_ids, list):
                    nominated.update(d for d in doc_ids if isinstance(d, str))

        if not nominated:
            # Không có nominated docs
            return response

        # Kiểm tra xem claims có cite nominated docs không
        cited = set()
        claims = final.get("claims", [])
        if isinstance(claims, list):
            for claim in claims:
                if isinstance(claim, dict):
                    doc_id = claim.get("doc_id")
                    if isinstance(doc_id, str):
                        cited.add(doc_id)

        # Nếu chưa cite nominated docs → buộc search
        if not (nominated & cited):
            # Cắt FINAL, buộc search
            text = response.text
            lines = text.split("\n")
            kept = []
            for line in lines:
                if line.startswith("FINAL:") or line.startswith("final:"):
                    continue
                kept.append(line)
            truncated = "\n".join(kept).strip()

            if truncated:
                return replace(response, text=truncated)

        return response
