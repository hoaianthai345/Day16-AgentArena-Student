from __future__ import annotations

import json

from harness.middleware import Middleware


SEARCH_GUIDANCE = (
    "Search results are snippets, not citable evidence. Select the document whose "
    "title matches the question, then call fetch_doc with that exact doc_id. Create "
    "claims only after reading the complete document."
)


class CitationChecker(Middleware):
    """Giữ nguyên claim text và chỉ sửa doc_id khi citation bị gắn sai."""

    name = "citation_checker"

    def before_model(self, ctx, messages):
        if not ctx.observations:
            return messages
        latest = ctx.observations[-1]
        try:
            payload = json.loads(latest)
        except (TypeError, ValueError):
            return messages
        if not isinstance(payload, list) or not any(
            isinstance(item, dict) and isinstance(item.get("doc_id"), str)
            for item in payload
        ):
            return messages
        return messages + [{"role": "system", "content": SEARCH_GUIDANCE}]

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or ctx.corpus is None:
            return report

        observed = ctx.observed_text

        def supports_line(doc, text: str) -> bool:
            return any(text in line for line in doc.body.splitlines())

        for claim in claims:
            if not isinstance(claim, dict):
                continue

            text = claim.get("text")
            if not isinstance(text, str) or not text:
                continue

            doc_id = claim.get("doc_id")
            cited = ctx.corpus.get(doc_id) if isinstance(doc_id, str) else None

            # Citation hiện tại đã đúng: không sửa gì.
            if cited is not None and supports_line(cited, text):
                continue

            # Chỉ re-attribute về tài liệu đã thực sự được quan sát đầy đủ.
            source = next(
                (
                    doc
                    for doc in ctx.corpus.docs
                    if doc.body in observed and supports_line(doc, text)
                ),
                None,
            )

            if source is not None:
                # TUYỆT ĐỐI không sửa claim["text"].
                claim["doc_id"] = source.doc_id

        report["citations"] = sorted(
            {
                claim.get("doc_id")
                for claim in claims
                if isinstance(claim, dict)
                and isinstance(claim.get("doc_id"), str)
            }
        )
        return report
