from __future__ import annotations

from harness.middleware import Middleware

JOINER = " và "

EVIDENCE_GUIDANCE = (
    "Every claim must be a verbatim single line from a fully fetched document and "
    "must cite that same document's doc_id. Never fuse text from different sources; "
    "when sources conflict, quote each separately and set abstain=true."
)


class Critic(Middleware):
    """Xóa fabrication; tách claim ghép; abstain khi thiếu căn cứ."""

    name = "critic"

    def before_model(self, ctx, messages):
        if not ctx.observations or ctx.corpus is None:
            return messages
        latest = ctx.observations[-1]
        if not any(doc.body in latest for doc in ctx.corpus.docs):
            return messages
        return messages + [{"role": "system", "content": EVIDENCE_GUIDANCE}]

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list):
            return report

        observed = ctx.observed_text

        def supports_line(doc, text: str) -> bool:
            return any(text in line for line in doc.body.splitlines())

        def source_docs(text: str):
            if ctx.corpus is None:
                return []
            return [
                doc
                for doc in ctx.corpus.docs
                if doc.body in observed and supports_line(doc, text)
            ]

        def split_fused(text: str):
            """Tìm vị trí ' và ' sao cho hai nửa thuộc hai doc khác nhau."""
            offset = 0

            while True:
                pos = text.find(JOINER, offset)
                if pos < 0:
                    return None

                left = text[:pos]
                right = text[pos + len(JOINER):]

                if left and right and ctx.saw(left) and ctx.saw(right):
                    left_docs = source_docs(left)
                    right_docs = source_docs(right)

                    for left_doc in left_docs:
                        for right_doc in right_docs:
                            if left_doc.doc_id != right_doc.doc_id:
                                return (
                                    left,
                                    left_doc.doc_id,
                                    right,
                                    right_doc.doc_id,
                                )

                offset = pos + len(JOINER)

        kept = []
        split_any = False

        for claim in claims:
            if not isinstance(claim, dict):
                continue

            text = claim.get("text")
            if not isinstance(text, str) or not text:
                continue

            # Evidence có thật: giữ nguyên claim text.
            if ctx.saw(text):
                kept.append(claim)
                continue

            # Không có nguyên câu trong evidence: thử case contradiction bị ghép.
            split = split_fused(text)
            if split is None:
                # Fabrication: xóa claim.
                continue

            left, left_id, right, right_id = split

            left_claim = dict(claim)
            left_claim["text"] = left
            left_claim["doc_id"] = left_id

            right_claim = dict(claim)
            right_claim["text"] = right
            right_claim["doc_id"] = right_id

            kept.extend([left_claim, right_claim])
            split_any = True

        report["claims"] = kept
        report["citations"] = sorted(
            {
                claim.get("doc_id")
                for claim in kept
                if isinstance(claim, dict)
                and isinstance(claim.get("doc_id"), str)
            }
        )

        # Claim ghép từ hai nguồn mâu thuẫn: không tự chọn một phía.
        if split_any:
            report["abstain"] = True

        # Không còn claim nào có căn cứ.
        if not kept:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            report["answer"] = (
                "Không đủ căn cứ từ các tài liệu đã quan sát để trả lời."
            )

        return report
