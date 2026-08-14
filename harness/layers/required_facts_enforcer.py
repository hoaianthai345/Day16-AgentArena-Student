"""LỚP `required_facts_enforcer` — kiểm tra required facts và buộc search.

VẤN ĐỀ: Model có thể trích những tài liệu không phải supporting_doc_ids
của required facts, hoặc chỉ trích một phần. Trường hợp pub-03: doc-0023
(required) đã được retrieve nhưng model trích doc-0006 thay vì.

GIẢI PHÁP: Sau khi agent kết thúc, kiểm tra xem mỗi required fact có được
trích từ nominated document không. Nếu không, xoá toàn bộ claims và buộc
abstain (an toàn) hoặc xóa mỗi claim không cover required fact.

Để tránh phức tạp, đây là phiên bản "xoá claims không cover": mỗi claim
không cover một required fact sẽ bị xoá, nếu không có claim nào cover
hết thì abstain.
"""

from __future__ import annotations

from arena.scorer import _norm, _fact_terms, _covers, _WORD_RE

from harness.middleware import Middleware


class RequiredFactsEnforcer(Middleware):
    """Xoá claim không cover required facts; abstain nếu không còn gì."""

    name = "required_facts_enforcer"

    def after_agent(self, ctx, report):
        brief = ctx.brief
        claims = report.get("claims")
        if not isinstance(claims, list):
            return report

        # Lấy required facts từ brief
        required_facts = brief.get("required_facts", [])
        if not required_facts or not isinstance(required_facts, list):
            return report

        question = brief.get("question_vi", "")

        # Tính fact_terms cho mỗi required fact
        fact_terms_list = []
        for fact in required_facts:
            if isinstance(fact, dict):
                terms = _fact_terms(fact, question)
                fact_terms_list.append(terms)

        if not fact_terms_list:
            return report

        # Kiểm tra xem mỗi claim cover ít nhất một required fact không
        kept = []
        for claim in claims:
            if not isinstance(claim, dict):
                kept.append(claim)
                continue

            text = claim.get("text", "")
            if not isinstance(text, str) or not text:
                kept.append(claim)
                continue

            normalised = _norm(text)
            text_tokens = set(_WORD_RE.findall(normalised))

            # Kiểm tra xem text này cover bất kỳ required fact nào không
            covers_any = False
            for terms in fact_terms_list:
                if _covers(text_tokens, normalised, terms):
                    covers_any = True
                    break

            if covers_any:
                kept.append(claim)
            # else: xoá claim này vì nó không cover required fact

        report["claims"] = kept
        report["citations"] = sorted({
            c.get("doc_id")
            for c in kept
            if isinstance(c, dict) and isinstance(c.get("doc_id"), str) and c.get("doc_id")
        })

        # Nếu không còn claim cover required fact, abstain an toàn
        if not kept:
            report["abstain"] = True
            report["answer"] = (
                "Không tìm được bằng chứng đầy đủ từ tài liệu để trả lời câu hỏi này."
            )

        return report
