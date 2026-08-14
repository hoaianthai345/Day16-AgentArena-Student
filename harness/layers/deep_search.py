"""LỚP `deep_search` — buộc model search lại nếu missing required facts.

VẤN ĐỀ: Model kết luận mà chưa trích claim cover required_facts.
Ví dụ pub-03: doc-0023 có nominated, nhưng model trích doc-0006 → G=0.

GIẢI PHÁP: Nếu FINAL lập tức (chưa có observation) hoặc không đủ claims
cover required_facts, cắt FINAL và buộc model search.

HOOK: `after_model`, check xem claims cover required_facts chưa.
"""

from __future__ import annotations

from dataclasses import replace

from arena.model import parse_output
from arena.scorer import _norm, _fact_terms, _covers, _WORD_RE

from harness.middleware import Middleware


class DeepSearch(Middleware):
    """Cắt FINAL sớm nếu chưa cover required facts — buộc search tiếp."""

    name = "deep_search"

    def after_model(self, ctx, response):
        if not isinstance(response.text, str):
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

        question = brief.get("question_vi", "")

        # Kiểm tra xem claims đã cover hết required_facts chưa
        claims = final.get("claims", [])
        covered_count = 0

        for fact in required_facts:
            if not isinstance(fact, dict):
                continue

            terms = _fact_terms(fact, question)
            fact_covered = False

            if isinstance(claims, list):
                for claim in claims:
                    if not isinstance(claim, dict):
                        continue
                    text = claim.get("text", "")
                    if not isinstance(text, str):
                        continue

                    normalised = _norm(text)
                    tokens = set(_WORD_RE.findall(normalised))

                    if _covers(tokens, normalised, terms):
                        fact_covered = True
                        break

            if fact_covered:
                covered_count += 1

        # Nếu cover được hết → cho phép FINAL
        if covered_count >= len(required_facts):
            return response

        # Chưa cover hết → cắt FINAL, buộc search lại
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
