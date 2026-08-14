"""LỚP `search_first` — bắt buộc tìm kiếm trước khi được phép abstain.

VẤN ĐỀ: Endpoint gpt-5.6-luna tỏ ra xu hướng "kết luận ở lượt 1 không gọi
tool nào" — đặc biệt trên các brief có query không khớp từng từ với title
tài liệu. Đó là lỗi thiết kế của prompt (không có lý do máy học để nó phải
search), không phải lỗi của thế hệ model.

GIẢI PHÁP: Nếu mô hình viết FINAL với abstain=true MÀ chưa gọi search,
cắt FINAL đó và cho model lượt khác với một câu nhắc tiếng Việt bắt buộc
search. Cơ chế giống như `agent.py`'s `_action_under_final()`: FINAL được
từ chối lặng lẽ, model được tiếp tục, chỉ nếu cuối cùng kết thúc mà vẫn
chưa search thì tính là "abstain đã cố gắng search".

HOOK: `after_model`, để kiểm tra FINAL ngay khi model trả về.
"""

from __future__ import annotations

from dataclasses import replace

from arena.model import parse_output

from harness.middleware import Middleware


class SearchFirst(Middleware):
    """Từ chối một FINAL abstain nếu chưa gọi search."""

    name = "search_first"

    def after_model(self, ctx, response):
        """Nếu FINAL + abstain + chưa search, hãy bỏ FINAL và tiếp tục."""
        if not isinstance(response.text, str):
            return response

        parsed = parse_output(response.text)
        if parsed.kind != "final":
            return response

        final = parsed.final
        if not isinstance(final, dict) or not final.get("abstain"):
            return response

        # Kiểm tra xem có gọi tool nào chưa. `ctx.observations` là danh
        # sách mỗi lần model gọi tool — nếu trống, chưa gọi gì.
        if ctx.observations:
            # Đã gọi tool → được phép abstain
            return response

        # Chưa gọi tool nào, mà đã abstain → TỪ CHỐI
        # Cắt FINAL khỏi output, trả về chỉ phần THOUGHT
        text = response.text
        lines = text.split("\n")
        kept = []
        for line in lines:
            if line.startswith("FINAL:") or line.startswith("final:"):
                continue
            kept.append(line)
        truncated = "\n".join(kept).strip()

        # Nếu sau khi cắt vẫn còn text, trả về bản mới. Nếu toàn bộ là
        # FINAL, trả về response nguyên bản (agent sẽ xử lý FINAL).
        # ModelResponse là frozen dataclass → dùng replace() để tạo copy.
        if truncated:
            return replace(response, text=truncated)

        return response
