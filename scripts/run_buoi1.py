"""Nhiệm vụ 05 (Lab Buổi 1): Chạy 3 câu hỏi mẫu (độ phức tạp thấp -> cao) và lưu vào runs/buoi1.txt."""

from __future__ import annotations

import argparse
import io
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

from src.agent import run_agent

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "runs" / "buoi1.txt"

SAMPLE_QUESTIONS = [
    (
        "CÂU 1 · Mức Thấp (1 Tool call — Tra cứu 1 đơn hàng)",
        "Shop kiểm tra giúp mình đơn NNT1024 giao tới đâu rồi, SĐT 0901234567.",
    ),
    (
        "CÂU 2 · Mức Trung Bình (Nhiều Tool call — Tra đơn + Kiểm tra 2 size giày còn/hết)",
        "Mình mới nhận giày đơn NNT1025 bị hơi chật, shop xem giúp mình đơn này và kiểm tra giày CourtGrip S1 còn size 42 hoặc size 43 không nhé?",
    ),
    (
        "CÂU 3 · Mức Cao (Đa bước, dùng tối đa Tool — 2 đơn có 1 đơn không tồn tại + kiểm tra combo 4 món có điều kiện dự phòng)",
        "Nhờ shop kiểm tra giúp mình 2 đơn NNT1026 và NNT9999 giao tới đâu rồi. "
        "Tiện thể mình muốn mua thêm combo mới gồm: vợt StrikePro 77 bản 3U (nếu hết thì xem giúp bản 4U), "
        "cước Snap-63 màu Vàng, quấn cán DryGrip màu Tím và balo CourtPack B1 — "
        "kiểm tra tồn kho và báo giá từng món giúp mình nhé!",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy 3 câu hỏi mẫu Lab Buổi 1 và lưu runs/buoi1.txt")
    parser.add_argument("--fake", action="store_true", help="Chạy ở chế độ offline (--fake)")
    parser.add_argument("--budget", type=int, default=6, help="Ngân sách bước tối đa mỗi câu")
    args = parser.parse_args()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()

    header = (
        f"NNT BADMINTON HELPDESK AGENT — LAB BUỔI 1 OUTPUT\n"
        f"Thời gian chạy: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Chế độ: {'fake (offline)' if args.fake else 'real LLM API'} | Budget: {args.budget} bước\n"
    )
    print(header)
    buffer.write(header + "\n")

    for idx, (label, query) in enumerate(SAMPLE_QUESTIONS, start=1):
        sep = "=" * 72
        block_head = f"{sep}\n{label}\nKhách: {query}\n{sep}"
        print(block_head)
        buffer.write(block_head + "\n")

        step_buf = io.StringIO()
        with redirect_stdout(step_buf):
            out = run_agent(query, budget=args.budget, fake=args.fake, verbose=True)

        step_log = step_buf.getvalue()
        final_block = (
            f"{step_log}\n"
            f"[Tổng kết] stop_reason={out['stop_reason']} | steps={out['steps']} "
            f"| tool_calls={len(out['tool_calls'])}\n"
            f"[Trả lời cuối]:\n{out['answer']}\n\n"
        )
        print(final_block)
        buffer.write(final_block)

        if not args.fake and idx < len(SAMPLE_QUESTIONS):
            time.sleep(2)

    OUTPUT_PATH.write_text(buffer.getvalue(), encoding="utf-8")
    print(f"Đã lưu toàn bộ output vào: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
