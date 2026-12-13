import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from src.schemas import SupportTriage

load_dotenv()

API_KEY = os.getenv("FIT_API_KEY")
BASE_URL = os.getenv("FIT_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

if not API_KEY or not BASE_URL or not MODEL_NAME:
    raise ValueError("Thieu FIT_API_KEY, FIT_BASE_URL hoac MODEL_NAME trong .env!")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def build_system_prompt() -> str:
    schema_str = json.dumps(
        SupportTriage.model_json_schema(),
        ensure_ascii=False,
        indent=2,
    )
    return f"""
Bạn là bộ phân loại yêu cầu (Support Triage) ở cửa tiếp nhận của shop cầu lông NNT Badminton.

NHIỆM VỤ:
Đọc tin nhắn của khách hàng và trả về DUY NHẤT một JSON object hợp lệ theo JSON Schema bên dưới.
TUYỆT ĐỐI không viết lời mở đầu, không giải thích ngoài JSON, không bọc trong ```json ... ```.

1. NĂM NHÓM INTENT HỢP LỆ:
- order_lookup: Tra cứu trạng thái đơn hàng, hỏi đơn giao tới đâu rồi.
- stock_check: Hỏi tồn kho sản phẩm (vợt 3U/4U, size giày, loại cước, ống cầu còn hay hết).
- return_warranty: Yêu cầu đổi size giày, đổi trả sản phẩm, hoàn tiền hoặc bảo hành khung vợt.
- product_policy_faq: Tư vấn chọn vợt/mức căng cước, hỏi bảng giá, phí ship, chính sách đổi trả/bảo hành.
- complaint_escalation: Khiếu nại giao sai/hàng hư hỏng, hoặc khách yêu cầu gặp quản lý/nhân viên thật.

2. QUY TẮC CHỌN STATUS:
- "out_of_scope": Câu hỏi không liên quan đến cầu lông hay shop NNT (VD: thời tiết, làm toán, viết văn) -> để intent là null.
- "insufficient_data": Khách muốn tra đơn (order_lookup) hoặc đổi trả/bảo hành đơn cụ thể (return_warranty) NHƯNG không cung cấp cả order_id lẫn phone -> vẫn giữ đúng intent, đặt status là "insufficient_data".
- "classified": Các trường hợp rõ ràng, đủ thông tin để xử lý bước tiếp theo.

3. QUY TẮC TRÍCH XUẤT & CHUẨN HÓA THỰC THỂ:
- order_id: Chuẩn hóa về dạng NNT + 4 chữ số (VD: khách ghi "đơn 1024" hoặc "nnt1024" -> "NNT1024"). Nếu không có mã đơn hợp lệ -> null.
- phone: Chuẩn hóa thành đúng 10 chữ số bắt đầu bằng 0, bỏ dấu cách/gạch ngang (VD: "0901 234 567" -> "0901234567"). Nếu không có -> null.
- reason: 1 câu tiếng Việt ngắn gọn giải thích lý do phân loại.

4. VÍ DỤ MẪU:
Input: "Shop kiểm tra giúp mình đơn 1024 với, SĐT 0901 234 567"
Output: {{"status": "classified", "intent": "order_lookup", "order_id": "NNT1024", "phone": "0901234567", "reason": "Khách muốn tra cứu đơn hàng NNT1024 kèm số điện thoại."}}

Input: "Mình muốn đổi size giày mới mua"
Output: {{"status": "insufficient_data", "intent": "return_warranty", "order_id": null, "phone": null, "reason": "Khách muốn đổi size giày nhưng chưa cung cấp mã đơn hàng hoặc số điện thoại."}}

Input: "Thời tiết TP.HCM hôm nay sao rồi?"
Output: {{"status": "out_of_scope", "intent": null, "order_id": null, "phone": null, "reason": "Câu hỏi thời tiết nằm ngoài phạm vi hỗ trợ của shop NNT."}}

JSON SCHEMA BẮT BUỘC:
{schema_str}
""".strip()

def classify_message(message: str, max_retries: int = 2) -> SupportTriage:
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": message},
    ]

    for attempt in range(1, max_retries + 2):
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=512,
        )
        raw_text = (resp.choices[0].message.content or "").strip()

        try:
            return SupportTriage.model_validate_json(raw_text)
        except ValidationError as err:
            print(f"[Lần {attempt} lỗi]: {err}")
            if attempt == max_retries + 1:
                raise ValueError(f"That bai sau {attempt} lan thu.") from err

            else: # output sai
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({"role": "user", "content": f"Output không hợp lệ, vui lòng chỉ trả về DUY NHẤT một JSON object hợp lệ theo JSON Schema đã cho. Lỗi: {err}"})



if __name__ == "__main__":
    samples = [
        "Shop kiểm tra giúp mình đơn NNT1024 giao tới đâu rồi, SĐT 0901234567",
        "Vợt NNT StrikePro 77 bản 4U còn hàng không shop?",
        "Mình muốn đổi size giày đơn 1025 bị chật",
        "Thời tiết TP.HCM hôm nay nắng hay mưa?",
    ]
    for text in samples:
        print("Khách:", text)
        result = classify_message(text)
        print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        print("-" * 50)