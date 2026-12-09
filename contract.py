"""server(Spring) 형식 변환. 기준: Backend README 6절 "서버 ↔ AI 데이터 형식", ai/dto/*.java.

AI 내부는 snake_case·한글 enum 값을 그대로 쓰고, server와 주고받을 때만 여기서 바꾼다.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from llm.extract import ExtractResult
from schema import CallResult, CallStatus, EmergencyType, Patient, Severity

# server EmergencyCategory 이름
CATEGORY = {
    EmergencyType.CARDIAC_ARREST.value: "CARDIAC_ARREST",
    EmergencyType.MAJOR_TRAUMA.value: "SEVERE_TRAUMA",
    EmergencyType.MI.value: "MI",
    EmergencyType.STROKE.value: "STROKE",
    EmergencyType.OTHER.value: "OTHER",
}
# shortcut: AI 중증도 3단계를 KTAS 1~3에 대응시킨 임시값(4·5 안 씀), 실제 KTAS 판정 규칙이 생기면 교체
KTAS = {Severity.CRITICAL.value: 1, Severity.SEVERE.value: 2, Severity.MILD.value: 3}
# server가 콜백으로 받는 4종. 발신 중·취소·직접 전화는 server가 먼저 정한 상태라 보내지 않는다
CALLBACK_RESULTS = {"ACCEPTED", "REJECTED", "DOCTOR_CHECKING", "NO_ANSWER"}
_RENAME = {"cpr": "cprInProgress"}   # server PatientRecord 필드명


def _camel(key: str) -> str:
    if key in _RENAME:
        return _RENAME[key]
    head, *rest = key.split("_")
    return head + "".join(w.title() for w in rest)


def _snake(key: str) -> str:
    for snake, camel in _RENAME.items():
        if key == camel:
            return snake
    return "".join("_" + ch.lower() if ch.isupper() else ch for ch in key)


def extract_response(r: ExtractResult) -> dict[str, Any]:
    """POST /extract 응답 (server ExtractResponse)."""
    p = r.patient
    return {
        "ktasLevel": KTAS.get(p.severity or "", 2),
        "category": CATEGORY.get(p.emergency_type or "", "OTHER"),
        "warnings": r.warnings,
        "items": {_camel(k): v for k, v in p.to_dict().items()},
        "missing": [_camel(k) for k in r.missing],
        "questions": r.questions,       # server DTO에는 없어 무시되지만 되묻기 문장을 잃지 않게 남김
    }


def patient_from_script(script: dict[str, Any]) -> Patient:
    """POST /call 의 script(camelCase) → Patient. vitalSigns는 JSON 문자열 또는 객체."""
    d = {_snake(k): v for k, v in script.items() if k not in ("ktasLevel", "category", "vitalSigns")}
    vitals = script.get("vitalSigns")
    if isinstance(vitals, str):
        try:
            vitals = json.loads(vitals)
        except ValueError:
            vitals = None
    if isinstance(vitals, dict):
        d.update({_snake(k): v for k, v in vitals.items()})
    p = Patient.from_dict(d)
    ktas = script.get("ktasLevel")
    # KTAS 4·5는 경증, 값이 없거나 이상하면 낮춰 잡지 않도록 중증
    p.severity = next((s for s, k in KTAS.items() if k == ktas),
                      Severity.MILD.value if ktas in (4, 5) else Severity.SEVERE.value)
    p.emergency_type = next((t for t, c in CATEGORY.items() if c == script.get("category")), None)
    return p


def callback_body(call_id: int, r: CallResult) -> Optional[dict[str, Any]]:
    """AI → server POST /internal/ai/call-result 본문. 보낼 상태가 아니면 None."""
    result = CallStatus(r.status).name
    if result not in CALLBACK_RESULTS:
        return None
    return {"callId": call_id, "result": result, "transcript": r.transcript, "recordingUrl": None}
