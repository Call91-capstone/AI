"""server(Spring) 형식 변환. 기준: Backend README 6절 "서버 ↔ AI 데이터 형식", ai/dto/*.java.

AI 내부는 snake_case·한글 enum 값을 그대로 쓰고, server와 주고받을 때만 여기서 바꾼다.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from llm.extract import ExtractResult, severity_of
from schema import CallResult, CallStatus, EmergencyType, Patient, Severity

# server EmergencyCategory 이름
CATEGORY = {
    EmergencyType.CARDIAC_ARREST.value: "CARDIAC_ARREST",
    EmergencyType.MAJOR_TRAUMA.value: "SEVERE_TRAUMA",
    EmergencyType.MI.value: "MI",
    EmergencyType.STROKE.value: "STROKE",
    EmergencyType.OTHER.value: "OTHER",
}
# server가 콜백으로 받는 4종. 발신 중·취소·직접 전화는 server가 먼저 정한 상태라 보내지 않는다
CALLBACK_RESULTS = {"ACCEPTED", "REJECTED", "DOCTOR_CHECKING", "CONFIRMING", "NO_ANSWER"}   # CONFIRMING: 앱에 "수락 확인 중" 표시 (12/14 결정)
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
        "ktasLevel": p.ktas,            # 대원이 말한 값만, 없으면 null → 앱에서 대원이 고른다 (12/15 피드백)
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
    ktas = ktas if type(ktas) is int else None     # 목록이 오면 dict 조회가 TypeError, true는 1로 읽힘
    # KTAS 3~5는 경증, 값이 없거나 이상하면 낮춰 잡지 않도록 중증
    p.ktas = ktas if ktas in (1, 2, 3, 4, 5) else None
    p.severity = severity_of(p.ktas)
    p.emergency_type = next((t for t, c in CATEGORY.items() if c == script.get("category")), None)
    return p


def callback_body(call_id: int, r: CallResult) -> Optional[dict[str, Any]]:
    """AI → server POST /internal/ai/call-result 본문. 보낼 상태가 아니면 None."""
    result = CallStatus(r.status).name
    if result not in CALLBACK_RESULTS:
        return None
    return {"callId": call_id, "result": result, "transcript": r.transcript, "recordingUrl": None,
            "acceptor": r.acceptor, "spokenScript": r.spoken_script}   # 12/15 판단 기록용 (TOSS 20-1)
