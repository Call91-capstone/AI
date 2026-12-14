"""간호사 응답(텍스트) → 수락 / 거절+사유 / 의사 확인 중 / 무응답.

규칙 기반을 먼저 돌리고, 애매하면(규칙이 못 잡으면) LLM에 묻는다.
수락은 문장 전체가 수락 표현일 때만 인정한다: "수용 가능한 병상이 없어요" → 거절.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from schema import CallStatus

from .client import get_client

# 번복·거절 사유 (CLAUDE.md 4절)
REJECT_REASONS = [
    # "병상은 있는데 의사가 없어요"를 병상 없음으로 착각하지 않도록 '없음'과 붙어 있을 때만
    ("병상 없음", r"(?:병상|자리|베드|침대)\s*(?:이|가|은|는|도)?\s*(?:없|부족|모자)|만실|꽉\s*찼|포화"),
    ("의사 부재", r"(?:의사|당직|선생님|교수님|전문의).{0,6}(?:없|부재|안\s*계|수술\s*중)|당직\s*없"),
    ("치료 역량 부족", r"(?:시술|수술|치료|처치).{0,6}(?:안\s*돼|불가|못\s*해|어려)|장비|역량|전문의"),
    ("다른 응급환자 처치 중", r"다른\s*환자|(?:중환|환자).{0,6}많|바빠|여유\s*없"),
]

_REJECT = (r"안\s*(?:돼|되|됩|될)|어렵|어려|힘들|불가|못\s*(?:받|해|하)|받기\s*어|거절|안\s*받|안\s*계|"
           r"없어요|없습니다|없네요|죄송|만실|꽉\s*찼|포화|"
           r"다른\s*(?:병원|데|곳)|(?:센터|병원)\s*(?:으로|로)\s*가세요|"
           r"곤란|수\s*(?:가|는)?\s*없|(?:오|보내|데려오)시?지\s*(?:마|말)|받지\s*(?:않|못)|"
           r"(?:상황|형편|여건)\s*(?:이|은)?\s*(?:아니|아닙|안\s)")
_CHECKING = r"확인\s*(?:해|하고|후|중|이\s*필요)|연락\s*드리|여쭤|물어\s*보|잠시만|잠깐만|기다려|다시\s*(?:연락|전화)|콜백|보고\s*(?:하고|드리)"
# 수락은 문장 전체가 아래 표현으로만 이루어질 때만 인정한다 (남는 말이 있으면 수락 아님).
# "소아만 받아요", "내일 외래로 오세요"처럼 한 단어로 뜻이 바뀌는 말을 금지 목록으로는 다 막을 수 없기 때문.
_ACCEPT = (r"(?:받을게요|받겠습니다|받아\s*드릴게요|받아\s*드리겠습니다|(?:수용|이송)\s*(?:하겠습니다|할게요)|"
           r"(?:(?:수용|이송)\s*)?가능(?:합니다|해요)|(?:환자(?:분)?\s*)?(?:보내|데려와)\s*주(?:세요|십시오)|데려오세요|"
           r"와\s*주세요|오세요|오시면\s*(?:됩니다|돼요)|오셔도\s*(?:됩니다|돼요))")
_YES = r"(?:네|예|넵|아|오케이)"
_FILLER = (_YES + r"|저희가|저희\s*(?:쪽|병원)?\s*(?:으로|로|한테)|저희|지금|바로|그럼|괜찮아요|확인\s*됐습니다|"
           r"문제\s*없(?:어요|습니다)|어렵지\s*않(?:아요|습니다)|자리\s*(?:하나\s*)?있(?:어요|습니다)|"
           r"(?:의사\s*)?선생님\s*오케이\s*하셨어요|환자\s*상태\s*보니까|볼\s*수\s*있겠네요|"
           r"소생실\s*비워\s*둘게요|도착하면\s*바로\s*소생실로|몇\s*분\s*걸려요\??")
_ACCEPT_FULL = re.compile(
    r"(?:(?:" + _FILLER + r")[\s.,!]*)*(?:" + _ACCEPT + r"|" + _YES + r"[\s.,!]*받아요)"
    r"[\s.,!]*(?:(?:" + _ACCEPT + r"|" + _FILLER + r")[\s.,!]*)*")


@dataclass
class ClassifyResult:
    status: str
    reject_reason: Optional[str] = None
    confidence: float = 1.0          # 규칙 1.0 / LLM 0.8 / 판단 불가 0.0

    def to_dict(self) -> dict:
        return {"status": self.status, "reject_reason": self.reject_reason, "confidence": self.confidence}


def _reject_reason(t: str) -> str:
    for reason, pat in REJECT_REASONS:
        if re.search(pat, t):
            return reason
    return "기타"


def classify_rules(text: Optional[str]) -> Optional[ClassifyResult]:
    if text is None or not text.strip():
        return ClassifyResult(CallStatus.NO_ANSWER.value)
    t = " ".join(text.split())     # 긴 공백에서 정규식이 느려지지 않게
    if _ACCEPT_FULL.fullmatch(t):     # 문장 전체 일치라 거절보다 먼저 봐도 안전 ("문제없어요 오세요")
        return ClassifyResult(CallStatus.ACCEPTED.value)
    # "네"만 한 대답: 수락 같음으로 보고 확정 질문을 다시 한다 (확정은 classify_confirm 이 따로 판단).
    # 12/14 실제 전화: '의사 확인 중'에서 "네"를 LLM이 무응답으로 판단해 받겠다는 병원을 놓침. "네?"(되묻기)는 제외
    if _CONFIRM_YES.fullmatch(t) or re.fullmatch(r"(?:뇌|내)[\s.,!]*", t):
        return ClassifyResult(CallStatus.ACCEPTED.value)
    if re.search(_REJECT, t):
        return ClassifyResult(CallStatus.REJECTED.value, _reject_reason(t))
    if re.search(_CHECKING, t):
        return ClassifyResult(CallStatus.DOCTOR_CHECKING.value)
    return None


ANSWERS = {s.value for s in (CallStatus.ACCEPTED, CallStatus.REJECTED,
                             CallStatus.DOCTOR_CHECKING, CallStatus.NO_ANSWER)}

LLM_SYSTEM = """너는 응급실 간호사의 전화 응답을 분류한다. JSON 하나만 출력한다.
{"status": "수락"|"거절"|"의사 확인 중"|"무응답",
 "reject_reason": "병상 없음"|"의사 부재"|"치료 역량 부족"|"다른 응급환자 처치 중"|"기타"|null}
확실하지 않으면 "의사 확인 중"으로 답한다 (수락으로 잘못 판단하는 것이 가장 위험하다)."""


_CONFIRM_YES = re.compile(r"(?:네|예|넵)(?:[\s.,!]*(?:네|예|맞습니다|맞아요|그렇습니다|확정(?:해\s*주세요|합니다|이요)?))*[\s.,!]*")
_CONFIRM_WAIT = r"아직|잠시만|잠깐만|확인\s*(?:해|하고|중)|기다려"
_CONFIRM_NO = r"아니|아뇨|안\s*(?:돼|되|됩)|못\s*받|어렵|취소|거절"


def classify_confirm(text: Optional[str]) -> ClassifyResult:
    """확정 질문("네/아니요로 답해 주세요")에 대한 대답. 규칙만 쓴다: LLM이 다시 수락 오판을 만들지 않게.

    '네'만 있는 대답만 수락. 애매하거나 대답이 없으면 확정하지 않고 '의사 확인 중'(구급대원 직접 확인 대상).
    """
    t = " ".join((text or "").split())
    if t and _CONFIRM_YES.fullmatch(t):
        return ClassifyResult(CallStatus.ACCEPTED.value)
    # 12/14 사용자 결정 (전화 음질 시험): 짧은 "네"를 Whisper가 "뇌·내"로 적음 → 그 한 글자만 있을 때 네.
    # "네 수용 가능합니다"처럼 네로 시작해 수락 말만 있는 문장도 네 (부정어가 끼면 _ACCEPT_FULL이 문장 전체와 안 맞음)
    if re.fullmatch(r"(?:뇌|내)[\s.,!]*", t) or (re.match(r"(?:네|예|넵)", t) and _ACCEPT_FULL.fullmatch(t)):
        return ClassifyResult(CallStatus.ACCEPTED.value)
    if re.search(_CONFIRM_WAIT, t):
        return ClassifyResult(CallStatus.DOCTOR_CHECKING.value)
    if re.search(_CONFIRM_NO, t) and not re.match(r"(?:네|예|넵)", t):   # "네 아니 맞아요"는 거절로 확정하지 않음
        return ClassifyResult(CallStatus.REJECTED.value, _reject_reason(t))
    return ClassifyResult(CallStatus.DOCTOR_CHECKING.value, None, 0.0)


def classify(text: Optional[str], use_llm: bool = True) -> ClassifyResult:
    r = classify_rules(text)
    if r is not None:
        return r
    client = get_client() if use_llm else None
    if client is not None:
        try:
            d = client.chat_json(LLM_SYSTEM, text or "")
            status = d.get("status")
            if status in ANSWERS:
                return ClassifyResult(status, d.get("reject_reason"), 0.8)
        except Exception:
            pass
    # 판단 불가 → 수락으로 오판하지 않도록 '의사 확인 중' 처리 후 재질문 대상
    return ClassifyResult(CallStatus.DOCTOR_CHECKING.value, None, 0.0)
