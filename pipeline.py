"""AI 음성 통합 파이프라인 (CLAUDE.md 3절).

[입력] 구급대원 음성 → (잡음 제거) STT → LLM 추출·분류 → 되묻기
[발신] 확인된 환자 데이터 → 대본 → TTS → 묶음 호출
[응답] 간호사 음성 → STT → LLM 분류 → 상태 갱신 → server 통보
STT·LLM·TTS는 입력과 발신 양쪽에서 같은 인스턴스를 재사용한다 (get_stt/get_tts/get_client 캐시).
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import urllib.request
import uuid
from typing import Optional

from call import Dispatcher, SimulatedChannel
from contract import callback_body
from llm.extract import STT_HINTS, ExtractResult, extract
from llm.classify import classify_confirm, classify_rules
from llm.script import CANCEL_OPENING, build_link_sms
from schema import CallResult, CallStatus, Hospital, Patient
from stt import get_stt


_HALLUCINATION = re.compile(r"다음\s*영상|영상\s*에서\s*만나|시청\s*(?:해|하)|구독|다음에\s*(?:또\s*)?만나요|(?:MBC|KBS|SBS)\s*뉴스|이\s*시각\s*세계|^\s*감사합니다[.!]?\s*$")

# 간호사가 못 들어서 되묻는 말: 대답이 아니므로 방금 한 말을 다시 들려준다
_ASK_AGAIN = re.compile(r"(?:네|예|뭐라고요|뭐라구요|여보세요|네\s*뭐라고요|죄송한데요|다시\s*(?:한\s*번\s*)?말씀해\s*주세요)\s*\?+[\s.]*|"
                        r".*다시\s*(?:한\s*번\s*)?(?:말씀|얘기)해\s*주(?:세요|시겠어요)\??[\s.]*")

_DECISION_URL = re.compile(r"https?://[\x21-\x7e]{1,300}")   # 문자에 아무 글이나 실려 나가지 않게 (보이는 ASCII만)
_NOT_A_NAME = re.compile(r"(?:(?:네|예|넵|아|음|알겠습니다|알겠어요|감사합니다|잠시만요|잠깐만요)[\s.,!~]*)+")

_outbox: "queue.Queue[dict]" = queue.Queue()


def _sender() -> None:
    # 스레드 하나가 순서대로 보낸다: 의사 확인 중 → 수락 순서가 뒤집히면 server 상태 전이가 거부된다
    while True:
        body = _outbox.get()
        for attempt in range(3):     # server가 잠깐 죽어도 수락 결과를 잃지 않게 재시도
            try:
                req = urllib.request.Request(os.environ["SERVER_CALLBACK_URL"],   # 예: http://localhost:8080/internal/ai/call-result
                                             data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                             headers={"Content-Type": "application/json"}, method="POST")
                urllib.request.urlopen(req, timeout=5).close()
                break
            except Exception as e:
                print(f"[server 통보 실패 {attempt + 1}/3] callId={body.get('callId')} {body.get('result')}: {e}")
                time.sleep(1 + attempt)


def _post_to_server(body: dict) -> None:
    """server(Spring) POST /internal/ai/call-result 로 통화 결과 전달. SERVER_CALLBACK_URL 미설정 시 생략."""
    if os.getenv("SERVER_CALLBACK_URL"):
        _outbox.put(body)


threading.Thread(target=_sender, daemon=True).start()


class VoicePipeline:
    def __init__(self):
        real = None
        if os.getenv("KAT_API_KEY"):   # 한국AI통신: ALLOWED_PHONES 의 sim: 아닌 번호만 실제로 건다
            from call.kat_channel import KatChannel
            real = KatChannel(on_audio=self._phone_audio, on_answered=self._phone_answered)
        self.channel = SimulatedChannel(real)
        self.incidents: dict[str, Dispatcher] = {}   # 시뮬레이션용 묶음 호출 (server 미연동)
        self.calls: dict[int, Dispatcher] = {}        # server callId → 병원 1곳 통화
        self.lock = threading.Lock()

    # ----- 입력 -----
    def intake_text(self, text: str, base: Optional[Patient] = None) -> ExtractResult:
        return extract(text, base=base)

    def intake_audio(self, audio: bytes, base: Optional[Patient] = None) -> tuple[str, ExtractResult]:
        text = get_stt().transcribe(audio, hints=STT_HINTS)
        return text, extract(text, base=base)

    # ----- 발신 -----
    def start_incident(self, patient: Patient, hospitals: list[Hospital]) -> Dispatcher:
        incident_id = uuid.uuid4().hex[:8]
        d = Dispatcher(incident_id, patient, hospitals, self.channel)
        with self.lock:
            self.incidents[incident_id] = d
            d.start(time.time())
        return d

    # ----- server 형식: 병원 1곳 = callId 1개. 묶음·확대·선택은 server가 한다 -----
    def start_call(self, call_id: int, phone: str, patient: Patient, decision_url: Optional[str] = None,
                   eta_min: Optional[float] = None) -> Dispatcher:
        """이미 있는 callId면 다시 걸지 않는다(server 재시도 대비). 허용 안 된 번호는 PermissionError."""
        def notify(_incident_id: str, r: CallResult) -> None:
            body = callback_body(call_id, r)
            if body:
                _post_to_server(body)

        with self.lock:
            if call_id in self.calls:
                return self.calls[call_id]
            # 병원 식별자 = 전화번호: 시뮬레이션 폰은 /sim/inbox/{번호}를 받는다
            d = Dispatcher(f"call-{call_id}", patient, [Hospital(phone, phone, phone, eta_min)], self.channel, on_event=notify)
            d.start(time.time())
            self.calls[call_id] = d
        # 12/15 피드백 3순위: 전화와 함께 링크 문자 (누르면 환자 요약·위험도·수락/거절, 누른 사람 기록은 Backend)
        if decision_url and _DECISION_URL.fullmatch(decision_url):
            try:
                self.channel.send_sms(d.incident_id, d.calls[0].hospital, build_link_sms(patient, decision_url))
            except Exception as e:   # 문자가 안 가도 전화는 계속 (예외 내용에 링크 토큰이 있을 수 있어 종류만)
                print(f"[문자 링크 실패] call-{call_id}: {type(e).__name__}")
        elif decision_url:
            print(f"[문자 링크 무시] call-{call_id}: 링크 형식이 아님")
        return d

    def respond_call(self, call_id: int, text: Optional[str]) -> CallResult:
        with self.lock:
            d = self.calls[call_id]
            return d.on_response(d.calls[0].hospital.hospital_id, text, time.time())

    def cancel_call(self, call_id: int) -> bool:
        """server가 취소(직접 전화·다른 병원 선택·전체 취소). server가 이미 상태를 바꿨으므로 콜백은 보내지 않는다."""
        with self.lock:
            d = self.calls.get(call_id)
            if d is None:
                return False
            c = d.calls[0]
            if c.status in (CallStatus.REJECTED.value, CallStatus.NO_ANSWER.value, CallStatus.CANCELLED.value):
                return True              # 이미 끝난 통화: 결과를 덮어쓰지 않는다
            if c.status == CallStatus.DIALING.value:
                self.channel.hang_up(d.incident_id, c.hospital)
            elif c.status in (CallStatus.DOCTOR_CHECKING.value, CallStatus.CONFIRMING.value, CallStatus.ACCEPTED.value):
                # shortcut: 취소 사유를 server가 안 보내 "다른 병원 확정" 문구 하나로 알림, 직접 전화 사유가 필요하면 cancel 본문에 reason 추가
                self.channel.dial(d.incident_id, c.hospital, CANCEL_OPENING)
            c.status = CallStatus.CANCELLED.value   # 이후 tick·늦은 응답은 ACTIVE가 아니라 무시된다
            c.asking_acceptor = False
            return True

    # ----- 응답 -----
    def respond_text(self, incident_id: str, hospital_id: str, text: Optional[str]) -> CallResult:
        with self.lock:
            return self.incidents[incident_id].on_response(hospital_id, text, time.time())

    def respond_audio(self, incident_id: str, hospital_id: str, audio: bytes) -> CallResult:
        text = self.transcribe_response(audio)
        if not text:                 # 못 알아들음: 상태를 바꾸지 않는다 (잡음 한 조각에 무응답 처리되지 않게)
            with self.lock:
                return self.incidents[incident_id]._get(hospital_id).result(time.time())
        return self.respond_text(incident_id, hospital_id, text)

    @staticmethod
    def transcribe_response(audio: bytes) -> str:
        # "네·아니요"는 힌트에 넣지 않는다: 조용한 구간에서 힌트 말을 지어내면 '네'가 잘못된 수락이 된다
        text = get_stt().transcribe(audio, hints="수용, 가능, 불가, 병상, 당직, 의사 선생님 확인", strict=True)
        # Whisper가 애매한 소리에서 지어내는 유튜브 자막 문장은 '못 알아들음'으로 (12/14 실제 전화: 무응답 처리돼 끊김)
        return "" if _HALLUCINATION.search(text) else text

    # ----- 실제 전화 채널에서 오는 것 -----
    def _dispatcher(self, incident_id: str) -> Optional[Dispatcher]:
        if incident_id.startswith("call-"):
            return self.calls.get(int(incident_id[5:]))
        return self.incidents.get(incident_id)

    def _phone_audio(self, incident_id: str, hospital_id: str, wav: bytes, guess: bool = False):
        """간호사 대답 음성 → CallResult. 못 알아들으면 None, 되물으면 "repeat" (둘 다 상태 그대로).

        guess=False: 규칙으로 뜻을 모르는 말은 판단하지 않고 None → 다시 묻는다.
        (12/15 시연 준비: 팀원의 "네"를 Whisper가 "고맙습니다"로 적었고 LLM이 무응답으로 판단해 끊음)
        다시 묻기를 다 쓴 마지막 대답만 guess=True 로 LLM까지 써서 판단한다.
        """
        text = self.transcribe_response(wav)
        print(f"[실제 전화] {incident_id} 간호사: {text!r}")
        if not text:
            return None
        if _ASK_AGAIN.fullmatch(text.strip()):   # 12/14 동시 통화: "네?"를 LLM이 무응답으로 판단해 끊음
            return "repeat"
        with self.lock:
            d = self._dispatcher(incident_id)
            if d is None:            # 없는 통화: 세션이 예외를 받고 끊는다 (못 알아들음 None 과 구분)
                raise LookupError(f"모르는 통화 {incident_id}")
            c = d._get(hospital_id)
            if c.asking_acceptor:
                # 성함·직책은 들은 그대로 기록하되, "네·알겠습니다"만 있으면 이름이 아니니 다시 묻는다 (기록이 분쟁 근거)
                if _NOT_A_NAME.fullmatch(text.strip()) and not guess:
                    return None
                return d.on_response(hospital_id, text, time.time())
            if c.status == CallStatus.CONFIRMING.value:
                understood = classify_confirm(text).confidence > 0      # 네 / 아니요 / 잠시만
            else:
                understood = classify_rules(text) is not None
            if not understood and not guess:
                print(f"[실제 전화] {incident_id} 뜻을 모르는 말 → 다시 묻기")
                if c.status == CallStatus.CONFIRMING.value:
                    # 다시 물으니 확정 대답 제한 시간도 새로 센다 (12/15 MeloTTS: 질문 4.6초 + 되묻기 6.2초로
                    # 20초가 지나 '의사 확인 중'으로 바뀌고, 다음 "네"가 첫 대답으로 처리돼 확정 질문이 또 나감)
                    c.updated_at = time.time()
                return None
            return d.on_response(hospital_id, text, time.time())

    def _phone_answered(self, incident_id: str, hospital_id: str, hold_sec: float = 0.0) -> None:
        """무응답 시간을 지금(+hold_sec)부터 다시 센다. hold_sec: 대본을 준비·재생하는 동안 무응답으로 끊지 않게."""
        with self.lock:
            d = self._dispatcher(incident_id)
            if d:
                d.on_answered(hospital_id, time.time() + hold_sec)

    def tick_all(self) -> None:
        now = time.time()
        with self.lock:
            for d in [*self.incidents.values(), *self.calls.values()]:
                try:
                    d.tick(now)
                except Exception as e:   # 한 통화의 오류로 전체 타임아웃 처리가 멈추지 않게
                    print(f"[tick 실패] {d.incident_id}: {e}")
