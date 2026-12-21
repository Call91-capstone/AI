"""한국AI통신 실제 전화 채널 (12/14 실제 전화 시험 후 추가).

- .env 에 KAT_API_KEY 가 있고, 병원 번호가 sim: 이 아닐 때만 쓴다 (SimulatedChannel 이 넘겨줌).
- ⚠ ALLOWED_PHONES 에 있는 번호(팀원 폰)만 건다. 실제 병원 번호 금지.
- SDK 는 별도 스레드의 asyncio 루프에서 돈다. Dispatcher 는 락을 잡은 채 dial() 을 부르므로
  dial()·hang_up() 은 일을 예약만 하고 바로 돌아온다.
- 간호사 대답은 0.6초 조용하면 끝으로 보고, 음성 그대로 pipeline 에 넘긴다 (STT·분류는 pipeline).
"""
from __future__ import annotations

import asyncio
import io
import os
import subprocess
import tempfile
import threading
import time
import re
from collections import OrderedDict
from concurrent.futures import Future
from typing import Callable, Optional

import logging

import numpy as np
import soundfile as sf

from call.dispatcher import RING_TIMEOUT_SEC
from llm.script import ACCEPTOR_QUESTION, CANCEL_OPENING, CONFIRM_QUESTION, OPENING
from schema import CallResult, CallStatus, Hospital
from tts import get_tts

logging.getLogger("koreaaitel").setLevel(logging.INFO)   # SDK 발신·연결 시점 기록 (원인 추적용)
logging.basicConfig(format="%(asctime)s %(name)s %(message)s")
MAX_CALL_SEC = 90          # 한 통화 최대 길이 (체험판 발신 10분 보호)
END_SILENCE_SEC = 0.6
ACCEPTOR_SILENCE_SEC = 1.2   # 성함·직책은 "이름은 ○○이고 … 간호사"처럼 중간에 쉰다 (12/15 시험: 직책이 잘림)
PRE_ROLL_SEC = 0.3      # 이만큼 조용하면 대답 끝 (12/14 사용자 결정: 0.8 → 0.6)
SPEECH_LEVEL = 300         # 말소리로 볼 평균 진폭 (PCM16). 12/14 휴대폰 1통으로 맞춤, 소음 많은 병원은 재조정
CLOSING = {
    CallStatus.ACCEPTED.value: "감사합니다. 구급대가 곧 연락드리겠습니다.",   # 확정 안내는 ACCEPTOR_QUESTION 에서 이미 함
    CallStatus.DOCTOR_CHECKING.value: "알겠습니다. 확인되시면 말씀해 주세요.",
}
CLOSING_OTHER = "알겠습니다. 감사합니다."
CALLBACK_SUFFIX = "#취소안내"  # 취소 안내 전용 통화 키 (병원 id 에 붙여 원래 통화와 구분)
REASK = "잘 못 들었습니다. 다시 한 번 말씀해 주세요."
REASK_CONFIRM = "잘 못 들었습니다. 네, 아니요로 다시 말씀해 주세요."
# 12/15 사용자 요청: 확정 질문 뒤 안내 부분은 빠르게 (질문 자체는 또박또박)
FAST_TAILS = ("네, 아니요로 답해 주세요.", "네, 아니요로 다시 말씀해 주세요.")
FAST_SPEED = 1.5           # MeloTTS 기본 TTS_SPEED 1.1 대비
REASK_ACCEPTOR = "잘 못 들었습니다. 성함과 직책을 다시 말씀해 주세요."
MAX_REASK = 2              # 못 알아들었을 때 다시 묻는 횟수 (기침·잡음에 계속 묻지 않게)


def _digits(phone: str) -> str:
    return phone.replace("-", "").replace(" ", "")


def _trim(pcm: np.ndarray, sr: int) -> np.ndarray:
    """앞뒤 무음을 0.1초만 남기고 자른다.

    MeloTTS 는 끝에 약 0.8초 무음이 붙는다. 말하는 동안(+0.3초)은 대답을 듣지 않으므로, 질문이 끝난 줄 알고 바로
    "네"라고 하면 앞부분이 잘려 "에"로 인식됐다 (12/15 실제 전화).
    """
    loud = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 0.02 * max(1, int(np.abs(pcm.astype(np.int32)).max())))
    if loud.size == 0:
        return pcm
    pad = sr // 10
    return pcm[max(0, loud[0] - pad):loud[-1] + pad]


def sentences(text: str) -> list[str]:
    """말할 단위. 대본을 문장으로 나눠 첫 문장이 준비되는 대로 말하기 시작한다 (12/15: 33.7초 대본 합성에 약 11초)."""
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


_audio_cache: "OrderedDict[str, Future]" = OrderedDict()
_audio_lock = threading.Lock()


def phone_audio(text: str) -> bytes:
    """문장 → 8kHz μ-law (전화망 형식). 같은 문장을 동시에 부르면 합성은 한 번만 (미리 합성과 재생이 겹칠 때)."""
    with _audio_lock:
        fut = _audio_cache.get(text)
        mine = fut is None
        if mine:
            fut = _audio_cache[text] = Future()
            while len(_audio_cache) > 256:
                _audio_cache.popitem(last=False)
        else:
            _audio_cache.move_to_end(text)
    if mine:
        try:
            fut.set_result(_synthesize(text))
        except BaseException as e:   # 어떤 실패든 기다리는 쪽이 영원히 멈추지 않게 알린다
            with _audio_lock:
                if _audio_cache.get(text) is fut:
                    del _audio_cache[text]   # 실패는 저장하지 않는다: 다음에 다시 합성
            fut.set_exception(e)
            raise
    return fut.result()


phone_audio.cache_clear = lambda: _audio_cache.clear()   # 테스트용


def _synthesize(text: str) -> bytes:
    from koreaaitel.agent._audio import pcm16_to_ulaw, resample_pcm16

    tts = get_tts()
    if tts.media_type == "audio/wav":
        # 12/15 사용자 요청: "네, 아니요로 답해 주세요"는 빠르게 ("확정할까요?"는 다른 문장이라 또박또박)
        pcm, sr = sf.read(io.BytesIO(tts.synthesize(text, FAST_SPEED if text in FAST_TAILS else None)), dtype="int16")
        pcm = _trim(pcm[:, 0] if pcm.ndim > 1 else pcm, sr)   # 앞뒤 0.1초씩 남김 → 문장 사이 0.2초 쉼
        return pcm16_to_ulaw(resample_pcm16(pcm.tobytes(), from_rate=sr, to_rate=8000))
    # shortcut: TTS_BACKEND=text 면 맥 기본 음성(say)으로 대신 읽는다. 맥 전용, H100 에서는 TTS_BACKEND=melo
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["say", "-v", "Yuna", "-o", f"{d}/a.aiff", text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@8000", "-c", "1", f"{d}/a.aiff", f"{d}/a.wav"], check=True)
        pcm, _ = sf.read(f"{d}/a.wav", dtype="int16")
    return pcm16_to_ulaw(pcm.tobytes())


def warm_up() -> None:
    """고정 문장을 미리 합성해 둔다 (MeloTTS 첫 합성은 모델 준비로 수십 초)."""
    t0, failed = time.monotonic(), 0
    for text in (OPENING, CONFIRM_QUESTION, ACCEPTOR_QUESTION, CANCEL_OPENING, REASK, REASK_CONFIRM, REASK_ACCEPTOR,
                 CLOSING_OTHER, *CLOSING.values()):
        try:
            for part in sentences(text):
                phone_audio(part)
        except Exception as e:   # 하나 실패해도 나머지는 준비 (그 문장은 통화 때 다시 합성)
            failed += 1
            print(f"[TTS 준비] 실패 {type(e).__name__}: {text[:15]}", flush=True)
    print(f"[TTS 준비] 끝 {time.monotonic() - t0:.1f}초, 실패 {failed}", flush=True)


def _wav(pcm16: bytes) -> bytes:
    pad = np.zeros(4000, dtype=np.int16)   # 앞뒤 0.5초 무음: 짧은 "네"만 있으면 Whisper가 말을 지어낸다
    buf = io.BytesIO()
    sf.write(buf, np.concatenate([pad, np.frombuffer(pcm16, dtype=np.int16), pad]), 8000, format="WAV", subtype="PCM_16")
    data = buf.getvalue()
    if os.getenv("KAT_DEBUG_DIR"):          # 원인 추적용 녹음 저장 (개인정보: 레포 밖 폴더만, 커밋 금지)
        path = os.path.join(os.environ["KAT_DEBUG_DIR"], f"utt-{time.strftime('%H%M%S')}-{len(pcm16) // 16}ms.wav")
        with open(path, "wb") as f:
            f.write(data)
        print(f"[실제 전화] 대답 녹음 저장 {os.path.basename(path)}", flush=True)
    return data


class _CallSession:
    """KATAgent 가 통화마다 만드는 세션: 소리 재생, 대답 끊기, 결과에 따라 끊기."""

    def __init__(self, channel: "KatChannel"):
        self.ch = channel
        self.key: Optional[tuple[str, str]] = None
        self.call = None
        self.play_end = 0.0          # 보낸 음성이 다 나가는 시각
        self.busy_until = 0.0        # 우리 음성이 나가는 동안 들어온 소리는 무시 (스피커 메아리 방지)
        self.buf = bytearray()
        self.pre = bytearray()        # 말 시작 직전 0.3초: "네"의 약한 첫소리가 잘리지 않게
        self.speaking = False
        self.silence = 0
        self.done = False
        self.closing = False
        self.guard_task: Optional[asyncio.Task] = None
        self.run_task: Optional[asyncio.Task] = None
        self.reasked = 0              # 단계(첫 대답 / 확정 질문)마다 따로 센다
        self.acceptor_wait = False     # 수락 확정 뒤 "성함과 직책" 질문을 보냈고 그 대답을 기다리는 중
        self.last_said = ""
        self.status: Optional[str] = None
        self.listening = False        # 대본을 틀기 전 소리("여보세요", 전화 받는 "네")는 대답으로 보지 않는다
        self.lock = asyncio.Lock()
        self.ended = asyncio.Event()  # stop() 끝남 (취소 안내를 다시 걸기 전에 기다림)
        self.heard = asyncio.Event()  # 상대 쪽 소리(무음 포함)가 처음 들어옴 = 음성 통로가 열림
        self.t0 = time.monotonic()

    # ----- Session Protocol (koreaaitel.agent.pipeline.Session) -----
    async def prewarm(self) -> None: ...

    async def attach(self, call) -> None:
        await self.start(call)

    async def feed_dtmf(self, digits: str) -> None: ...

    def get_telemetry(self):
        return None

    async def start(self, call) -> None:
        self.call = call
        for _ in range(40):          # agent.call() 이 돌려준 callId 를 등록하기 전에 연결될 수 있다
            meta = self.ch.placed.get(call.call_id)
            if meta:
                break
            await asyncio.sleep(0.05)
        else:
            print(f"[실제 전화] 모르는 통화 {call.call_id} → 끊음")
            await call.hangup()
            return
        self.key, script = meta
        self._log("연결됨 (받음)")
        if self.key in self.ch.cancelled:   # 받기 전에 취소·직접 전화됨
            await call.hangup()
            return
        self.ch.live[self.key] = self
        self.ch.answered.add(self.key)
        self.guard_task = asyncio.create_task(self._guard())
        # SDK 는 start() 가 끝나야 음성 통로(media WS)를 연다 → 여기서 기다리면 통로가 안 열려 무음 후 끊긴다 (12/14)
        self.run_task = asyncio.create_task(self._open(script))

    async def _open(self, script: str) -> None:
        self.t0 = time.monotonic()
        try:
            try:                      # 통로가 열려 상대 쪽 소리(무음 포함)가 들어온 뒤 대본을 튼다
                await asyncio.wait_for(self.heard.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
            if self.done:             # 기다리는 동안 취소·끊김
                return
            callback = self.key[1].endswith(CALLBACK_SUFFIX)   # 취소 안내 전용 통화 (Dispatcher 에 없는 키)
            if not callback:
                # 받았으니 대본 준비·재생이 끝날 때까지 무응답으로 끊지 않는다 (12/15: 대본 합성 8.7초 + 대본 33.7초가
                # 발신 뒤 40초 무응답 제한을 넘어 "수용 가능합니다"가 무응답 처리됨). 대본이 끝나면 아래에서 다시 센다
                # 붙잡는 시간은 (통화 최대 90초 - 무응답 40초): 도중에 끊겨도 받은 뒤 90초면 무응답으로 정리된다
                await asyncio.to_thread(self.ch.on_answered, *self.key, MAX_CALL_SEC - RING_TIMEOUT_SEC)
            if callback:              # 취소 안내 전용 통화: 말하고 끊기, 대답은 듣지 않는다
                self._log("취소 안내 재생")
                await self.say_and_hangup(script)
                return
            self._log(f"대본 재생 시작 (소리 들어옴: {self.heard.is_set()})")
            await self.say(script)
            self.listening = True     # 이후 소리는 대본이 끝난 뒤(busy_until)부터 대답으로 받는다
            await asyncio.sleep(max(0.0, self.busy_until - time.monotonic()))
            if not self.done:         # 대본이 끝난 뒤부터 무응답 시간을 센다
                await asyncio.to_thread(self.ch.on_answered, *self.key)
        except asyncio.CancelledError:
            raise
        except Exception as e:        # 대본을 못 틀면 무음으로 90초 과금되지 않게 바로 끊는다
            self._log(f"대본 재생 실패 → 끊음: {e!r}")
            self.done = True
            await self.call.hangup()

    async def stop(self) -> None:
        self.done = True
        self.ended.set()
        for task in (self.guard_task, self.run_task):
            if task and task is not asyncio.current_task():
                task.cancel()
        if self.call:
            self.ch.placed.pop(self.call.call_id, None)
        if self.key:
            self.ch.outgoing.pop(self.key, None)
            if self.ch.live.get(self.key) is self:
                del self.ch.live[self.key]

    async def feed_audio(self, audio: bytes, timestamp: int) -> None:
        from koreaaitel.agent._audio import ulaw_to_pcm16

        if not self.heard.is_set():
            self.heard.set()
            self._log("상대 소리 처음 들어옴")
        if self.done or not self.listening or time.monotonic() < self.busy_until:
            return
        pcm = ulaw_to_pcm16(audio)
        if float(np.abs(np.frombuffer(pcm, dtype=np.int16)).mean()) > SPEECH_LEVEL:
            self.speaking, self.silence = True, 0
        elif self.speaking:
            self.silence += len(audio)
        if not self.speaking:
            self.pre = (self.pre + pcm)[-int(16000 * PRE_ROLL_SEC):]   # PCM16 8kHz = 16000바이트/초
        elif not self.buf:
            self.buf += self.pre
        if self.speaking:
            self.buf += pcm
            end = ACCEPTOR_SILENCE_SEC if self.status == CallStatus.ACCEPTED.value else END_SILENCE_SEC
            if self.silence >= 8000 * end:
                utter, self.buf, self.speaking, self.silence = bytes(self.buf), bytearray(), False, 0
                asyncio.create_task(self._on_utterance(utter))

    # ----- 내부 -----
    def _log(self, msg: str) -> None:
        print(f"[실제 전화 +{time.monotonic() - self.t0:.1f}초] {self.key and self.key[0]} {msg}", flush=True)

    async def say(self, text: str) -> None:
        if text not in (REASK, REASK_CONFIRM, REASK_ACCEPTOR):
            self.last_said = text     # 되물으면 다시 들려줄 말 (대본 / 확정 질문)
        total = 0.0
        # 말하는 중(다음 문장 합성 대기 포함)에는 들어온 소리를 대답으로 받지 않는다. 다 보낸 뒤 실제 재생 끝 + 0.3초로
        self.busy_until = float("inf")
        try:
            for part in sentences(text):   # 다음 문장은 앞 문장이 나가는 동안 합성 (합성이 말보다 약 3배 빠름)
                ulaw = await asyncio.to_thread(phone_audio, part)
                self.play_end = max(self.play_end, time.monotonic()) + len(ulaw) / 8000
                await self.call.send_audio(ulaw)   # SDK 는 큐에 넣고 바로 돌아온다 → play_end 로 재생 끝을 계산
                total += len(ulaw) / 8000
        finally:                       # 도중에 실패해도 다시 듣는다
            self.busy_until = max(self.play_end, time.monotonic()) + 0.3
        self._log(f"말함 {total:.1f}초: {text[:20]}")

    async def say_and_hangup(self, text: str) -> None:
        if self.closing:             # 결과 안내와 취소 안내가 겹쳐도 한 번만
            return
        self.done = self.closing = True
        try:
            await self.say(text)
            await asyncio.sleep(max(0.0, self.busy_until - time.monotonic()) + 0.5)
        finally:                     # 안내 재생이 실패해도 끊는다 (과금 방지)
            await self.call.hangup()

    async def _on_utterance(self, pcm16: bytes) -> None:
        async with self.lock:        # 대답 순서대로 처리 (첫 대답 → 확정 대답)
            if self.done:
                return
            try:
                # 다시 묻기를 다 썼으면 마지막 대답은 LLM까지 써서라도 판단한다
                r: Optional[CallResult] = await asyncio.to_thread(
                    self.ch.on_audio, *self.key, _wav(pcm16), self.reasked >= MAX_REASK)
            except Exception as e:   # 처리 실패로 통화가 멈춘 채 남지 않게 끊는다 (상태는 Dispatcher 타임아웃이 정리)
                print(f"[실제 전화] 대답 처리 실패 {self.key}: {e}")
                await self.say_and_hangup(CLOSING_OTHER)
                return
            if r is None or r == "repeat":   # 못 알아들음 → 다시 묻기 / 되물음("네?") → 방금 한 말 다시
                if self.reasked >= MAX_REASK and self.status == CallStatus.ACCEPTED.value:
                    await self.say_and_hangup(CLOSING[self.status])   # 수락자를 끝내 못 들어도 수락은 유효: 인사하고 끊는다
                    return
                if self.reasked < MAX_REASK:
                    self.reasked += 1
                    if r == "repeat" and self.last_said:
                        await self.say(self.last_said)
                    else:
                        await self.say({CallStatus.CONFIRMING.value: REASK_CONFIRM,
                                        CallStatus.ACCEPTED.value: REASK_ACCEPTOR}.get(self.status, REASK))
                return
            if r.status != self.status:
                self.status, self.reasked = r.status, 0
            if r.status == CallStatus.CONFIRMING.value:
                return               # 확정 질문은 Dispatcher 가 dial() 로 보냄
            if r.status == CallStatus.ACCEPTED.value and self.acceptor_wait:
                self.acceptor_wait = False
                return               # "성함과 직책" 질문도 Dispatcher 가 dial() 로 보냄 → 다음 대답을 듣고 인사
            if r.status == CallStatus.DOCTOR_CHECKING.value:
                await self.say(CLOSING[r.status])   # 의사 확인 동안 통화를 열어 둔다 (최대 MAX_CALL_SEC)
            elif r.status != CallStatus.CANCELLED.value:   # 취소는 Dispatcher 가 취소 안내를 보낸다
                await self.say_and_hangup(CLOSING.get(r.status, CLOSING_OTHER))

    async def _guard(self) -> None:
        await asyncio.sleep(MAX_CALL_SEC)
        print(f"[실제 전화] {MAX_CALL_SEC}초 → 끊음 {self.key}")
        self.done = True
        await self.call.hangup()     # 이미 끊긴 통화면 무해


class KatChannel:
    """PhoneChannel 구현. on_audio(incident_id, hospital_id, wav) → CallResult|None, on_answered(incident_id, hospital_id)."""

    def __init__(self, on_audio: Callable[[str, str, bytes], Optional[CallResult]],
                 on_answered: Callable[..., None]):
        self.on_audio, self.on_answered = on_audio, on_answered
        self.prefetching: set[asyncio.Task] = set()   # 미리 합성 태스크 (참조를 잡아 둬야 중간에 사라지지 않음)
        self.placed: dict[str, tuple[tuple[str, str], str]] = {}   # KAT callId → (통화 키, 대본)
        self.outgoing: dict[tuple[str, str], object] = {}          # 통화 키 → 받기 전 CallSession
        self.live: dict[tuple[str, str], _CallSession] = {}        # 통화 키 → 연결된 세션
        self.cancelled: set[tuple[str, str]] = set()                # 취소·직접 전화된 통화 키 (발신 중 경쟁 대비)
        self.dialed: set[tuple[str, str]] = set()                   # 한 번 건 통화 키: 같은 병원에 다시 걸지 않는다
        self.answered: set[tuple[str, str]] = set()                 # 받은 적 있는 통화 키 (취소 안내를 다시 걸 대상)
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="kat").start()
        self.agent = None
        self.sms = None
        self.sms_lock = threading.Lock()
        self.connecting = asyncio.Lock()   # 동시 발신 첫 통화: 연결 준비 전에 걸면 409 (12/14 세 통 중 한 통 실패)

    def _run(self, coro) -> None:
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        fut.add_done_callback(lambda f: f.exception() and print(f"[실제 전화 오류] {f.exception()!r}"))

    @staticmethod
    def _prefetch(script: str) -> None:
        for part in sentences(script):
            try:
                phone_audio(part)
            except Exception:    # 실패한 문장은 재생 때 say 가 다시 합성. 나머지 문장은 계속 준비
                continue

    async def _place(self, key: tuple[str, str], phone: str, script: str) -> None:
        # 대본을 울리는 동안 문장별로 미리 합성해 둔다 (12/15: 받고 4초 뒤에 대본이 나옴). 받으면 say 가
        # 같은 문장을 부르고, 진행 중이면 그 합성을 기다린다 → 받자마자 첫 문장부터 나간다
        task = asyncio.create_task(asyncio.to_thread(self._prefetch, script))
        self.prefetching.add(task)
        task.add_done_callback(self.prefetching.discard)
        async with self.connecting:
            if self.agent is None:
                from koreaaitel.agent import KATAgent  # 지연 import: KAT 를 안 쓰면 SDK 설치 불필요

                agent = KATAgent(from_=_digits(os.environ["KAT_FROM"]),
                                 session_factory=lambda: _CallSession(self), prewarm_enabled=False)
                await agent.connect()                       # 블로킹하지 않는다: 등록 완료는 따로 기다림
                await asyncio.wait_for(agent._control_ws.wait_connected(), timeout=10)
                self.agent = agent
        cs = await self.agent.call(phone, timeout=30)
        self.placed[cs.call_id] = (key, script)
        self.outgoing[key] = cs
        if key in self.cancelled:    # agent.call() 기다리는 동안 취소됨
            await self._hang_up(key, None)
            return
        print(f"[실제 전화] 발신 {key} → {phone[:3]}****{phone[-4:]}")

    async def _cancel(self, key: tuple[str, str], phone: str) -> None:
        self.cancelled.add(key)
        s = self.live.get(key)
        if s and not s.done:
            await s.say_and_hangup(CANCEL_OPENING)
        elif key in self.outgoing and s is None and key not in self.answered:   # 아직 안 받은 통화: 끊기만
            await self.outgoing.pop(key).hangup()
        elif key in self.answered:
            # 수락 확정 뒤 이미 끊은 병원: 계속 환자를 기다리지 않게 다시 걸어 취소를 알린다 (12/14 실제 전화)
            cb = (key[0], key[1] + CALLBACK_SUFFIX)
            if cb in self.dialed:                 # 서버 재시도·중복 취소에 두 번 걸지 않는다
                return
            self.dialed.add(cb)
            if s is not None:                     # 마무리 말·끊기가 끝난 뒤 걸어야 통화 중으로 안 막힌다
                try:
                    await asyncio.wait_for(s.ended.wait(), timeout=15)
                except asyncio.TimeoutError:
                    pass
            await self._place(cb, phone, CANCEL_OPENING)

    async def _hang_up(self, key: tuple[str, str], text: Optional[str]) -> None:
        self.cancelled.add(key)
        s = self.live.get(key)
        if s:
            await (s.say_and_hangup(text) if text else s.call.hangup())
        elif key in self.outgoing:   # 아직 안 받은 통화
            await self.outgoing.pop(key).hangup()

    # ----- PhoneChannel -----
    def dial(self, incident_id: str, hospital: Hospital, script: str) -> None:
        key = (incident_id, hospital.hospital_id)
        s = self.live.get(key)
        if script == CANCEL_OPENING:          # 다른 병원 확정: 통화 중이면 안내 후 끊기, 이미 끊었으면 다시 걸어 안내
            self._run(self._cancel(key, _digits(hospital.phone)))
        elif s:                               # 통화 중 추가 말 (확정 질문, 수락자 질문)
            if script == ACCEPTOR_QUESTION:
                s.acceptor_wait = True
            self._run(s.say(script))
        elif script == ACCEPTOR_QUESTION:     # 이미 끊긴 통화: 새로 걸지 않고, Dispatcher 가 기다리지 않게 알린다
            raise RuntimeError("통화가 끊겨 수락자를 묻지 못함")
        elif key not in self.dialed and script != CONFIRM_QUESTION:   # 끊긴 통화에 확정 질문으로 새로 걸지 않는다
            self.dialed.add(key)
            self._run(self._place(key, _digits(hospital.phone), script))

    def hang_up(self, incident_id: str, hospital: Hospital) -> None:
        self._run(self._hang_up((incident_id, hospital.hospital_id), None))

    def send_sms(self, incident_id: str, hospital: Hospital, text: str) -> None:
        """한국AI통신 문자. 건당 요금이 들어 KAT_SMS=1 일 때만 보낸다 (번호 허용 확인은 SimulatedChannel 이 먼저 함)."""
        if os.environ.get("KAT_SMS") != "1":
            print(f"[실제 문자] 꺼짐(KAT_SMS) → 안 보냄 {incident_id} ({len(text)}자)")   # 본문은 환자 정보라 찍지 않는다
            return
        if not os.environ.get("KAT_FROM"):
            print(f"[실제 문자] KAT_FROM(발신 번호)이 없어 안 보냄 {incident_id}")
            return
        self._run(asyncio.to_thread(self._send_sms_now, incident_id, _digits(hospital.phone), text))

    def _send_sms_now(self, incident_id: str, to: str, text: str) -> None:
        from koreaaitel import KAT   # 지연 import

        with self.sms_lock:           # 문자는 스레드풀에서 동시에 나갈 수 있다
            if self.sms is None:
                self.sms = KAT()      # KAT_API_KEY, KAT_ACCOUNT_ID
        self.sms.messages.create(to=to, from_=_digits(os.environ["KAT_FROM"]), body=text)   # 90바이트 넘으면 자동 LMS
        print(f"[실제 문자] 보냄 {incident_id} → {to[:3]}****{to[-4:]}")
