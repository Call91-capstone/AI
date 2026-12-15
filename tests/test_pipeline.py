"""표준 라이브러리 unittest — GPU·외부 패키지 없이 실행.

    cd AI && python -m unittest discover tests -v
"""
import os
import sys
import importlib.util
import time
import unittest
from unittest import mock
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("LLM_BASE_URL", None)          # 규칙 기반만 테스트
os.environ["ALLOWED_PHONES"] = "sim:"

from call import Dispatcher, SimulatedChannel  # noqa: E402
from llm.classify import classify, classify_confirm  # noqa: E402
from llm.extract import extract  # noqa: E402
from llm.korean_num import normalize_numbers  # noqa: E402
from llm.script import ACCEPTOR_QUESTION, CONFIRM_QUESTION, OPENING, build_script  # noqa: E402
from schema import Hospital  # noqa: E402

NOW = datetime(2026, 11, 9, 19, 25, tzinfo=timezone(timedelta(hours=9)))


class TestKoreanNumber(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(normalize_numbers("구십에 육십"), "90에 60")
        self.assertEqual(normalize_numbers("백이십에 팔십"), "120에 80")
        self.assertEqual(normalize_numbers("일흔 살"), "70 살")
        self.assertEqual(normalize_numbers("이 환자"), "이 환자")   # 일반 단어는 그대로


class TestExtract(unittest.TestCase):
    def test_cardiac_arrest(self):
        r = extract("KTAS 1, 70대 남자 의식 없고 CPR 5분째, 혈압 구십에 육십, 와파린 복용, 심장 스텐트 시술", now=NOW)
        p = r.patient
        self.assertEqual((p.age, p.sex, p.consciousness), (70, "M", "무반응"))
        self.assertEqual((p.cpr, p.cpr_minutes, p.blood_pressure), (True, 5, "90/60"))
        self.assertIn("와파린", p.medications)
        self.assertTrue(any("스텐트" in s for s in p.surgery_history))
        self.assertEqual((p.emergency_type, p.severity), ("심정지", "최중증"))
        self.assertEqual(p.onset_time, "2026-11-09T19:20+09:00")   # CPR 5분 전으로 추정
        self.assertIn("witnessed", r.missing)                       # 심정지 추가 항목 되묻기

    def test_stroke_and_followup(self):
        r = extract("65세 여자 오른쪽 편마비, 말이 어눌함, 30분 전 발생", now=NOW)
        self.assertEqual(r.patient.emergency_type, "뇌졸중")
        self.assertIn("medications", r.missing)
        r2 = extract("복용약은 없고 수술력도 없어요, 의식은 명료", base=r.patient, now=NOW)
        self.assertEqual(r2.patient.medications, ["없음"])
        self.assertEqual(r2.patient.consciousness, "명료")
        self.assertEqual(r2.patient.emergency_type, "뇌졸중")      # 기존 분류 유지
        self.assertNotIn("medications", r2.missing)

    def test_correction_and_abbrev(self):
        r = extract("60대, 아니 80대 남자 GCS 8 새츄 88 맥박 120 교통사고", now=NOW)
        p = r.patient
        self.assertEqual((p.age, p.gcs, p.spo2, p.pulse), (80, 8, 88, 120))
        self.assertEqual(p.emergency_type, "중증외상")

    def test_sanity(self):
        r = extract("50세 남자 흉통 혈압 900에 60", now=NOW)
        self.assertEqual(r.patient.emergency_type, "급성심근경색")
        self.assertTrue(any("혈압" in w for w in r.warnings))


class TestNews2Vitals(unittest.TestCase):
    def test_respiration_temperature_oxygen(self):
        # 12/15 피드백 2순위: NEWS2 위험도 색에 쓰는 항목. 말하지 않으면 비워 둔다
        cases = {
            "호흡수 24회, 체온 38.5도, 산소 5리터 투여 중": (24, 38.5, True),
            "RR 8 BT 35.0 룸에어": (8, 35.0, False),
            "30세 남자 장염, 38.5도 발열": (None, 38.5, None),
            "호흡 20 산소 없이": (20, None, False),
            "호흡 곤란, 산소포화도 88": (None, None, None),        # 포화도는 산소 투여가 아니다
            "30분 전 발생, 호흡 3분 정지": (None, None, None),     # 시간은 호흡수가 아니다
            # 12/15 검토: 숫자를 잘라 잡거나 부정을 놓치던 말
            "호흡 20분 전부터 힘들어함": (None, None, None),
            "호흡 120회": (None, None, None),
            "호흡 90/60": (None, None, None),
            "열 20분째, 열 30대 남자": (None, None, None),
            "산소 마스크 없이 이송": (None, None, False),
            "산소 5리터 투여 안함": (None, None, False),
            "산소 공급 중단": (None, None, False),
            "O2 sat 94": (None, None, None),
            "열 39도": (None, 39.0, None),
        }
        for text, want in cases.items():
            p = extract(text, now=NOW).patient
            self.assertEqual((p.respiratory_rate, p.temperature, p.oxygen), want, text)
        self.assertTrue(any("호흡수" in w for w in extract("호흡 95회", now=NOW).warnings))


class TestScriptAndClassify(unittest.TestCase):
    def test_script_opening(self):
        p = extract("케이타스 1단계, 70대 남자 의식 없고 CPR 5분째", now=NOW).patient
        s = build_script(p, eta_min=8)
        self.assertTrue(s.startswith(OPENING))
        self.assertIn("최중증 심정지", s[:60])                      # 첫 몇 초에 중증도
        self.assertIn("8분", s)
        self.assertNotIn("발생 시각", s)                            # CPR 5분째에서 계산한 시각은 겹치는 정보라 말하지 않음
        s = build_script(extract("60세 남자 흉통, 19시 10분부터 시작", now=NOW).patient)
        self.assertIn("발생 시각은 19시 10분", s)                    # 구급대원이 말한 시각은 그대로

    def test_classify(self):
        cases = {
            "네 보내주세요": ("수락", None),
            "지금 병상이 없어서 어렵습니다": ("거절", "병상 없음"),
            "신경외과 당직 선생님이 안 계세요, 죄송합니다": ("거절", "의사 부재"),
            "잠시만요, 선생님께 여쭤보고 다시 연락드릴게요": ("의사 확인 중", None),
            "": ("무응답", None),
            "수용 가능한 병상이 없어요": ("거절", "병상 없음"),
        }
        for text, (status, reason) in cases.items():
            r = classify(text, use_llm=False)
            self.assertEqual((r.status, r.reject_reason), (status, reason), text)

    def test_llm_bad_values_dropped(self):
        from unittest import mock
        bad = {"age": "70세", "blood_pressure": "null/80", "pulse": True, "sex": "남", "cpr": True,
               "medications": ["와파린", None], "emergency_type": "심장마비", "unknown": 1}
        client = mock.Mock(chat_json=mock.Mock(return_value=bad))
        with mock.patch.object(sys.modules["llm.extract"], "get_client", return_value=client):
            p = extract("환자 있음", now=NOW).patient
        self.assertEqual((p.age, p.blood_pressure, p.pulse, p.sex), (None, None, None, None))
        self.assertEqual((p.cpr, p.medications), (True, ["와파린"]))

    def test_llm_fills_only_gaps(self):
        from unittest import mock
        llm = {"blood_pressure": "90/60", "pulse": 80, "medications": ["와파린", "아스피린"]}
        client = mock.Mock(chat_json=mock.Mock(return_value=llm))
        with mock.patch.object(sys.modules["llm.extract"], "get_client", return_value=client):
            r = extract("70세 남자 혈압 900에 60 와파린 복용", now=NOW)
        self.assertEqual((r.patient.blood_pressure, r.patient.pulse), ("900/60", 80))   # 규칙 값 유지
        self.assertEqual(r.patient.medications, ["와파린", "아스피린"])                 # 목록은 합침
        self.assertTrue(r.warnings)                                                    # 재확인 경고 유지

    def test_classify_repeated_words_do_not_hang(self):
        for word in ("네", "네 ", "  가능합니다", "지금 "):   # STT가 같은 말을 반복 출력해도 멈추면 안 됨
            self.assertNotEqual(classify(word * 300 + "음", use_llm=False).status, "수락")


def _hospitals(n):
    return [Hospital(f"H{i:03d}", f"병원{i}", f"sim:{i}", eta_min=5 + i) for i in range(1, n + 1)]


class TestDispatcher(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.p = extract("KTAS 1 70대 남자 의식 없고 CPR 5분째", now=NOW).patient   # 최중증 (대원이 말한 KTAS)
        self.d = Dispatcher("T1", self.p, _hospitals(7), SimulatedChannel(),
                            on_event=lambda i, r: self.events.append(r))

    def statuses(self):
        return [c.status for c in self.d.calls]

    def test_answered_restarts_ring_timeout(self):
        d = self.d
        d.start(0)
        d.on_answered("H001", 25)                 # 실제 전화: 대본이 끝난 시점
        d.tick(41)
        self.assertEqual(self.statuses()[:3], ["발신 중", "무응답", "무응답"])
        d.tick(65)
        self.assertEqual(self.statuses()[0], "무응답")

    def test_real_number_goes_to_real_channel(self):
        class Fake:
            def __init__(self):
                self.calls = []

            def dial(self, *a):
                self.calls.append(a)

            def hang_up(self, *a): ...
            def send_sms(self, *a): ...

        real = Fake()
        hs = [Hospital("H001", "팀원폰", "010-0000-0000"), *_hospitals(2)[1:]]
        with mock.patch.dict(os.environ, {"ALLOWED_PHONES": "sim:,01000000000"}):
            Dispatcher("T2", self.p, hs, SimulatedChannel(real)).start(0)
            for bad in ("0522507000", "010000000001"):   # 허용 목록 밖 / 앞자리만 같은 번호
                with self.assertRaises(PermissionError):
                    SimulatedChannel(real).dial("T3", Hospital("X", "병원", bad), "대본")
        self.assertEqual([c[1].hospital_id for c in real.calls], ["H001"])

    def test_bare_yes_reasks_confirm(self):
        d = self.d
        d.start(0)
        d.on_response("H001", "선생님께 확인해보고 연락드릴게요", 5)    # 의사 확인 중
        d.channel.pop("H001")
        d.on_response("H001", "네", 20)                              # 12/14 실제 전화: 무응답이 되면 안 됨
        self.assertEqual(self.statuses()[0], "수락 확인 중")
        self.assertEqual(d.channel.pop("H001")[-1]["script"], CONFIRM_QUESTION)
        d.on_response("H001", "뇌", 25)
        self.assertEqual(d.confirmed, "H001")
        self.assertEqual(classify("네?", use_llm=False).status, "의사 확인 중")   # 되묻기는 수락 아님

    def test_whisper_hallucination_dropped(self):
        import pipeline

        for heard, want in [("다음 영상에서 만나요!", ""), ("시청해 주셔서 감사합니다.", ""),
                            ("이 시각 세계였습니다.", ""), ("감사합니다.", ""), ("네 감사합니다", "네 감사합니다"),
                            ("네", "네"), ("영상 검사가 안 돼서 어렵습니다", "영상 검사가 안 돼서 어렵습니다")]:
            with mock.patch.object(pipeline, "get_stt") as stt:
                stt.return_value.transcribe.return_value = heard
                self.assertEqual(pipeline.VoicePipeline.transcribe_response(b""), want)

    def test_strict_stt_drops_unsure_or_too_long(self):
        import threading
        from types import SimpleNamespace as NS

        import stt

        def run(segs, dur, strict=True):
            w = stt.WhisperSTT.__new__(stt.WhisperSTT)
            w.denoise, w.lock = False, threading.Lock()
            w.model = mock.Mock(transcribe=mock.Mock(return_value=(iter(segs), NS(duration_after_vad=dur))))
            with mock.patch("stt.denoise.load_audio", return_value=(None, 16000)):
                return w.transcribe(b"", strict=strict)

        seg = lambda t, lp=-0.3, ns=0.0, cr=0.5: NS(text=t, avg_logprob=lp, no_speech_prob=ns, compression_ratio=cr)
        self.assertEqual(run([seg("네", lp=-0.81)], 0.4), "네")                       # 12/14 전화 음질 "네"
        self.assertEqual(run([seg("다음 영상에서 만나요", ns=0.8)], 1.0), "")           # 말소리 아님
        self.assertEqual(run([seg("감사합니다", lp=-1.3)], 1.0), "")                   # 확신 낮음
        self.assertEqual(run([seg("이 시각 세계였습니다")], 0.4), "")                    # 0.4초에 9글자
        self.assertEqual(run([seg("수용 가능합니다")], 0.6), "수용 가능합니다")           # 빠르게 말한 진짜 대답
        self.assertEqual(run([seg("이 시각 세계였습니다")], 0.4, strict=False), "이 시각 세계였습니다")   # 구급대원 입력은 그대로

    def test_phone_ask_again_is_not_an_answer(self):
        import pipeline

        pipe = pipeline.VoicePipeline()
        for heard, want in [("네?", "repeat"), ("죄송한데 다시 한번 말씀해 주시겠어요?", "repeat"), ("", None)]:
            with mock.patch.object(pipeline.VoicePipeline, "transcribe_response", return_value=heard):
                self.assertEqual(pipe._phone_audio("call-1", "x", b""), want)   # 상태를 건드리지 않음

    def test_phone_unknown_words_reask_before_guessing(self):
        import pipeline

        pipe = pipeline.VoicePipeline()
        pipe.start_call(1, "sim:1", self.p)
        say = lambda heard, guess=False: mock.patch.object(pipeline.VoicePipeline, "transcribe_response", return_value=heard)
        with say("고맙습니다."):                    # 12/15: 팀원의 "네"를 이렇게 적음 → 판단하지 않고 다시 묻기
            self.assertIsNone(pipe._phone_audio("call-1", "sim:1", b""))
        self.assertEqual(pipe.calls[1].calls[0].status, "발신 중")
        with say("네"):
            self.assertEqual(pipe._phone_audio("call-1", "sim:1", b"").status, "수락 확인 중")
        with say("고맙습니다."):                    # 확정 질문 단계도 같음
            self.assertIsNone(pipe._phone_audio("call-1", "sim:1", b""))
        with say("고맙습니다."):                    # 다시 묻기를 다 쓴 마지막 대답은 판단 (확정은 안 됨)
            self.assertEqual(pipe._phone_audio("call-1", "sim:1", b"", True).status, "의사 확인 중")

    def test_answered_holds_ring_timeout_during_script(self):
        # 12/15: 받은 뒤 대본 합성·재생(42초)이 40초 무응답 제한을 넘어 "수용 가능합니다"가 무응답 처리됐다
        import pipeline

        pipe = pipeline.VoicePipeline()
        pipe.start_call(1, "sim:1", self.p)
        pipe._phone_answered("call-1", "sim:1", 50)          # 받음: 대본 끝날 때까지 붙잡기 (kat_channel 과 같은 값)
        pipe.calls[1].tick(time.time() + 60)
        self.assertEqual(pipe.calls[1].calls[0].status, "발신 중")
        pipe._phone_answered("call-1", "sim:1")              # 대본 끝: 지금부터 다시 센다
        pipe.calls[1].tick(time.time() + 41)
        self.assertEqual(pipe.calls[1].calls[0].status, "무응답")

    def test_reask_restarts_confirm_clock(self):
        # 12/15: 확정 질문 + 되묻기가 길어 20초가 지나면 '의사 확인 중'으로 바뀌고, 다음 "네"에 확정 질문이 또 나갔다
        import pipeline

        pipe = pipeline.VoicePipeline()
        pipe.start_call(1, "sim:1", self.p)
        say = lambda heard: mock.patch.object(pipeline.VoicePipeline, "transcribe_response", return_value=heard)
        with say("네"):
            pipe._phone_audio("call-1", "sim:1", b"")
        c = pipe.calls[1].calls[0]
        c.updated_at -= 15                                   # 질문 뒤 15초 지남
        with say("에"):
            self.assertIsNone(pipe._phone_audio("call-1", "sim:1", b""))
        pipe.calls[1].tick(time.time() + 10)                 # 되물은 뒤 10초 (처음부터는 25초)
        self.assertEqual(c.status, "수락 확인 중")
        with say("네"):
            self.assertEqual(pipe._phone_audio("call-1", "sim:1", b"").status, "수락")

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "soundfile 없음 (음성 패키지 미설치 환경)")
    def test_tts_silence_trimmed(self):
        import numpy as np
        from call.kat_channel import _trim

        x = np.r_[np.zeros(8000), np.full(800, 1000), np.zeros(8000)].astype(np.int16)
        self.assertEqual(len(_trim(x, 8000)), 800 + 800 + 799)   # 앞뒤 0.1초만 남김
        self.assertEqual(len(_trim(np.zeros(800, dtype=np.int16), 8000)), 800)   # 전부 무음이면 그대로

    @unittest.skipUnless(importlib.util.find_spec("soundfile") and importlib.util.find_spec("koreaaitel"),
                         "음성 패키지 미설치 환경")
    def test_confirm_tail_spoken_faster(self):
        import io
        import numpy as np
        import soundfile as sf
        from call import kat_channel

        speeds = []

        class FakeTTS:
            media_type = "audio/wav"

            def synthesize(self, text, speed=None):
                speeds.append((text, speed))
                buf = io.BytesIO()
                sf.write(buf, np.full(8000, 1000, dtype=np.int16), 8000, format="WAV")   # 1초
                return buf.getvalue()

        kat_channel.phone_audio.cache_clear()
        self.addCleanup(kat_channel.phone_audio.cache_clear)
        with mock.patch.object(kat_channel, "get_tts", return_value=FakeTTS()):
            parts = kat_channel.sentences(CONFIRM_QUESTION)
            self.assertEqual(parts, ["확정할까요?", "네, 아니요로 답해 주세요."])   # 문장마다 따로 합성·재생
            for part in parts:
                self.assertEqual(len(kat_channel.phone_audio(part)), 8000)        # μ-law 1바이트/샘플
            self.assertEqual(speeds, [("확정할까요?", None), ("네, 아니요로 답해 주세요.", kat_channel.FAST_SPEED)])
            kat_channel.phone_audio("확정할까요?")                                  # 두 번째는 캐시
            self.assertEqual(len(speeds), 2)
            self.assertEqual(kat_channel.sentences("체온 38.5도. 혈압 90/60입니다."), ["체온 38.5도.", "혈압 90/60입니다."])

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "soundfile 없음 (음성 패키지 미설치 환경)")
    def test_real_sms_only_when_switched_on(self):
        # 문자는 건당 요금: KAT_SMS=1 일 때만 보낸다
        from call.kat_channel import KatChannel
        from schema import Hospital

        ch = KatChannel(on_audio=lambda *a: None, on_answered=lambda *a: None)
        sent = []
        ch._send_sms_now = lambda *a: sent.append(a)
        H = Hospital("A", "A", "010-0000-0000")
        with mock.patch.dict("os.environ", {"KAT_SMS": ""}):
            ch.send_sms("call-1", H, "요약")
        with mock.patch.dict("os.environ", {"KAT_SMS": "1", "KAT_FROM": "07012345678"}):
            ch.send_sms("call-1", H, "요약")
        for _ in range(50):              # 문자는 전화 스레드에서 따로 보낸다
            if sent:
                break
            time.sleep(0.02)
        self.assertEqual(sent, [("call-1", "01000000000", "요약")])

        # 실제 SDK 호출 인자 (가짜 KAT)
        made = []
        fake = mock.Mock(KAT=lambda: mock.Mock(messages=mock.Mock(create=lambda **kw: made.append(kw))))
        with mock.patch.dict("sys.modules", {"koreaaitel": fake}), mock.patch.dict("os.environ", {"KAT_FROM": "070-1234-5678"}):
            KatChannel._send_sms_now(ch, "call-1", "01000000000", "요약")
        self.assertEqual(made, [{"to": "01000000000", "from_": "07012345678", "body": "요약"}])
        with mock.patch.dict("os.environ", {"KAT_SMS": "1", "KAT_FROM": ""}):   # 발신 번호 없으면 안 보냄
            sent.clear()
            ch.send_sms("call-1", H, "요약")
            time.sleep(0.05)
            self.assertEqual(sent, [])

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "soundfile 없음 (음성 패키지 미설치 환경)")
    def test_real_cancel_after_accept_calls_back(self):
        import asyncio

        from call.kat_channel import CALLBACK_SUFFIX, KatChannel
        from llm.script import CANCEL_OPENING

        ch = KatChannel(on_audio=lambda *a: None, on_answered=lambda *a: None)
        placed, hung = [], []
        async def fake_place(key, phone, script):
            placed.append((key, script))
        ch._place = fake_place
        run = lambda coro: asyncio.run_coroutine_threadsafe(coro, ch.loop).result(timeout=5)
        cancel = lambda hid: run(ch._cancel(("call-1", hid), "01000000000"))

        ch.answered.add(("call-1", "A"))           # 수락 확정 뒤 끊은 병원 → 다시 걸어 취소 안내
        cancel("A")
        cancel("A")                                 # 서버 재시도: 두 번 걸지 않음
        self.assertEqual(placed, [(("call-1", "A" + CALLBACK_SUFFIX), CANCEL_OPENING)])

        class Pending:                              # 아직 안 받은 통화 → 끊기만
            async def hangup(self):
                hung.append("B")
        ch.outgoing[("call-1", "B")] = Pending()
        cancel("B")
        self.assertEqual(hung, ["B"])

        cancel("C")                                 # 건 적 없는 병원 → 아무것도 안 함
        self.assertEqual(len(placed), 1)

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "soundfile 없음 (음성 패키지 미설치 환경)")
    def test_real_call_asks_acceptor_then_closes(self):
        # 실제 전화 세션: "네"로 확정 → 성함·직책 질문 뒤 끊지 않고 듣기 → 대답 오면 인사하고 끊기
        import asyncio

        from call.kat_channel import CLOSING, MAX_REASK, REASK_ACCEPTOR, KatChannel, _CallSession
        from llm.script import ACCEPTOR_QUESTION
        from schema import CallResult, Hospital

        ch = KatChannel(on_audio=lambda *a: None, on_answered=lambda *a: None)
        run = lambda coro: asyncio.run_coroutine_threadsafe(coro, ch.loop).result(timeout=5)
        H = Hospital("A", "A", "01000000000")

        def session(results):
            s = _CallSession(ch)
            s.key, said, closed = ("call-1", "A"), [], []
            async def say(text):
                said.append(text)
            async def say_and_hangup(text):
                closed.append(text)
            s.say, s.say_and_hangup = say, say_and_hangup
            ch.live[s.key] = s
            def on_audio(*a):
                r = results.pop(0)
                if r == "ask":                           # Dispatcher 가 확정하며 질문을 dial() 로 보냄
                    ch.dial("call-1", H, ACCEPTOR_QUESTION)
                    return CallResult("A", "수락")
                return r
            ch.on_audio = on_audio
            return s, said, closed

        s, said, closed = session([CallResult("A", "수락 확인 중"), "ask", CallResult("A", "수락", acceptor="김 간호사")])
        for _ in range(2):
            run(s._on_utterance(b"\0\0" * 800))
        self.assertEqual((closed, s.acceptor_wait), ([], False))   # 질문 뒤 끊지 않음
        run(s._on_utterance(b"\0\0" * 800))
        self.assertEqual(closed, [CLOSING["수락"]])

        # 성함을 끝내 못 알아들어도 수락은 유효: 다시 묻기를 다 쓰면 인사하고 끊는다
        s, said, closed = session([CallResult("A", "수락 확인 중"), "ask"] + [None] * (MAX_REASK + 1))
        for _ in range(MAX_REASK + 3):
            run(s._on_utterance(b"\0\0" * 800))
        self.assertEqual(said[-MAX_REASK:], [REASK_ACCEPTOR] * MAX_REASK)
        self.assertEqual(closed, [CLOSING["수락"]])

    def test_batches_and_accept(self):
        d = self.d
        d.start(0)
        self.assertEqual(self.statuses()[:4], ["발신 중"] * 3 + ["대기"])
        d.on_response("H001", "병상이 없어요", 10)
        d.on_response("H002", "선생님께 확인해보고 연락드릴게요", 12)
        d.tick(30)                                                   # 30초 → +2곳
        self.assertEqual(self.statuses()[3:6], ["발신 중", "발신 중", "대기"])
        d.on_response("H004", "네 받을게요 오세요", 35)
        self.assertIsNone(d.confirmed)                               # 바로 확정하지 않고 다시 묻는다
        self.assertEqual(self.statuses()[3], "수락 확인 중")
        self.assertEqual(d.channel.pop("H004")[-1]["script"], CONFIRM_QUESTION)
        d.on_response("H004", "네", 38)
        self.assertEqual(d.confirmed, "H004")
        self.assertEqual(self.statuses(), ["거절", "취소", "취소", "수락", "취소", "취소", "취소"])
        self.assertEqual(d.on_response("H003", "가능합니다", 40).status, "취소")   # 늦은 응답 무시

    def test_no_answer_triggers_next(self):
        d = self.d
        d.start(0)
        d.tick(25)                                                   # 25초엔 그대로
        self.assertEqual(self.statuses().count("발신 중"), 3)
        # 3곳 모두 거절 → 진행 중 통화 0 → 시간과 무관하게 남은 병원에 최대 5곳까지 즉시
        for hid in ("H001", "H002", "H003"):
            d.on_response(hid, "어렵습니다", 26)
        self.assertEqual(self.statuses()[3:], ["발신 중"] * 4)          # 남은 4곳 전부

    def test_severe_all_reject_calls_rest(self):
        # 중증 2곳이 바로 거절 → 나머지 3곳에 한 번에 (5곳 목록 기준)
        p = extract("65세 남자 흉통 30분째", now=NOW).patient
        self.assertEqual(p.severity, "중증")
        d = Dispatcher("T4", p, _hospitals(5), SimulatedChannel())
        d.start(0)
        self.assertEqual([c.status for c in d.calls], ["발신 중"] * 2 + ["대기"] * 3)
        d.on_response("H001", "병상이 없어요", 5)
        d.on_response("H002", "어렵습니다", 6)
        self.assertEqual([c.status for c in d.calls], ["거절"] * 2 + ["발신 중"] * 3)

    def test_max_concurrent_5(self):
        d = self.d
        d.start(0)                                                   # 3곳
        d.tick(30)                                                   # +2곳 → 5곳
        self.assertEqual(self.statuses().count("발신 중"), 5)
        for hid in ("H001", "H002", "H003"):                         # 의사 확인 중도 진행 중 통화
            d.on_response(hid, "선생님께 확인해보고 연락드릴게요", 35)
        d.tick(60)                                                   # 30초 더 지나도 5곳이 꽉 차 있으면 추가 안 함
        self.assertEqual(self.statuses()[5:], ["대기", "대기"])
        d.on_response("H004", "병상이 없어요", 61)                    # 1곳 거절 → 자리 1개
        self.assertEqual(self.statuses()[5:], ["발신 중", "대기"])

    def test_direct_call(self):
        d = self.d
        d.start(0)
        d.direct_call("H001", 5)
        self.assertEqual(d.calls[0].status, "직접 전화")
        inbox = d.channel.pop("H001")
        self.assertEqual(inbox[-1]["type"], "hang_up")                 # AI 통화 즉시 중단
        d.record_direct_result("H001", "수락", now=20)
        self.assertEqual(d.confirmed, "H001")
        # 대원이 직접 통화해 받은 수락: AI가 그 병원에 수락자를 묻지 않는다
        self.assertFalse(d.calls[0].asking_acceptor)
        self.assertNotIn(ACCEPTOR_QUESTION, [m.get("script") for m in d.channel.pop("H001")])

    def test_simultaneous_accept_picks_nearest(self):
        d = self.d
        d.start(0)
        d.on_responses([("H003", "네 오세요"), ("H002", "받을게요")], 10)
        self.assertIsNone(d.confirmed)
        d.on_responses([("H003", "네"), ("H002", "네 맞습니다")], 15)
        self.assertEqual(d.confirmed, "H002")                        # eta 7 < 8
        self.assertEqual(self.statuses()[2], "취소")
        self.assertEqual(d.channel.pop("H002")[-2]["script"], ACCEPTOR_QUESTION)   # 확정된 곳만 수락자 질문 (마지막은 문자)
        self.assertTrue(d.calls[1].asking_acceptor)
        self.assertFalse(d.calls[2].asking_acceptor)

    def test_acceptor_question_fails_quietly(self):
        # 통화가 이미 끊겨 질문을 못 보내면 기다리지 않는다 (나중 대답이 수락자로 잘못 기록되지 않게)
        class Hung(SimulatedChannel):
            def dial(self, incident_id, hospital, script):
                if script == ACCEPTOR_QUESTION:
                    raise RuntimeError("끊김")
                super().dial(incident_id, hospital, script)
        d = Dispatcher("T9", self.p, _hospitals(1), Hung())
        d.start(0)
        d.on_response("H001", "수용 가능합니다", 5)
        d.on_response("H001", "네", 8)
        self.assertEqual((d.confirmed, d.calls[0].asking_acceptor), ("H001", False))
        self.assertIsNone(d.on_response("H001", "김 간호사", 9).acceptor)

    def test_phone_acceptor_answer_must_be_a_name(self):
        import pipeline

        pipe = pipeline.VoicePipeline()
        pipe.start_call(1, "sim:1", self.p)
        say = lambda heard: mock.patch.object(pipeline.VoicePipeline, "transcribe_response", return_value=heard)
        for heard in ("수용 가능합니다", "네"):
            with say(heard):
                pipe._phone_audio("call-1", "sim:1", b"")
        with say("네, 알겠습니다."):                     # 이름이 아님 → 다시 묻기
            self.assertIsNone(pipe._phone_audio("call-1", "sim:1", b""))
        with say("응급실 김철수 간호사입니다"):
            self.assertEqual(pipe._phone_audio("call-1", "sim:1", b"").acceptor, "응급실 김철수 간호사입니다")

    def test_confirm_answers(self):
        d = self.d
        d.start(0)
        for hid in ("H001", "H002", "H003"):
            d.on_response(hid, "수용 가능합니다", 5)
        d.on_response("H001", "아니요", 8)
        d.on_response("H002", "음 그게요", 8)                          # 애매 → 확정하지 않음
        d.tick(26)                                                   # H003 확정 대답 없이 20초
        self.assertEqual(self.statuses()[:3], ["거절", "의사 확인 중", "의사 확인 중"])
        self.assertIsNone(d.confirmed)
        self.assertEqual(d.calls[0].result(8).transcript, "수용 가능합니다 / 아니요")

    def test_confirm_question_dial_failure(self):
        d = self.d
        d.start(0)
        d.channel.dial = lambda *a: (_ for _ in ()).throw(RuntimeError("TTS 오류"))
        d.on_response("H001", "수용 가능합니다", 5)
        self.assertEqual(self.statuses()[0], "의사 확인 중")

    def test_classify_confirm(self):
        for text, status in [("네", "수락"), ("네 맞습니다", "수락"), ("예, 확정해 주세요", "수락"),
                             ("아니요", "거절"), ("아뇨 안 돼요", "거절"), ("아직이요", "의사 확인 중"),
                             ("잠깐만요", "의사 확인 중"), ("네 근데 잠깐만요", "의사 확인 중"),
                             ("", "의사 확인 중"), (None, "의사 확인 중"), ("음", "의사 확인 중"),
                             ("네 아니 맞아요", "의사 확인 중"), ("네?", "의사 확인 중"),
                             # 12/14 전화 음질 시험: 짧은 "네" → "뇌", 수락 문장 반복
                             ("뇌", "수락"), ("내.", "수락"), ("네 수용 가능합니다.", "수락"), ("예 받을게요", "수락"),
                             ("뇌출혈 환자요?", "의사 확인 중"), ("내가 확인할게요", "의사 확인 중"),
                             ("네 수용 가능합니다 근데 병상이 없어요", "의사 확인 중"),
                             ("네 수용 가능한지 확인해 볼게요", "의사 확인 중"), ("수용 가능합니다", "의사 확인 중")]:
            self.assertEqual(classify_confirm(text).status, status, text)

    def test_stt_mishearing_fixes(self):
        # 녹음 측정에서 나온 음성 인식 오인식을 받아 준다
        p = extract("중증회상 70대 남자 CPR 8문제, 의식은 명령합니다, 제세동은 안 하고 있습니다", now=NOW).patient
        self.assertEqual((p.cpr_minutes, p.consciousness, p.extra.get("defibrillation")), (8, "명료", False))
        for text in ("GCS 14 문제 없음", "혈압 90 문제", "혈압 120에 80, 2번째 쇼크 시행", "68세 여자 경련 3번째"):
            p = extract(text, now=NOW).patient                         # 시간 말이 없으면 바꾸지 않는다
            self.assertEqual((p.onset_time, p.cpr_minutes), (None, None), text)
        self.assertEqual(extract("가슴 압박 12번째 진행 중", now=NOW).patient.cpr_minutes, 12)
        self.assertEqual(extract("혈압, 210-120, 맥박 80", now=NOW).patient.blood_pressure, "210/120")
        self.assertIsNone(extract("12-10 사고, 맥박 80", now=NOW).patient.blood_pressure)
        self.assertEqual(extract("통증 40분제 흉보통증", now=NOW).patient.onset_time[:16], "2026-11-09T18:45")   # 19:25 - 40분
        for text in ("제세동은 미싱입니다", "제세동 미싱", "AED는, 미싱"):   # "미시행"을 잘못 들음 → 시행 아님
            self.assertIs(extract("80대 남자 심정지 " + text, now=NOW).patient.extra.get("defibrillation"), False, text)
        self.assertIs(extract("80대 남자 심정지 제세동 1회 시행", now=NOW).patient.extra.get("defibrillation"), True)
        self.assertIsNone(extract("미싱 작업 중 손가락 열상", now=NOW).patient.extra.get("defibrillation"))
        for text, key in (("쇼크, 없던 맥박 돌아옴", "defibrillation"), ("제세동, 안정됨", "defibrillation"),
                          ("자발순환 회복, 안 되다가 회복", "rosc")):   # 쉼표 뒤 다른 절은 부정이 아니다
            self.assertIs(extract("80대 남자 심정지 " + text, now=NOW).patient.extra.get(key), True, text)

    def test_mild_sequential(self):
        p = extract("KTAS 4, 30세 여자 어지러움, 의식 명료, 혈압 120에 80, 맥박 80, 산소포화도 98", now=NOW).patient
        self.assertEqual(p.severity, "경증")
        d = Dispatcher("T2", p, _hospitals(3), SimulatedChannel())
        d.start(0)
        self.assertEqual([c.status for c in d.calls], ["발신 중", "대기", "대기"])
        d.tick(40)                                                    # 무응답 → 다음
        self.assertEqual([c.status for c in d.calls], ["무응답", "발신 중", "대기"])

    def test_real_number_blocked(self):
        d = Dispatcher("T3", self.p, [Hospital("X", "실제병원", "02-1234-5678")], SimulatedChannel())
        with self.assertRaises(PermissionError):
            d.start(0)


if __name__ == "__main__":
    unittest.main()
