"""server(Spring) 형식 변환과 callId 단위 통화 흐름 — 표준 라이브러리만 사용.

    cd AI && python -m unittest tests.test_contract -v
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("LLM_BASE_URL", None)          # 규칙 기반만 테스트
os.environ["ALLOWED_PHONES"] = "sim:"

import pipeline  # noqa: E402
from contract import extract_response, patient_from_script  # noqa: E402
from llm.extract import extract  # noqa: E402
from llm.script import ACCEPTOR_QUESTION, CONFIRM_QUESTION  # noqa: E402

# server ExtractResponse / CallResultCallback 필드 (Backend ai/dto/*.java)
EXTRACT_KEYS = {"ktasLevel", "category", "warnings", "items", "missing"}
CATEGORIES = {"CARDIAC_ARREST", "SEVERE_TRAUMA", "MI", "STROKE", "OTHER"}


class TestExtractResponse(unittest.TestCase):
    def test_shape_and_values(self):
        r = extract_response(extract("70대 남자 의식 없고 CPR 5분째, 혈압 구십에 육십", use_llm=False))
        self.assertTrue(EXTRACT_KEYS <= r.keys())
        self.assertEqual((r["ktasLevel"], r["category"]), (None, "CARDIAC_ARREST"))   # KTAS는 대원이 고른다
        self.assertEqual(r["items"]["cprInProgress"], True)
        self.assertEqual(r["items"]["bloodPressure"], "90/60")
        self.assertNotIn("blood_pressure", r["items"])
        self.assertTrue(all("_" not in k for k in r["missing"]))

    def test_category_always_server_enum(self):
        # server는 EmergencyCategory.valueOf(category)를 하므로 null·한글이면 500
        for text in ["", "환자 있음", "교통사고 다리 골절 출혈 심함", "가슴 통증 식은땀", "말이 어눌하고 한쪽 마비"]:
            r = extract_response(extract(text, use_llm=False))
            self.assertIn(r["category"], CATEGORIES, text)
            self.assertIsNone(r["ktasLevel"], text)

    def test_ktas_only_when_paramedic_says_it(self):
        # 12/15 교수님 피드백: AI가 KTAS를 매기지 않는다. 대원이 말한 값만 받아 적고, 없으면 null (앱에서 대원이 고름)
        cases = {
            "70대 남자 의식 없고 CPR 5분째": None,           # 심정지라도 AI가 1로 정하지 않는다
            "25세 남자 감기 증상, 의식 명료, 혈압 120에 80": None,
            "KTAS 2, 65세 남자 흉통": 2,
            "케이타스 1단계 심정지": 1,
            "케이 타스 삼 단계 복통": 3,
            "ktas 5 손가락 열상": 5,
            "KTAS 7 오타": None,
            "KTAS 25": None,                                 # 두 자리 수를 2로 읽지 않는다
            "K-TAS 2 흉통": 2,
            "이 환자 의식 명료": None,                       # "이"만으로 2로 읽지 않는다
        }
        for text, level in cases.items():
            r = extract_response(extract(text, use_llm=False))
            self.assertEqual(r["ktasLevel"], level, text)
            # 대본 첫마디 중증도: KTAS가 없으면 낮춰 잡지 않도록 중증
            self.assertEqual(r["items"]["severity"], {1: "최중증", None: "중증", 2: "중증"}.get(level, "경증"), text)

    def test_spoken_ktas_kept_on_follow_up(self):
        first = extract("KTAS 3, 40세 남자 어지러움", use_llm=False).patient
        self.assertEqual(extract("혈압 70에 40", base=first, use_llm=False).patient.ktas, 3)   # AI가 올리지 않는다
        self.assertEqual(extract("KTAS 1로 바꿉니다", base=first, use_llm=False).patient.ktas, 1)


class TestLoadAudio(unittest.TestCase):
    @unittest.skipUnless(shutil.which("afconvert") and importlib.util.find_spec("faster_whisper")
                         and importlib.util.find_spec("soundfile"), "맥 afconvert + faster-whisper 필요")
    def test_m4a_same_as_wav(self):
        # 아이폰 음성 메모(m4a)를 그대로 올려도 WAV와 같은 16kHz 소리로 읽는다
        import math
        import struct
        import tempfile
        import wave
        from stt.denoise import load_audio
        with tempfile.TemporaryDirectory() as d:
            wav_path, m4a_path = os.path.join(d, "a.wav"), os.path.join(d, "a.m4a")
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10))) for i in range(16000)))
            subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", wav_path, m4a_path], check=True)
            a, sr_a = load_audio(open(wav_path, "rb").read())
            b, sr_b = load_audio(open(m4a_path, "rb").read())
        self.assertEqual((sr_a, sr_b), (16000, 16000))
        self.assertLess(abs(len(a) - len(b)), 16000 * 0.1)          # 길이 1초, 인코더 여백 0.1초 이내
        with self.assertRaises(Exception):
            load_audio(b"not audio")                                  # api가 400으로 바꾼다


class TestAudioEval(unittest.TestCase):
    def test_transcribe_cases_uses_only_recorded_ids(self):
        import tempfile
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
        from eval_extract import transcribe_cases
        cases = [{"id": "H01", "text": "원문1"}, {"id": "H02", "text": "원문2"}]
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "H02.wav"), "wb") as f:
                f.write("인식된 글자".encode())          # STT_BACKEND=text: 바이트를 글자로 통과
            # get_stt는 캐시되므로 앞뒤로 비워 다른 테스트·.env 설정의 영향을 끊는다
            import stt
            stt.get_stt.cache_clear()
            self.addCleanup(stt.get_stt.cache_clear)
            with mock.patch.dict(os.environ, {"STT_BACKEND": "text"}):
                out = transcribe_cases(cases, d)
        self.assertEqual(out, [{"id": "H02", "original": "원문2", "text": "인식된 글자"}])


class TestScript(unittest.TestCase):
    def test_server_script_to_patient(self):
        # server는 vitalSigns를 DB의 JSON 문자열 그대로 넣는다 (CallService.createCallRequest)
        p = patient_from_script({"ktasLevel": 1, "age": 70, "sex": "M", "chiefComplaint": "의식 없음",
                                 "consciousness": "무반응", "cprInProgress": True,
                                 "vitalSigns": '{"bloodPressure": "90/60", "pulse": 40}'})
        self.assertEqual((p.age, p.sex, p.cpr, p.blood_pressure, p.pulse), (70, "M", True, "90/60", 40))
        self.assertEqual(p.severity, "최중증")

    def test_bad_vitals_and_unknown_keys_ignored(self):
        p = patient_from_script({"ktasLevel": 9, "vitalSigns": "{깨진", "unknownField": 1})
        self.assertEqual(p.severity, "중증")
        self.assertEqual(patient_from_script({"ktasLevel": 3}).severity, "경증")
        self.assertEqual(patient_from_script({"ktasLevel": 4}).severity, "경증")
        self.assertEqual(patient_from_script({"ktasLevel": 5}).ktas, 5)
        for bad in (True, [1], "1"):      # 이상한 값은 낮춰 잡지 않도록 중증
            self.assertEqual((patient_from_script({"ktasLevel": bad}).ktas,
                              patient_from_script({"ktasLevel": bad}).severity), (None, "중증"), bad)


class TestCallFlow(unittest.TestCase):
    def setUp(self):
        self.pipe = pipeline.VoicePipeline()
        self.sent = []
        patcher = mock.patch.object(pipeline, "_post_to_server", self.sent.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    def start(self, call_id=12, phone="sim:1"):
        return self.pipe.start_call(call_id, phone, patient_from_script({"ktasLevel": 1, "age": 70}))

    def test_eta_in_script(self):
        # 12/15: 병원에 "도착까지 약 N분"을 알린다 (Backend가 병원별 etaMin을 보냄)
        self.pipe.start_call(13, "sim:1", patient_from_script({"ktasLevel": 1, "age": 70}), eta_min=7.6)
        self.assertIn("병원 도착까지 약 8분 걸립니다.", self.pipe.channel.pop("sim:1")[0]["script"])
        self.pipe.start_call(14, "sim:2", patient_from_script({"ktasLevel": 1, "age": 70}), eta_min=-3)   # 잘못된 값
        self.assertNotIn("도착까지", self.pipe.channel.pop("sim:2")[0]["script"])
        self.pipe.start_call(15, "sim:3", patient_from_script({"ktasLevel": 1, "age": 70}))               # 안 보내면 생략
        self.assertNotIn("도착까지", self.pipe.channel.pop("sim:3")[0]["script"])

    def test_accept_callback(self):
        self.start()
        inbox = self.pipe.channel.pop("sim:1")
        self.assertEqual((inbox[0]["type"], inbox[0]["incident_id"]), ("call", "call-12"))
        self.assertEqual(self.sent, [])                     # 발신 중은 server가 먼저 정한 상태라 안 보냄
        self.pipe.respond_call(12, "수용 가능합니다")
        script = inbox[0]["script"]
        base = {"recordingUrl": None, "acceptor": None, "spokenScript": script}   # 읽어 준 대본을 매번 함께 (판단 기록)
        self.assertEqual(self.sent, [{"callId": 12, "result": "CONFIRMING",   # 앱에 "수락 확인 중"
                                      "transcript": "수용 가능합니다", **base}])
        self.pipe.respond_call(12, "네")
        self.assertEqual(self.sent[1], {"callId": 12, "result": "ACCEPTED",   # 수락은 바로 알린다
                                        "transcript": "수용 가능합니다 / 네", **base})
        # 12/15 피드백: 확정 뒤 수락자 성함·직책을 묻고, 들은 그대로 한 번 더 알린다
        self.assertEqual([m["script"] for m in self.pipe.channel.pop("sim:1") if m["type"] == "call"], [CONFIRM_QUESTION, ACCEPTOR_QUESTION])
        self.pipe.respond_call(12, "응급의학과 김철수 간호사입니다")
        self.assertEqual(self.sent[2], {"callId": 12, "result": "ACCEPTED",
                                        "transcript": "수용 가능합니다 / 네 / 응급의학과 김철수 간호사입니다",
                                        **base, "acceptor": "응급의학과 김철수 간호사입니다"})
        self.pipe.respond_call(12, "또 말함")                  # 한 번만 받는다
        self.assertEqual(len(self.sent), 3)

    def test_decision_link_sms(self):
        # 12/15 피드백 3순위: Backend가 링크를 주면 전화와 함께 문자. 링크 꼴이 아니면 보내지 않는다
        self.pipe.start_call(21, "sim:1", patient_from_script({"ktasLevel": 1, "age": 70}), "https://call91.kr/h/tok21")
        sms = [m for m in self.pipe.channel.pop("sim:1") if m["type"] == "sms"]
        self.assertEqual(len(sms), 1)
        self.assertTrue(sms[0]["text"].endswith("수락/거절: https://call91.kr/h/tok21"), sms[0]["text"])
        self.pipe.start_call(22, "sim:2", patient_from_script({"ktasLevel": 1}), "아무 글 http://x")
        self.assertEqual([m for m in self.pipe.channel.pop("sim:2") if m["type"] == "sms"], [])
        self.pipe.start_call(21, "sim:1", patient_from_script({"ktasLevel": 1}), "https://call91.kr/h/tok21")   # 서버 재시도
        self.assertEqual(self.pipe.channel.pop("sim:1"), [])                                                   # 두 번 안 보냄
        with self.assertRaises(PermissionError):                                                              # 허용 안 된 번호
            self.pipe.channel.send_sms("x", pipeline.Hospital("H", "H", "01099998888"), "요약")

    def test_cancel_while_asking_acceptor(self):
        self.start()
        self.pipe.respond_call(12, "수용 가능합니다")
        self.pipe.respond_call(12, "네")
        self.pipe.cancel_call(12)                            # 다른 병원 선택
        self.pipe.respond_call(12, "김철수 간호사")
        self.assertEqual(len(self.sent), 2)                  # 취소 뒤 대답은 보내지 않는다

    def test_response_audio_uses_same_logic(self):
        # 간호사 음성 대답: 인식한 글자로 글자 대답과 같은 처리 (STT는 가짜로)
        self.start()
        with mock.patch("pipeline.get_stt", return_value=mock.Mock(transcribe=mock.Mock(return_value="병상 없어요"))):
            text = pipeline.VoicePipeline.transcribe_response(b"audio")
        self.assertEqual(self.pipe.respond_call(12, text).status, "거절")
        with mock.patch("pipeline.get_stt", return_value=mock.Mock(transcribe=mock.Mock(return_value=""))):
            text = pipeline.VoicePipeline.transcribe_response(b"silence")
        self.assertNotEqual(self.pipe.respond_call(12, text).status, "수락")   # 조용하면 수락이 아니다

    def test_llm_false_accept_needs_confirm(self):
        # LLM이 "병상 나는 대로 받을게요"를 수락으로 판단해도, 확정 질문에 '네'가 없으면 수락이 아니다
        self.start()
        with mock.patch("call.dispatcher.classify", return_value=mock.Mock(status="수락", reject_reason=None)):
            self.pipe.respond_call(12, "병상 나는 대로 받을게요")
        self.pipe.respond_call(12, "아 그게 지금은 병상이 없어서요")
        self.assertEqual([b["result"] for b in self.sent], ["CONFIRMING", "DOCTOR_CHECKING"])

    def test_doctor_checking_then_reject(self):
        self.start()
        self.pipe.respond_call(12, "의사 선생님 확인해볼게요")
        self.pipe.respond_call(12, "병상 없어요")
        self.assertEqual([b["result"] for b in self.sent], ["DOCTOR_CHECKING", "REJECTED"])

    def test_no_answer_timeout(self):
        d = self.start()
        d.tick(d.started_at + 41)
        self.assertEqual([b["result"] for b in self.sent], ["NO_ANSWER"])

    def test_cancel_hangs_up_without_callback(self):
        self.start()
        self.pipe.channel.pop("sim:1")
        self.assertTrue(self.pipe.cancel_call(12))
        self.assertEqual(self.pipe.channel.pop("sim:1")[0]["type"], "hang_up")
        self.pipe.respond_call(12, "수용 가능합니다")      # 취소 뒤 늦은 응답은 무시
        self.pipe.tick_all()
        self.assertEqual(self.sent, [])
        self.assertFalse(self.pipe.cancel_call(999))

    def test_cancel_after_doctor_checking_notifies_hospital(self):
        self.start()
        self.pipe.respond_call(12, "의사 선생님 확인해볼게요")
        self.pipe.channel.pop("sim:1")
        self.pipe.cancel_call(12)
        self.assertIn("취소", self.pipe.channel.pop("sim:1")[0]["script"])

    def test_cancel_keeps_finished_result(self):
        self.start()
        self.pipe.respond_call(12, "병상 없어요")
        self.pipe.cancel_call(12)
        self.assertEqual(self.pipe.calls[12].calls[0].status, "거절")

    def test_tick_error_does_not_stop_others(self):
        broken = self.start(call_id=1)
        ok = self.start(call_id=2, phone="sim:2")
        broken.tick = mock.Mock(side_effect=RuntimeError("TTS 오류"))
        ok.calls[0].updated_at -= 41
        self.pipe.tick_all()
        self.assertEqual([b["result"] for b in self.sent], ["NO_ANSWER"])

    def test_retry_same_call_id_does_not_redial(self):
        self.start()
        self.start()
        self.assertEqual(len(self.pipe.channel.pop("sim:1")), 1)

    def test_real_number_blocked_and_not_registered(self):
        with self.assertRaises(PermissionError):
            self.start(phone="052-250-7000")
        self.assertNotIn(12, self.pipe.calls)


if __name__ == "__main__":
    unittest.main()
