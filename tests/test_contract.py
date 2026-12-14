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

# server ExtractResponse / CallResultCallback 필드 (Backend ai/dto/*.java)
EXTRACT_KEYS = {"ktasLevel", "category", "warnings", "items", "missing"}
CATEGORIES = {"CARDIAC_ARREST", "SEVERE_TRAUMA", "MI", "STROKE", "OTHER"}


class TestExtractResponse(unittest.TestCase):
    def test_shape_and_values(self):
        r = extract_response(extract("70대 남자 의식 없고 CPR 5분째, 혈압 구십에 육십", use_llm=False))
        self.assertTrue(EXTRACT_KEYS <= r.keys())
        self.assertEqual((r["ktasLevel"], r["category"]), (1, "CARDIAC_ARREST"))
        self.assertEqual(r["items"]["cprInProgress"], True)
        self.assertEqual(r["items"]["bloodPressure"], "90/60")
        self.assertNotIn("blood_pressure", r["items"])
        self.assertTrue(all("_" not in k for k in r["missing"]))

    def test_category_always_server_enum(self):
        # server는 EmergencyCategory.valueOf(category)를 하므로 null·한글이면 500
        for text in ["", "환자 있음", "교통사고 다리 골절 출혈 심함", "가슴 통증 식은땀", "말이 어눌하고 한쪽 마비"]:
            r = extract_response(extract(text, use_llm=False))
            self.assertIn(r["category"], CATEGORIES, text)
            self.assertIn(r["ktasLevel"], (1, 2, 3, 4, 5), text)

    def test_ktas_five_levels(self):
        # 구급대원은 KTAS를 말하지 않는다: 내용으로 1 소생 ~ 5 비응급을 정하고, 정보가 모자라면 3 아래로 낮추지 않는다
        cases = {
            "70대 남자 의식 없고 CPR 5분째": 1,
            "교통사고 의식 없음 혈압 70에 40": 1,
            "65세 남자 흉통 30분째": 2,
            "교통사고 다리 골절 출혈 심함": 2,
            "30세 남자 열남 의식 명료 혈압 130에 80 맥박 120": 3,
            "환자 있음": 3,
            # 아래는 사용자가 준 공식 표의 대표 증상
            "50대 남자 무호흡": 1,
            "뇌출혈 의심 두통 구토": 2,
            "20대 호흡곤란 의식 명료 혈압 120에 80 맥박 80 산소포화도 93": 3,   # 호흡곤란(90 이상)
            "60세 여자 출혈을 동반한 설사, 의식 명료, 혈압 120에 80": 3,
            "30세 남자 장염, 38.5도 발열, 의식 명료, 혈압 120에 80": 4,
            "40세 여자 요로감염 복통, 의식 명료, 혈압 120에 80": 4,
            "25세 남자 감기 증상, 의식 명료, 혈압 120에 80": 5,
            "30세 남자 손가락 열상, 의식 명료, 혈압 120에 80": 5,
            # 정보가 모자라거나 부정이면 낮추지 않는다
            "25세 남자 감기 증상, 의식 명료": 3,                               # 혈압 모름
            "감기 아니고 기침, 의식 명료, 혈압 120에 80": 4,
        }
        for text, level in cases.items():
            r = extract_response(extract(text, use_llm=False))
            self.assertEqual(r["ktasLevel"], level, text)
            self.assertEqual(r["items"]["severity"], {1: "최중증", 2: "중증"}.get(level, "경증"), text)

    def test_ktas_updates_on_follow_up(self):
        # 되묻기 답으로 활력징후가 나빠지면 등급도 올라간다
        first = extract("40세 남자 어지러움, 의식 명료, 혈압 120에 80, 맥박 80, 산소포화도 98", use_llm=False).patient
        self.assertEqual(first.ktas, 4)
        self.assertEqual(extract("혈압 70에 40", base=first, use_llm=False).patient.ktas, 1)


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

    def test_accept_callback(self):
        self.start()
        inbox = self.pipe.channel.pop("sim:1")
        self.assertEqual((inbox[0]["type"], inbox[0]["incident_id"]), ("call", "call-12"))
        self.assertEqual(self.sent, [])                     # 발신 중은 server가 먼저 정한 상태라 안 보냄
        self.pipe.respond_call(12, "수용 가능합니다")
        self.assertEqual(self.sent, [{"callId": 12, "result": "CONFIRMING",   # 앱에 "수락 확인 중"
                                      "transcript": "수용 가능합니다", "recordingUrl": None}])
        self.pipe.respond_call(12, "네")
        self.assertEqual(self.sent[1], {"callId": 12, "result": "ACCEPTED",
                                        "transcript": "수용 가능합니다 / 네", "recordingUrl": None})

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
        ok.calls[0].started_at -= 41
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
