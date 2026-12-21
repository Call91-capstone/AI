"""음성 → 텍스트. 구급대원 입력과 간호사 응답에 **같은 모델**을 재사용한다.

STT_BACKEND (.env)
- "text"    (기본) 오디오 대신 텍스트를 그대로 통과 → 집에서 GPU 없이 파이프라인 테스트
- "whisper" faster-whisper (H100). STT_MODEL=large-v3 등

잡음 제거: STT_DENOISE=1 이면 noisereduce로 사이렌·엔진음 감쇠 후 인식.
의료 용어 힌트: Whisper initial_prompt 로 전달 (llm.extract.STT_HINTS).
"""
from __future__ import annotations

import io
import os
import re
import threading
from functools import lru_cache
from typing import Optional, Protocol


# 간호사 대답(strict) 거르기 기준. 12/14 전화 음질(8kHz) 시험 대답: 짧은 "네"도 logprob -0.81, no_speech 0.0
NO_SPEECH_MAX = 0.5        # 말소리가 아닐 확률
LOGPROB_MIN = -1.2         # 평균 확신도. 짧은 "네"가 -0.81이라 Whisper 기본(-1.0)보다 여유를 둠
COMPRESSION_MAX = 2.4      # 같은 말 반복 (Whisper 기본 기준과 같음)
SYLLABLES_PER_SEC = 10     # 한국어 아주 빠른 말 속도 상한 (VAD가 말소리를 짧게 잘라도 진짜 대답이 버려지지 않게)


class STT(Protocol):
    def transcribe(self, audio: bytes, hints: Optional[str] = None, strict: bool = False) -> str: ...


class TextPassthroughSTT:
    """시뮬레이션용: 바이트를 UTF-8 텍스트로 간주."""

    def transcribe(self, audio: bytes, hints: Optional[str] = None, strict: bool = False) -> str:
        return audio.decode("utf-8", errors="ignore").strip()


class WhisperSTT:
    def __init__(self, model: str = "large-v3", device: str = "cuda", denoise: bool = False):
        from faster_whisper import WhisperModel  # 지연 import: GPU 없는 환경에서도 패키지 로드 가능

        self.model = WhisperModel(model, device=device, compute_type="float16" if device == "cuda" else "int8")
        self.denoise = denoise
        self.lock = threading.Lock()   # 모델 하나를 여러 요청이 동시에 쓰지 않게

    def transcribe(self, audio: bytes, hints: Optional[str] = None, strict: bool = False) -> str:
        """strict=True (간호사 대답): 확신 없는 결과는 버리고 "" → 호출한 쪽이 다시 묻는다.

        Whisper는 짧거나 애매한 소리에서 "다음 영상에서 만나요" 같은 문장을 지어낸다 (12/14 실제 전화).
        """
        from .denoise import load_audio, reduce_noise

        wav, sr = load_audio(audio)
        if self.denoise:
            wav = reduce_noise(wav, sr)
        # strict: 앞 문장에 끌려가지 않고(condition_on_previous_text), 온도를 올려 다시 지어내지 않게(temperature 0)
        extra = {"condition_on_previous_text": False, "temperature": 0.0} if strict else {}
        with self.lock:
            segments, info = self.model.transcribe(
                wav, language="ko", initial_prompt=hints, vad_filter=True, beam_size=5, **extra,
            )
            kept = []
            for s in segments:            # segments는 지연 생성이라 락 안에서 소비
                if strict and (s.no_speech_prob > NO_SPEECH_MAX or s.avg_logprob < LOGPROB_MIN
                               or s.compression_ratio > COMPRESSION_MAX):
                    print(f"[STT 버림: 확신 낮음] {s.text.strip()!r} logprob={s.avg_logprob:.2f} "
                          f"no_speech={s.no_speech_prob:.2f}")
                    continue
                kept.append(s.text.strip())
        text = " ".join(kept).strip()
        if strict and text:
            # 말한 시간에 비해 글자가 너무 많으면 지어낸 것 (0.4초 소리 → "이 시각 세계였습니다")
            syllables = len(re.findall(r"[가-힣]", text))
            if syllables > info.duration_after_vad * SYLLABLES_PER_SEC + 2:
                print(f"[STT 버림: 말 길이에 비해 글자 많음] {text!r} 말소리 {info.duration_after_vad:.1f}초")
                return ""
        return text


@lru_cache(maxsize=1)
def get_stt() -> STT:
    backend = os.getenv("STT_BACKEND", "text")
    if backend == "whisper":
        return WhisperSTT(
            model=os.getenv("STT_MODEL", "large-v3"),
            device=os.getenv("STT_DEVICE", "cuda"),
            denoise=os.getenv("STT_DENOISE", "0") == "1",
        )
    return TextPassthroughSTT()


__all__ = ["STT", "TextPassthroughSTT", "WhisperSTT", "get_stt", "io"]
