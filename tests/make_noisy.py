"""조용한 녹음 + 구급차 소음 → 시끄러운 곳에서 녹음한 것 같은 파일.

    python tests/make_noisy.py                       # quiet × noise 4종 × SNR 10·5·0 dB
    python tests/make_noisy.py --snr 15 10 5 0 -5    # 소음 크기 바꾸기

출력: tests/audio/noisy/<소음이름>_<SNR>dB/<id>.wav (레포에 안 올라감: tests/audio/ 는 .gitignore)
측정: python tests/eval_extract.py --holdout --audio tests/audio/noisy/02_driving_wail_siren_5dB

SNR = 말소리 크기 대비 소음 크기 (dB). 10은 조금 시끄러움, 0은 말과 소음이 같은 크기, 음수는 소음이 더 큼.
소음 파일에서 시작 위치를 무작위로 골라 매번 다른 구간이 섞인다 (seed 고정 → 다시 돌려도 같은 결과).
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.abspath(__file__))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def speech_rms(x: np.ndarray, sr: int) -> float:
    """말하는 구간만의 크기 (앞뒤·중간 무음까지 평균하면 SNR이 실제보다 좋게 잡힌다)."""
    win = sr // 50                                   # 20ms
    frames = x[: len(x) // win * win].reshape(-1, win)
    levels = np.sqrt(np.mean(frames ** 2, axis=1))
    loud = levels[levels > 0.1 * levels.max()] if levels.size else levels
    return float(np.sqrt(np.mean(loud ** 2))) if loud.size else rms(x)


def mix(speech: np.ndarray, noise: np.ndarray, sr: int, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < len(speech):                     # 소음이 더 짧으면 이어 붙인다
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    start = rng.integers(0, len(noise) - len(speech) + 1)
    seg = noise[start:start + len(speech)]
    gain = speech_rms(speech, sr) / (rms(seg) * 10 ** (snr_db / 20) + 1e-12)
    out = speech + gain * seg
    peak = np.abs(out).max()
    return out / peak * 0.99 if peak > 0.99 else out   # 찢어짐(클리핑) 방지: 넘치면 전체를 줄인다


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", default=os.path.join(ROOT, "audio", "quiet"))
    ap.add_argument("--noise", default=os.path.join(ROOT, "audio", "noise"))
    ap.add_argument("--out", default=os.path.join(ROOT, "audio", "noisy"))
    ap.add_argument("--snr", type=float, nargs="+", default=[10, 5, 0])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    speeches = sorted(glob.glob(os.path.join(args.quiet, "*.wav")))
    noises = sorted(glob.glob(os.path.join(args.noise, "*.wav")))
    if not speeches or not noises:
        raise SystemExit(f"wav 없음: 녹음 {len(speeches)}개, 소음 {len(noises)}개")
    rng = np.random.default_rng(args.seed)
    for npath in noises:
        noise, nsr = sf.read(npath, dtype="float32", always_2d=True)
        noise = noise[:, 0]
        for snr in args.snr:
            d = os.path.join(args.out, f"{os.path.splitext(os.path.basename(npath))[0]}_{snr:g}dB")
            os.makedirs(d, exist_ok=True)
            for spath in speeches:
                speech, sr = sf.read(spath, dtype="float32", always_2d=True)
                if sr != nsr:
                    raise SystemExit(f"샘플레이트 다름: {spath} {sr} / {npath} {nsr}")
                sf.write(os.path.join(d, os.path.basename(spath)), mix(speech[:, 0], noise, sr, snr, rng), sr)
            print(f"{d}  ({len(speeches)}개)")


if __name__ == "__main__":
    main()
