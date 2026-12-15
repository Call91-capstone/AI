# AI — 119 응급환자 수용문의 AI 음성

구급대원 음성 → 환자 데이터 → 병원용 대본·TTS → 병원에 전화 → 간호사 대답 분류 → 수락자 기록 → server 통보.
방향: **"전화는 AI가, 판단은 사람이, 기록은 시스템이"** — AI는 중증도(KTAS)를 매기지 않고, 수락은 병원 사람이 "네"로 확정하고 이름을 남긴다.
자세한 배경·규칙은 [CLAUDE.md](CLAUDE.md).

```
AI/
├── api.py         # FastAPI 서버 (포트 8000)
├── config.py      # .env 읽기 (서버 시작 때 한 번)
├── contract.py    # server(Spring) 형식 변환 (camelCase, 콜백 본문)
├── pipeline.py    # STT·LLM·TTS·호출 통합 (모델 1회 로드, 입력·응답 공용)
├── stt/           # 음성 → 텍스트 (faster-whisper) + denoise.py 잡음 제거(기본 끔)
├── tts/           # 텍스트 → 음성 (MeloTTS 한국어, 문장별 속도)
├── llm/
│   ├── client.py      # OpenAI 호환(vLLM) 클라이언트, 없으면 규칙 기반
│   ├── korean_num.py  # "구십에 육십" → 90/60
│   ├── extract.py     # 발화 → 환자 데이터(활력징후 포함), 4대 상황 분류, 말한 KTAS만, 되묻기, 이상값 경고
│   ├── script.py      # 환자 데이터 → 병원용 대본(도착 예상 시간 포함) / 요약·링크 문자
│   └── classify.py    # 간호사 대답 → 수락/거절+사유/의사 확인 중/무응답, 확정 "네/아니요"
├── call/
│   ├── dispatcher.py  # 묶음 호출, 타임아웃, 확정 질문, 수락자 질문, 취소, 직접 전화
│   ├── channel.py     # 시뮬레이션 전화(팀원 폰), 실제 번호 차단
│   └── kat_channel.py # 실제 전화·문자 (한국AI통신, 070 → 허용된 팀원 폰)
├── schema/        # 팀 공유 데이터 형식 (Patient, CallResult, Hospital)
└── tests/         # unittest (GPU 없이 실행) + 정답률 측정 스크립트
    ├── eval_extract.py   # 환자 정보 추출 정답률 (글자 / --audio 녹음 폴더)
    ├── eval_classify.py  # 간호사 대답 분류 정답률
    └── make_noisy.py     # 조용한 녹음 + 구급차 소음 → 시끄러운 녹음 (SNR 10·5·0dB)
```

## 실행

집(GPU 없음) — 규칙 기반 + 텍스트 모드, 외부 패키지 불필요:
```bash
python -m unittest discover tests -v
```
```bash
python -m llm.extract "70대 남자 의식 없고 CPR 5분째 혈압 구십에 육십"
```

API 서버:
```bash
pip install -r requirements.txt
```
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

H100 — `.env.example`을 `.env`로 복사 후 `STT_BACKEND=whisper`, `TTS_BACKEND=melo`, `LLM_BASE_URL`·`LLM_MODEL`·`LLM_API_KEY` 설정, `pip install -r requirements-gpu.txt`.
MeloTTS 설치는 `requirements-gpu.txt` 주석 참고 (맥은 mecab 폴더 겹침·setuptools 버전 주의).

맥(GPU 없음)에서 실제 전화까지 돌릴 때 (12/15 시연 설정):
```bash
TTS_BACKEND=melo TTS_DEVICE=cpu STT_BACKEND=whisper STT_MODEL=large-v3-turbo STT_DEVICE=cpu STT_DENOISE=0 \
  venv/bin/uvicorn api:app --host 127.0.0.1 --port 8000
```

- `.env`는 **서버를 켤 때 한 번만** 읽는다. `ALLOWED_PHONES` 등을 고치면 서버를 다시 켠다.
- `TTS_BACKEND=melo` 이고 KAT 키가 있으면 서버 시작 때 고정 문장(첫마디·확정 질문·인사 등)을 미리 합성한다 (맥 CPU 약 12초, 로그 `[TTS 준비] 끝`).

## 통화 흐름 (실제 전화·시뮬레이션 공통)

```
AI  : 119 구급대 응급환자 수용 문의입니다. (환자 상태) … 병원 도착까지 약 N분 걸립니다. 수용 가능하신지 말씀해 주세요.
병원: 네, 가능합니다.                     → CONFIRMING (수락 확인 중)
AI  : 확정할까요? 네, 아니요로 답해 주세요.
병원: 네.                                 → ACCEPTED (바로 통보)
AI  : 수용 확정되었습니다. 기록을 위해 수락하시는 분 성함과 직책을 말씀해 주세요.
병원: 응급실 ○○○ 간호사입니다.            → ACCEPTED 한 번 더 (acceptor = 들은 그대로)
AI  : 감사합니다. 구급대가 곧 연락드리겠습니다.
```

- 규칙으로 뜻을 모르는 말은 판단하지 않고 다시 묻는다 (2번까지). 마지막 대답만 LLM까지 사용.
- 수락자는 "네·알겠습니다"만 들리면 다시 묻고, 끝내 못 들어도 수락은 유효 (acceptor만 null). 직접 전화 수락에는 묻지 않는다.
- 무응답: 발신 뒤 40초 안에 안 받으면. **받은 뒤에는 대본이 끝난 순간부터 40초.** 확정 질문 대답은 20초 (다시 물으면 새로 셈). 한 통화 최대 90초.
- 대본은 문장 단위로 합성·재생 (받자마자 첫 문장, 다음 문장은 앞 문장이 나가는 동안 합성). "네, 아니요로 답해 주세요"는 1.5배속.

## API 요약

server(Spring) 연동. 형식은 server 레포 README 6절 기준 (camelCase).
병원 묶음·확대·선택·취소 판단은 server가 하고, AI는 callId 하나당 병원 1곳에 전화해 응답을 분류한다.

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/extract` | `{transcript}` → `{ktasLevel, category, warnings, items, missing, questions}` |
| POST | `/extract/audio` | 구급대원 녹음 바이트(WAV 권장, m4a 가능) → 위와 같음 + `transcript`. 이송 중 활력징후 다시 기록에도 사용 |
| POST | `/call` | `{callId, hospitalPhone, script, etaMin?, decisionUrl?}` → 발신. `ALLOWED_PHONES` 밖 번호는 400 |
| POST | `/call/{callId}/cancel` | 발신 중단 (모르는 callId도 200) |
| POST | `/call/{callId}/response` | `{text}` 간호사 응답 (시뮬레이션 폰은 `/sim/inbox/{hospitalPhone}`로 대본 수신) |
| POST | `/call/{callId}/response/audio` | 간호사 대답 **음성** 바이트(전화 8kHz WAV 등) → 음성 인식 → `/response`와 같이 처리. 알아들은 말이 없으면 상태를 바꾸지 않음 |

- `ktasLevel`: 구급대원이 **말한** KTAS만 ("KTAS 2", "케이타스 2단계", "K-TAS 2"). 말하지 않으면 `null` — AI가 추정하지 않는다 (12/15 피드백). 대원은 앱 버튼으로 고른다.
- `items`: 나이·성별·의식·GCS·CPR·혈압·맥박·SpO₂·**호흡수·체온·산소 투여**·주증상·복용약·수술력·발생 시각 등. 위험도(NEWS2)는 앱이 이 값으로 계산한다.
- `etaMin`: 이 병원까지 도착 예상 분 → 대본 "병원 도착까지 약 N분 걸립니다". 없거나 0~600 밖이면 그 문장만 뺀다.
- `decisionUrl`: 병원이 눌러 수락·거절하는 링크. 있으면 발신과 함께 문자로 보낸다 (`KAT_SMS=1`일 때만 실제 발송).

결과는 `SERVER_CALLBACK_URL`(`/internal/ai/call-result`)로 POST:
```json
{"callId": 12, "result": "ACCEPTED", "transcript": "수용 가능합니다 / 네 / 응급실 김철수 간호사입니다",
 "recordingUrl": null, "acceptor": "응급실 김철수 간호사입니다", "spokenScript": "119 구급대 응급환자 수용 문의입니다. …"}
```
- `result`: `ACCEPTED | REJECTED | DOCTOR_CHECKING | CONFIRMING | NO_ANSWER`. `CONFIRMING`은 "네/아니요"로 다시 묻는 중, 확정은 그 뒤 `ACCEPTED`. 확정 대답이 없으면 `DOCTOR_CHECKING`.
- `acceptor`: 수락자 성함·직책 (음성 인식 그대로). 수락자 대답을 받으면 같은 callId로 `ACCEPTED`가 한 번 더 온다.
- `spokenScript`: 그 병원에 실제로 읽어 준 대본 (판단 기록).

아래는 server 없이 쓰는 시뮬레이션용 묶음 호출 API (server로 통보하지 않음).

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/intake/text` | `{text, base?}` → 환자 데이터 + 되묻기 질문 + 경고 |
| POST | `/intake/audio` | WAV 바이트 → 위와 같음 + `transcript` |
| POST | `/incidents` | `{patient, hospitals}` → 묶음 호출 시작 |
| GET | `/incidents/{id}` | 병원별 상태 (앱 배지용) |
| POST | `/incidents/{id}/responses` | `{hospital_id, text}` 간호사 응답 |
| POST | `/incidents/{id}/responses/{hid}/audio` | 간호사 응답 음성 |
| POST | `/incidents/{id}/direct/{hid}` | 직접 전화 → 해당 병원 AI 중단 |
| POST | `/incidents/{id}/direct/{hid}/result` | 직접 통화 결과 기록 |
| GET | `/sim/inbox/{hid}` | 시뮬레이션 폰이 대본·음성·문자 수신 |

## 측정 (맥 CPU, 12/15)

| 항목 | 결과 |
|---|---|
| 구급대원 녹음 → 환자 정보 (조용함, 검증용 27개) | 항목 96.9% |
| 같은 녹음 + 구급차 소음 10dB / 5dB / 0dB | 92.0~93.3% / 82.2~87.7% / 62.6~71.2% |
| 잡음 제거(`STT_DENOISE=1`) | 13개 조건 중 11개에서 더 나쁨 → **기본 끔** |
| 간호사 대답 분류 (규칙, 111개) | 100%, 잘못된 수락 0건 (규칙을 고친 데이터라 과대평가 가능) |

```bash
python tests/make_noisy.py                                          # tests/audio/quiet × noise → tests/audio/noisy/
python tests/eval_extract.py --holdout --audio tests/audio/noisy/04_complex_cabin_noise_5dB
```
결과는 `tests/results/`. 녹음(`tests/audio/`)은 개인정보라 커밋하지 않는다.

## 안전 규칙
- 실제 병원 번호로 발신 금지 — `ALLOWED_PHONES` 밖 번호는 `PermissionError` (`sim:`은 접두사, 실제 번호는 전체 일치). 문자도 같은 확인
- 실제 전화: `.env`에 `KAT_API_KEY`가 있으면 `sim:`이 아닌 허용 번호는 한국AI통신으로 건다 (`call/kat_channel.py`)
- 실제 문자는 건당 요금: `KAT_SMS=1`일 때만. 로그에 문자 본문(환자 정보)·링크를 남기지 않는다
- 가짜 환자 데이터만, `.env`·녹음은 커밋 금지
