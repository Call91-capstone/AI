# AI — 119 응급환자 수용문의 AI 음성

구급대원 음성 → 환자 데이터 → 병원용 대본·TTS → 묶음 호출 → 간호사 응답 분류 → server 통보.
자세한 배경·규칙은 [CLAUDE.md](CLAUDE.md).

```
AI/
├── api.py         # FastAPI 서버 (포트 8000)
├── config.py      # .env 읽기
├── pipeline.py    # STT·LLM·TTS·호출 통합 (모델 1회 로드, 입력·응답 공용)
├── stt/           # 음성 → 텍스트 (faster-whisper) + denoise.py 잡음 제거
├── tts/           # 텍스트 → 음성 (MeloTTS 한국어)
├── llm/
│   ├── client.py      # OpenAI 호환(vLLM) 클라이언트, 없으면 규칙 기반
│   ├── korean_num.py  # "구십에 육십" → 90/60
│   ├── extract.py     # 발화 → 환자 데이터, 4대 상황 분류, 되묻기, 이상값 경고
│   ├── script.py      # 환자 데이터 → 병원용 대본 / 요약 문자
│   └── classify.py    # 간호사 응답 → 수락/거절+사유/의사 확인 중/무응답
├── call/
│   ├── dispatcher.py  # 중증도별 묶음 호출, 타임아웃, 수락 확정·취소, 직접 전화
│   └── channel.py     # 시뮬레이션 전화(팀원 폰), 실제 번호 차단
├── schema/        # 팀 공유 데이터 형식 (Patient, CallResult, Hospital)
└── tests/         # unittest (GPU 없이 실행)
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

H100 — `.env.example`을 `.env`로 복사 후 `STT_BACKEND=whisper`, `TTS_BACKEND=melo`, `LLM_BASE_URL`·`LLM_MODEL`·`LLM_API_KEY` 설정(서버 시작 시 자동으로 읽음), `pip install -r requirements-gpu.txt`.

## API 요약

server(Spring) 연동은 아래 4개를 쓴다. 형식은 server 레포 README 6절 기준 (camelCase).
병원 묶음·확대·선택·취소 판단은 server가 하고, AI는 callId 하나당 병원 1곳에 전화해 응답을 분류한다.

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/extract` | `{transcript}` → `{ktasLevel, category, warnings, items, missing, questions}` |
| POST | `/call` | `{callId, hospitalPhone, script}` → 발신. `ALLOWED_PHONES` 밖 번호는 400 |
| POST | `/call/{callId}/cancel` | 발신 중단 (모르는 callId도 200) |
| POST | `/call/{callId}/response` | `{text}` 간호사 응답 (시뮬레이션 폰은 `/sim/inbox/{hospitalPhone}`로 대본 수신) |
| POST | `/call/{callId}/response/audio` | 간호사 대답 **음성** 바이트(전화 8kHz WAV 등) → 음성 인식 → `/response`와 같이 처리. 알아들은 말이 없으면 상태를 바꾸지 않음 |

결과는 `SERVER_CALLBACK_URL`(`/internal/ai/call-result`)로 `{callId, result, transcript, recordingUrl}` POST.
`result`는 `ACCEPTED | REJECTED | DOCTOR_CHECKING | CONFIRMING | NO_ANSWER`. `CONFIRMING`(수락 확인 중)은 수락 같은 대답에 "네/아니요"로 다시 묻는 중이라는 뜻이고, 확정은 그 뒤 `ACCEPTED`로 온다. 대답이 없으면 `DOCTOR_CHECKING`, "아니요"면 그 내용대로 온다. `ktasLevel`은 KTAS 1 소생 ~ 5 비응급을 AI가 내용으로 추정한 값이다 (구급대원은 등급을 말하지 않음). KTAS 공식 표(단계 정의·대표 증상)와 활력징후로 정하며, 의식 명료·혈압 정상을 알고 호흡곤란·출혈 같은 말이 없을 때만 4·5가 된다. 기준 표는 `Backend/docs/TOSS.md` 13-0-1.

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


## 안전 규칙
- 실제 병원 번호로 발신 금지 — `ALLOWED_PHONES` 밖 번호는 `PermissionError` (`sim:`은 접두사, 실제 번호는 전체 일치)
- 실제 전화: `.env`에 `KAT_API_KEY`가 있으면 `sim:`이 아닌 허용 번호는 한국AI통신으로 건다 (`call/kat_channel.py`)
- 가짜 환자 데이터만, `.env`는 커밋 금지
