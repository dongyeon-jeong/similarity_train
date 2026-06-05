# 한국어 임베딩 모델 평가 — 테스트 실행 계획

> **상태:** 실행 대기 (다른 세션에서 이어서 수행)
> **작성:** 2026-06-05
> **상위 문서:** [연구 노트](research-ondevice-text-similarity.md)
> **목표:** 온디바이스 한국어(+한영 혼용) 의미 검색 후보 임베딩 모델을 **자체적으로 평가**해, 연구 노트 §3.1 비교표의 🔴 미측정 칸(특히 EmbeddingGemma·Qwen3-0.6B의 한국어 retrieval)을 채운다.

---

## 0. 이 문서를 읽는 다음 세션에게 (TL;DR)

- 우리는 개인 메모리 앱(Zep.ai형 TKG)에 넣을 **온디바이스 한국어 임베딩 모델**을 고르는 중이다.
- 사전조사(연구 노트)로 후보는 좁혔으나, **가장 모바일에 적합한 EmbeddingGemma(308M)·Qwen3-0.6B의 한국어 retrieval 점수가 공개돼 있지 않다.**
- **이 세션의 임무:** 후보 모델들을 한국어 retrieval 벤치마크(nDCG@10)로 직접 돌려 점수를 채우고, 속도·메모리·양자화 영향을 측정해 최종 후보를 정한다.
- 환경: 로컬 **RTX 3060 8GB** (현재 GPU 점유 있으면 비우고 시작). 모바일 후보(~600M↓)는 이 GPU로 평가·파인튜닝 충분.

---

## 1. 평가 대상 모델 (우선순위)

| 우선 | 모델 | HF ID (예상) | 크기 | 왜 |
|---|---|---|---|---|
| P0 | **EmbeddingGemma** | `google/embeddinggemma-300m` | 308M | 모바일 최적, **한국어 점수 공백 채우기 = 최우선** |
| P0 | **multilingual-e5-small** | `intfloat/multilingual-e5-small` | 118M | 최경량 baseline |
| P1 | **BGE-M3** | `BAAI/bge-m3` | 568M | 한국어 검증 상위(품질 상한 기준선) |
| P1 | **KoE5** | `nlpai-lab/KoE5` | 560M | 한국어 파인튜닝 |
| P1 | **multilingual-e5-large** | `intfloat/multilingual-e5-large` | 560M | 한국어 검증 base |
| P2 | **Qwen3-Embedding-0.6B** | `Qwen/Qwen3-Embedding-0.6B` | ~596M | 최신, 한국어 공백 |
| P2 | **KURE-v1** | `nlpai-lab/KURE-v1` | ? | 한국어 특화(미조사) |
| 참고 | jina-embeddings-v3 | `jinaai/jina-embeddings-v3` | ~570M | **비상업 라이선스 — 상업앱이면 제외** |

> ⚠️ 각 모델의 **프롬프트 규약 주의:** E5/KoE5는 `"query: "` / `"passage: "` 프리픽스 필요. BGE-M3·EmbeddingGemma·Qwen3는 각자 다른 instruction 형식. 모델 카드 확인 후 적용(안 하면 점수 크게 떨어짐).

---

## 2. 평가 방법 — 2트랙

### 트랙 A: 공개 한국어 벤치마크 (재현·상대 비교)

한국어 MTEB 방식 그대로 nDCG@10. 리더보드와 숫자를 맞춰 신뢰성 확보.

- **데이터셋(5종):** Ko-StrategyQA, MIRACL-ko, Belebele-ko, PublicHealthQA, XPQA
- **메트릭:** nDCG@10(주), Recall@10, MRR(보조)
- **도구:** `mteb` 파이썬 라이브러리 (한국어 태스크 지원) 또는 KURE 레포 평가 스크립트
- **목적:** EmbeddingGemma·Qwen3-0.6B의 빈칸을 채우고, 우리 측정이 리더보드와 일치하는지 검증(=BGE-M3로 sanity check)

### 트랙 B: 자체 한영 혼용 메모 셋 (실사용 분포) ⭐

공개 벤치는 위키·전문 도메인이라 우리 use case와 갭이 큼. **실제 판단은 이 트랙.**

- **데이터 구축:** (질문, 정답 메모) 쌍 100~300개
  - 방법 1: 실제 메모리 앱 로그/더미 메모 수집
  - 방법 2: 합성 — 한영 혼용 메모를 LLM으로 생성 후 각 메모에 대응 질문 생성
  - 한영 혼용 비율(예: 30%)·구어체·짧은 길이를 의도적으로 포함
- **메트릭:** hit-rate@1/3/5/10, nDCG@10
- **목적:** "공개 벤치 1등이 우리 데이터에서도 1등인가" 확인

---

## 3. 측정 항목 (모델 × 조건)

| 항목 | 측정 방법 | 비고 |
|---|---|---|
| **품질** | nDCG@10, Recall@10, hit-rate@k | 트랙 A/B |
| **추론 속도** | 문장당 ms (배치 1 / 32), CPU·GPU 각각 | 온디바이스는 CPU도 중요 |
| **메모리** | 피크 RAM (추론 시) | fp32 vs int8 |
| **모델 크기** | 디스크 MB | fp16 / int8 / (EmbeddingGemma Q4) |
| **차원 축소(MRL) 영향** | 768→256→128 각각 nDCG@10 | EmbeddingGemma·Qwen3·jina |
| **양자화 영향** | fp32 vs int8 nDCG@10 차이 | 온디바이스 핵심 — 연구노트 §7 미검증 항목 |

→ 결과로 **품질↔크기↔속도 trade-off 곡선**을 그려 최종 선택.

---

## 4. 환경 셋업

```bash
# Python 3.10+ / CUDA (RTX 3060 8GB)
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -U sentence-transformers mteb torch transformers accelerate
pip install -U optimum[onnxruntime]   # int8 양자화/ONNX
# EmbeddingGemma는 최신 transformers 필요할 수 있음(모델카드 확인)
# Qwen3-Embedding은 sentence-transformers 최신 + trust_remote_code 가능성
```

- ⚠️ **GPU 메모리:** 시작 전 `nvidia-smi`로 점유 확인, 8GB 확보. 560M 모델 fp16 추론은 ~1.2GB라 여유. 동시 로드는 피하고 모델 1개씩.
- ⚠️ 큰 코퍼스(MIRACL) 인코딩은 시간이 걸리니 배치·fp16 사용.

---

## 5. 디렉토리 구조 (제안)

```
similarity_train/
├── docs/
│   ├── research-ondevice-text-similarity.md   # 연구 노트
│   └── test-plan-korean-embedding-eval.md      # 이 문서
├── eval/
│   ├── models.py          # 모델 로더 (프롬프트 프리픽스 규약 포함)
│   ├── track_a_mteb.py    # 공개 벤치(mteb) 실행
│   ├── track_b_custom.py  # 자체 한영 혼용 셋 평가
│   ├── bench_speed_mem.py # 속도·메모리·양자화 측정
│   └── mrl_sweep.py       # 차원 축소(768→256→128) 스윕
├── data/
│   └── custom_memo_ko_en/ # 자체 (질문,메모) 쌍 + 한영 혼용
└── results/
    └── *.csv / *.md       # 측정 결과 (연구노트 §3.1로 역반영)
```

---

## 6. 단계별 체크리스트

- [ ] **S0. 환경 셋업** — venv, 라이브러리, GPU 확보, 모델 1개(mE5-small) 로드 smoke test
- [ ] **S1. sanity check** — BGE-M3로 트랙 A 1개 데이터셋(Ko-StrategyQA) 돌려 리더보드(79.40)와 ±오차 확인 → 파이프라인 신뢰성 확보
- [ ] **S2. 트랙 A 전체** — P0/P1 모델 × 5개 데이터셋 nDCG@10. **EmbeddingGemma·Qwen3 빈칸 채우기**
- [ ] **S3. 자체 데이터 구축** — 한영 혼용 (질문,메모) 100~300쌍 (수집 or 합성)
- [ ] **S4. 트랙 B** — 자체 셋에서 hit-rate@k. 공개 벤치 순위와 비교
- [ ] **S5. 속도·메모리·양자화** — fp32 vs int8, CPU vs GPU, MRL 차원 스윕
- [ ] **S6. 종합** — trade-off 표/곡선 → 최종 후보 1~2개 선정
- [ ] **S7. 역반영** — 결과를 연구 노트 §3.1 비교표·§8 권장사항에 업데이트, 커밋

---

## 7. 의사결정 기준 (S6에서 사용)

최종 후보는 아래를 만족하는 모델:
1. **품질:** 자체 한영 혼용 셋(트랙 B) hit-rate@5 ≥ 목표치(추후 설정, 예: 0.8)
2. **크기:** 양자화 후 디스크 ≤ ~300MB (모바일 현실)
3. **속도:** 모바일 CPU 기준 허용 지연 내 (대략 문장당 수십 ms)
4. **라이선스:** 배포 형태(상업/비상업)에 맞음 — jina-v3(CC-BY-NC) 같은 제약 확인

> 현재 가설: **EmbeddingGemma가 1·2·3을 만족하면 1순위.** 한국어 품질(1)이 부족하면 → mE5-small/large·BGE-M3와 비교 후, 필요 시 **LoRA 파인튜닝**(연구노트 §4.3)으로 보강.

---

## 8. 주의사항·함정

- **프롬프트 프리픽스 누락** = E5 계열 점수 폭락. 반드시 `query:`/`passage:` 적용.
- **정규화:** 코사인 유사도 전 임베딩 L2 정규화 필요(모델별 규약 확인).
- **양자화 ≠ 무손실:** 연구노트 §7에서 "양자화 후 한국어 품질 유지"는 **미검증**. S5에서 반드시 fp32 대비 측정.
- **공개 벤치 ≠ 우리 use case:** 위키/전문 도메인. 트랙 B(자체)가 최종 판단 근거.
- **단일 리더보드 의존:** su-park 수치는 third-party 재현. 우리 S1 sanity check로 교차검증.
- **모델 1개씩 로드:** 8GB에 여러 모델 동시 로드 금지.
