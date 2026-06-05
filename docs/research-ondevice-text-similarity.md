# 온디바이스 텍스트 유사도 모델 — 연구 노트

> **상태:** 사전조사 진행 중 (Living Document)
> **최종 업데이트:** 2026-06-05 (v3)
> **목적:** 모바일 온디바이스에서 텍스트 유사도(의미 검색)를 수행할 모델을 선정하기 위한 사전조사·의사결정 기록. 연구가 진행되며 계속 갱신한다.
> **연계 문서:** [테스트 실행 계획](test-plan-korean-embedding-eval.md)

---

## 목차

1. [연구 목표·요구사항](#1-연구-목표요구사항)
2. [확립된 핵심 개념](#2-확립된-핵심-개념-사전조사-결론)
3. [모델 조사 결과 (deep-research)](#3-모델-조사-결과-deep-research)
4. [학습 전략 — 학습이 필요한가?](#4-학습-전략--학습이-필요한가)
5. [검색 파이프라인 vs 모델 학습](#5-검색-파이프라인-vs-모델-학습)
6. [전략 — "구글을 이기지 말고 올라타라"](#6-전략--구글을-이기지-말고-올라타라)
7. [검증 상태: 확정 / 기각 / 미검증](#7-검증-상태-확정--기각--미검증)
8. [현재까지의 권장사항](#8-현재까지의-권장사항)
9. [열린 질문 · 다음 단계](#9-열린-질문--다음-단계)
10. [출처](#10-출처)
11. [변경 이력](#11-변경-이력)

---

## 1. 연구 목표·요구사항

### 1.1 제품 맥락 (use case 확정)

**개인 메모리 앱** — 사용자가 일상적으로 한 발화·메모를 저장해두고, 나중에 질문으로 검색해 꺼내는 앱. (Zep.ai와 같은 **TKG(Temporal Knowledge Graph) 메모리 앱** 맥락)

이 use case의 결정적 특성 3가지:

| 특성 | 함의 |
|---|---|
| **도메인이 무한히 넓음** | 사용자가 무슨 얘기든 할 수 있음 → 특정 도메인 특화가 아니라 **일반 도메인** |
| **한영 혼용 (code-switching)** | "그 카페 vibe 좋았는데" — 한국인 실사용 텍스트는 한·영이 섞임 |
| **시간 맥락 존재** | "지난주에", "작년 여름" — 검색에 시간 차원이 필요 (TKG의 존재 이유) |

### 1.2 요구사항

| 항목 | 내용 | 확정 여부 |
|---|---|---|
| **무엇을** | 텍스트 유사도 측정 모델을 모바일에 탑재 | ✅ 확정 |
| **용도** | 질문 ↔ 저장된 메모 **의미 검색(semantic search / retrieval)** | ✅ 확정 |
| **제품** | 개인 메모리 앱 (Zep.ai형 TKG) | ✅ 확정 |
| **배포 환경** | 모바일 **온디바이스** (오프라인 동작 전제) | ✅ 확정 |
| **대상 언어** | 한국어 중심 + **한영 혼용** | ✅ 확정 |
| **도메인** | 일반(넓음) — 특정 분야 특화 아님 | ✅ 확정 |
| **실험 환경** | 로컬 PC: **RTX 3060 8GB** (평가·LoRA 파인튜닝용. 모바일 후보 ~600M↓는 충분) | ✅ 확정 |
| **모델 크기 상한** | 모바일 타겟 기준 **~600M 이하** 우선 (양자화 후 ~300MB↓ 지향) | 🔶 잠정 |
| **품질 기준선** | 미정 (한국어 hit-rate@k / nDCG@10 목표치 추후 설정) | ⬜ 미정 |
| **라이선스 제약** | 상업 배포 여부 미정 (jina-v3 등 비상업 라이선스 모델 주의) | ⬜ 미정 |

---

## 2. 확립된 핵심 개념 (사전조사 결론)

### 2.1 "텍스트 유사도"엔 생성형 LLM이 아니라 임베딩 모델을 쓴다

- **생성형 LLM (GPT·Gemma·Llama 류, 디코더):** 텍스트를 *만들어내는* 모델. 유사도 측정엔 비효율적·과함.
- **임베딩 모델 (BERT 류, 인코더):** 텍스트를 *벡터 하나로 압축*. 두 벡터의 코사인 유사도로 닮은 정도를 잰다. **온디바이스 텍스트 유사도는 거의 100% 이쪽.**
- 따라서 조사 키워드는 "작은 LLM"이 아니라 **"작은 문장 임베딩 모델(sentence embedding model)"**.

### 2.2 임베딩 방식 두 가지

- **Bi-encoder (임베딩):** 각 텍스트를 독립적으로 벡터화 → 미리 계산해두고 빠르게 비교. **검색용 표준.** ← 우리가 쓸 방식
- **Cross-encoder:** 두 텍스트를 함께 입력해 점수 직접 출력. 더 정확하지만 모든 쌍을 매번 재계산 → 느림. (대규모 검색엔 부적합, 재순위(rerank)에만 제한적 사용)

### 2.3 아키텍처보다 "학습 레시피"가 품질을 가른다

- 작은 임베딩 모델들(MiniLM·BGE·GTE·E5 등)은 **대부분 같은 BERT 계열 Transformer 인코더** 뼈대를 공유. → **아키텍처 자체의 차이는 작다.**
- 품질 차이를 만드는 주 요인: ① 학습 데이터 & 방법(contrastive) ② 모델 크기·차원 ③ 다국어 커버리지 ④ 풀링 방식.

### 2.4 그래도 "실용적으로" 중요한 아키텍처 선택지

- **인코더 vs 디코더:** 인코더(양방향)가 유사도에 전통적으로 유리. 디코더-LLM 기반 임베딩이 최신 SOTA지만 크기 큼(7B급)이라 모바일 부적합.
- **Matryoshka(MRL):** 768차원을 128로 잘라 써도 성능 유지 → 저장공간·속도 직접 절약.
- **컨텍스트 길이 / 양자화 친화성.**

---

## 3. 모델 조사 결과 (deep-research)

> **1차** (2026-06-05): 임베딩 개념·학습방식·EmbeddingGemma·한국어 일반. 19소스→93주장→25검증.
> **2차** (2026-06-05): 한국어 retrieval 실측 점수 종합. 21소스→105주장→25검증(24 confirmed).

### 3.1 한국어 retrieval 종합 비교표 ⭐

#### (A) 한국어 retrieval 성능 — 한국어 MTEB 리더보드 nDCG@10 (실측)

출처: [su-park/mteb_ko_leaderboard](https://github.com/su-park/mteb_ko_leaderboard). 높을수록 좋음(0~100).

| 모델 | 파라미터 | Ko-StrategyQA | XPQA (한영) | PublicHealthQA | Belebele | MIRACL | 비고 |
|---|---|---|---|---|---|---|---|
| **KoE5** | 560M | 79.76 | 36.13 | 84.49 | **94.41** | — | 한국어 파인튜닝(mE5-large 기반) |
| **multilingual-e5-large** | 560M | **79.82** | 36.99 | 82.88 | 94.18 | — | base 다국어 |
| **BGE-M3** | 568M | 79.40 | 36.15 | 80.41 | 93.18 | **70.14** | 유일하게 MIRACL 측정됨 |
| **jina-embeddings-v3** | ~570M | 78.35 | **41.67** | **87.92** | 91.98 | — | 한영(XPQA)·보건 선두, **비상업 라이선스** |
| **EmbeddingGemma** | 308M | 🔴 미측정 | 🔴 미측정 | 🔴 미측정 | 🔴 미측정 | 🔴 미측정 | **직접 평가 필요** (모바일 최적) |
| **Qwen3-Embedding-0.6B** | ~596M | 🔴 미측정 | 🔴 미측정 | 🔴 미측정 | 🔴 미측정 | 🔴 미측정 | aggregate MTEB-multi 64.6만 공개 |
| multilingual-e5-small | 118M | (하위권) | — | — | — | — | 경량, 한국어 약함 |

> ⚠️ **평균 직접 비교 주의:** KoE5·mE5-large·jina-v3는 MIRACL 미측정이라 5개 평균을 BGE-M3와 직접 비교하면 안 됨. 4개 공통 데이터셋 평균은 mE5-large 0.664 ≈ KoE5 0.660로 **사실상 동률**.
> 🔴 **핵심:** 모바일 최적 2모델(EmbeddingGemma 308M·Qwen3-0.6B)은 **한국어 공식 점수 자체가 없음** → 이 표의 가장 중요한 칸이 비어 있고, **그게 이 프로젝트가 직접 테스트해야 하는 이유**(§3.3).

#### (B) 스펙·온디바이스 적합성

| 모델 | 파라미터 | 차원(MRL) | 최대토큰 | 양자화 디스크 / RAM | 출시 | 라이선스 | 모바일 |
|---|---|---|---|---|---|---|---|
| **EmbeddingGemma** | 308M | 768→512/256/128 | 2048 | Q4 **278MB** / Q8 329MB / RAM **<200MB**(QAT) | 2025.09 | Gemma* | ✅✅ 최적 |
| multilingual-e5-small | 118M | 384 | 512 | int8 ONNX **118MB** | 2024 | MIT | ✅✅ |
| multilingual-e5-base | 278M | 768 | 512 | int8 ~280MB | 2024 | MIT | ✅ |
| gte-multilingual-base | 305M | 768 | 8192 | int8 ~300MB | 2024 | Apache-2.0 | ✅ (미조사) |
| Qwen3-Embedding-0.6B | ~596M | 32–1024 | 32768 | int8 ~600MB | 2025.06 | Apache-2.0 | 🔶 경계 |
| multilingual-e5-large | 560M | 1024 | 512 | int8 ~560MB | 2024 | MIT | 🔶 경계 |
| KoE5 | 560M | 1024 | 512 | int8 ~560MB | 2024 | MIT* | 🔶 경계 |
| BGE-M3 | 568M | 1024 | 8192 | int8 ~560MB | 2024.02 | MIT | 🔶 경계 |
| jina-embeddings-v3 | ~570M | 1024 | 8192 | int8 ~570MB | 2024.09 | **CC-BY-NC** 🚫상업 | 🔶 경계 |

\* 라이선스 확인 필요: **EmbeddingGemma=Gemma Terms**(상업 가능하나 사용제한 정책 있음), **jina-v3=CC-BY-NC-4.0(비상업, 상업앱 탈락 가능)**, KoE5=베이스(mE5) 따름 추정.

### 3.2 한국어 평가 데이터셋 (nDCG@10 측정에 쓰임)

| 데이터셋 | 내용 | 도메인 | 한영 혼용 관련 |
|---|---|---|---|
| **Ko-StrategyQA** | 오픈도메인 multi-hop 전략 QA | 위키 상식 | 보통 |
| **MIRACL-ko** | 위키백과 passage retrieval (한국어 split) | 위키 | 낮음 |
| **Belebele-ko** | 독해 passage 선택 | 일반 독해 | 낮음 |
| **PublicHealthQA** | 공중보건 QA | 의료 | 낮음 |
| **XPQA** | **cross-lingual 제품 QA** | 커머스 | ⭐ **가장 높음 (KO-EN)** |

⚠️ **도메인 갭:** 전부 위키·공공·전문 도메인 → 우리 use case(**개인 메모·구어체·한영 혼용**)와 다름. 공개 벤치는 **상대 순위 참고용**, 최종은 **자체 데이터 평가** 필수. (XPQA가 한영 혼용에 그나마 가깝지만 전반적으로 점수가 낮은 hard set이라 절대값 해석 주의)

### 3.3 🔴 핵심 딜레마 — "모바일 최적 ↔ 한국어 검증"의 공백

```
모바일에 가장 적합        한국어 retrieval 검증됨
─────────────────        ─────────────────────
EmbeddingGemma 308M ✅    KoE5 560M ✅
Qwen3-0.6B ~596M  ✅      multilingual-e5-large 560M ✅
                          BGE-M3 568M ✅
       ↑                  jina-v3 ~570M ✅
   한국어 점수 없음 🔴            ↑
                          크기가 모바일 경계~초과 🔶
```

- **검증된 한국어 강자는 다 ~560-570M** → 모바일엔 무겁다(int8로도 ~560MB).
- **가장 가벼운 EmbeddingGemma(308M, Q4 278MB)는 한국어 점수가 없다.**
- → **이 공백을 메우는 게 이 프로젝트의 핵심 실험:** EmbeddingGemma(및 mE5-small, Qwen3-0.6B)의 한국어 retrieval을 **우리가 직접 측정**해서, "가벼운데 한국어도 되는가"를 확인. ([테스트 계획](test-plan-korean-embedding-eval.md))

### 3.4 한영 혼용(code-switching) 관점

- 공개 지표 중 **XPQA(cross-lingual KO-EN)**가 한영 혼용에 가장 근접. 여기서 **jina-v3 41.67로 선두**, 나머지 36~37.
- 다만 XPQA는 제품 QA라 우리(개인 메모)와 도메인이 다르고, 절대값이 낮은 hard set.
- 다국어 모델이 한국어 특화 모델보다 한영 혼용에 유리하다는 §6 가설은 **여전히 자체 검증 필요**(공개 데이터로는 직접 확인 안 됨).

### 3.5 similarity 전용 학습인가, 범용 foundation인가? (1차)

**거의 전부 "유사도/검색 전용으로 추가 학습된" 모델.** `[범용 인코더] → [contrastive 전용 학습]` 레시피:
- all-MiniLM-L6-v2 = MiniLM + 11.7억 쌍 contrastive
- E5/mE5 = MiniLM·BERT·XLM-R + CCPairs 약지도→지도 **2단계**
- BGE-M3 = XLM-RoBERTa-large 파인튜닝
- KoE5 = mE5-large를 한국어로 추가 파인튜닝
- SimCSE/KoSimCSE = 패러다임 원형(BERT/RoBERTa + contrastive)

### 3.6 EmbeddingGemma 심층 (1차+2차)

- **아키텍처:** Gemma 3(디코더)를 **양방향 인코더로 개조** + Gemini Embedding에서 **distillation** + 체크포인트 merging. 308M(본체 ~100M + 임베딩 ~200M), 768차원(MRL 512/256/128), 2048토큰.
- **성능:** MTEB 다국어 sub-500M **1위**(2026 중반까지 유지), 560M급과 대등. **단 한국어 nDCG@10 공식 점수 없음.**
- **온디바이스:** QAT로 RAM **<200MB**(<1% 품질저하), GGUF 디스크 Q4_0 278MB / Q8_0 329MB / BF16 612MB. EdgeTPU 256토큰 **<15ms**.

---

## 4. 학습 전략 — 학습이 필요한가?

### 4.1 학습엔 3단계 사다리가 있다 (우리는 맨 아래에서 시작)

| 단계 | 무엇 | 데이터 | 리소스 | 누가 |
|---|---|---|---|---|
| **0. 그냥 쓴다** (권장 출발점) | 학습된 모델로 임베딩만 추출 | **불필요** | **GPU 0** | 우리 |
| **1. 파인튜닝** (품질 부족 시) | 내 데이터로 살짝 더 학습 | 쌍 **수백~수만** | **GPU 1장** (3060 8GB로 충분), 수십분~수시간 | 우리 (선택) |
| **2. 밑바닥 학습** | 인코더를 임베딩 모델로 제작 | **수억~10억 쌍** | **GPU 수십~수백장, 수일~수주** | 구글·BAAI (우리 ❌) |

### 4.2 ⚠️ 중대한 역설 — "넓은 도메인 → 바닥부터 학습"은 거꾸로다

```
좁고 특수한 도메인 → 베이스가 모름 → 파인튜닝 필요
넓고 일반적인 도메인 → 베이스가 이미 학습함 → 그냥 쓰면 됨  ← 우리
```
이유: ① 일반화는 베이스 모델이 이미 보유한 자산 ② 바닥부터 하면 데이터 열세로 오히려 나빠짐 ③ "많은 데이터"는 이미 베이스 안에 있음. → **넓은 도메인일수록 바닥학습은 최악, 0단계가 정답.**

### 4.3 파인튜닝한다면 — 일반 도메인에선 "분포·태스크 적응"

- 짧은 구어체 질문 ↔ 단편 메모 형태 매칭 / 한영 혼용 분포 적응.
- 실제 (질문, 관련 메모) 쌍 수천 개 + in-batch negatives + **LoRA**. GPU 1장 몇 시간.
- ⚠️ 과한 파인튜닝 = 일반화 손상(catastrophic forgetting). 가볍게.

### 4.4 데이터셋 — 만든다면

- **비유사 쌍은 안 만들어도 됨:** `MultipleNegativesRankingLoss`의 in-batch negatives가 자동 처리. **positive 쌍만** 모으면 됨.
- **한국어 출처:** KorQuAD(질문-문단), KorNLI/KorSTS, KLUE, AI Hub, 자체 로그.
- **합성:** 문서를 LLM에 주고 "이 문서에 답하는 질문 생성" → (질문,문서) positive 자동 생성.

---

## 5. 검색 파이프라인 vs 모델 학습

**메모리 앱 품질은 모델 교체보다 검색 파이프라인이 더 크게 좌우(ROI 우위).**

| 레버 | 설명 | 메모리 앱에서 중요한 이유 |
|---|---|---|
| **하이브리드 검색** | 임베딩(의미) + BM25/키워드 | 사람 이름·장소·약어 많음 → 순수 임베딩 약함 |
| **청킹 전략** | 메모를 어떻게 쪼개 임베딩 | 검색 단위가 품질 좌우 |
| **메타데이터/시간 필터** | "지난주" 등 | 임베딩으론 못 잡음 → **TKG 존재 이유** |
| **Reranker** | top-k를 cross-encoder로 재정렬 | 정밀도 향상 |

---

## 6. 전략 — "구글을 이기지 말고 올라타라"

### 6.1 게임이 두 개다

| | 게임 A: 범용 임베딩 SOTA | 게임 B: 내 앱의 한영 혼용 검색 |
|---|---|---|
| 상대 | 구글·MS·BAAI | **없음 (나만의 niche)** |
| 자원 | 수백 GPU, 10억 쌍 | GPU 1장, 수천 쌍 |
| 승산 | ❌ 거의 불가능 | ✅ 현실적으로 가능 |

### 6.2 전략 요약

```
구글/BAAI 다국어 베이스 모델  (일반화·다국어를 공짜로 흡수)
        +  나만의 얇은 층:
   · 한영 혼용 개인 메모에 LoRA 파인튜닝 (수천 쌍, GPU 1장)
   · 하이브리드 검색 + 시간 필터(TKG) + reranking
        =  "내 niche에선" 구글 범용 모델보다 나은 검색
```
- **못 이기는 곳:** 범용 임베딩 품질 → 인정하고 **베이스로 쓴다.**
- **이길 수 있는 곳:** 한영 혼용+개인 메모+시간 맥락 → 파인튜닝+파이프라인으로 **가능.**

---

## 7. 검증 상태: 확정 / 기각 / 미검증

### ✅ 확정 (적대적 검증 통과)
- 한국어 retrieval은 한국어 MTEB(su-park) nDCG@10 5개 데이터셋(Ko-StrategyQA/XPQA/PublicHealthQA/Belebele/MIRACL)으로 측정.
- BGE-M3(568M·1024d·8192tok)·KoE5·mE5-large·jina-v3가 측정된 한국어 retrieval 상위권. 4개 공통 평균 mE5-large≈KoE5 동률.
- jina-v3가 XPQA(한영)·PublicHealthQA 선두.
- EmbeddingGemma: 308M, QAT RAM<200MB, GGUF Q4 278MB, sub-500M MTEB 1위.
- Qwen3-Embedding-0.6B: ~596M, 1024d, 32K context, MRL 32-1024, instruction-aware. 0.6B/4B/8B.
- mE5 3종(118/278/560M), 한국어 포함. e5-small int8 ONNX 118MB.
- 작은 임베딩 모델 = foundation 인코더 + contrastive 전용 학습.

### ❌ 기각 / 🔴 미측정으로 확정
- 🔴 **EmbeddingGemma·Qwen3-0.6B의 한국어 retrieval 점수는 공식적으로 없음** (가장 결정적인 공백).
- (기각) e5-small의 arm64 ONNX 파일명이 "모바일 전용 커널"이라는 주장 — 0-3, 그냥 generic int8 그래프.
- (1차) "EmbeddingGemma 한국어 절대품질 충분" / "양자화 후 품질 우위 유지" — 미검증.

### ⬜ 미검증 / 조사 공백 (2차에서도 안 잡힌 것)
- **KURE/KURE-v1** (고려대, 한국어 retrieval 특화) — 점수·스펙 미수집 (소스엔 있었으나 claim 미추출)
- snowflake-arctic-embed-l-v2.0(-ko), gte-multilingual-base, Kanana(카카오), ko-sroberta, KoSimCSE, Qwen3-4B
- 각 모델 라이선스 정밀 확인 (jina-v3 비상업, EmbeddingGemma Gemma terms)
- 리더보드는 단일 third-party(su-park) 재현 — 독립 재실행 안 됨

---

## 8. 현재까지의 권장사항

**전략:** 바닥부터 학습 ❌ → **다국어 베이스 + 얇은 LoRA + 검색 파이프라인** ✅

**후보 우선순위 (테스트 대상):**

| 순위 | 모델 | 이유 | 리스크 |
|---|---|---|---|
| 1 | **EmbeddingGemma 308M** | 모바일 최적(Q4 278MB), sub-500M SOTA | 한국어 점수 미검증 → **직접 측정** |
| 2 | **multilingual-e5-small 118M** | 최경량, 한국어 됨, MIT | 품질은 large보다 낮음 |
| 3 | **BGE-M3 / KoE5 560M** | 한국어 검증 상위 | 모바일엔 무거움(품질 상한 기준선) |
| 4 | **Qwen3-Embedding-0.6B** | 최신, 32K, MRL | 한국어 미검증, 0.6B |
| 참고 | jina-v3 | 한영(XPQA) 선두 | **비상업 라이선스** 확인 필수 |

**행동 순서:**
1. **(GPU 거의 0)** 후보들로 한국어 MTEB 방식 nDCG@10 자체 측정 — **특히 EmbeddingGemma의 빈칸 채우기**
2. 자체 한영 혼용 메모 셋 구축 → 실사용 분포에서 재평가
3. 부족하면 **LoRA 파인튜닝**(수천 쌍)
4. 검색 파이프라인(하이브리드+시간필터+reranker) 병행
5. 온디바이스 변환(양자화/MRL) 후 한국어 held-out 재검증

→ 상세 실행: **[테스트 실행 계획](test-plan-korean-embedding-eval.md)**

---

## 9. 열린 질문 · 다음 단계

### 열린 질문 (2차 deep-research 도출)
1. 🔴 **EmbeddingGemma·Qwen3-0.6B의 한국어 nDCG@10은?** (가장 결정적 — 직접 측정으로 해결 예정)
2. **KURE/KURE-v1**이 BGE-M3·KoE5 대비 한국어에서 어떤가? 스펙·라이선스는?
3. snowflake-arctic-embed-l-v2.0-ko, gte-multilingual-base(305M), Kanana의 한국어 점수·스펙?
4. 각 모델 라이선스(상업 배포 가능 여부) 정밀 확인?

### 다음 단계
- ✅ **확정:** 다른 세션에서 [테스트 실행 계획](test-plan-korean-embedding-eval.md)에 따라 직접 평가 수행
- (옵션) KURE·gte-multilingual·snowflake-ko 3차 조사로 표 공백 채우기
- (옵션) 모바일 배포 스택(ONNX/TFLite/llama.cpp) 심화

---

## 10. 출처

### 1차 자료 (논문·공식)
- [arXiv:2104.08821 — SimCSE](https://arxiv.org/pdf/2104.08821)
- [arXiv:2212.03533 — E5](https://arxiv.org/abs/2212.03533) / [arXiv:2402.05672 — multilingual E5](https://arxiv.org/pdf/2402.05672)
- [arXiv:2402.03216 — BGE-M3](https://arxiv.org/abs/2402.03216)
- [arXiv:2409.10173 — jina-embeddings-v3](https://arxiv.org/abs/2409.10173)
- [arXiv:2509.20354 — EmbeddingGemma](https://arxiv.org/pdf/2509.20354)
- [Google: EmbeddingGemma 모델카드](https://ai.google.dev/gemma/docs/embeddinggemma/model_card) / [블로그](https://developers.googleblog.com/introducing-embeddinggemma/)
- [HF: Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) / [Qwen3 블로그](https://qwenlm.github.io/blog/qwen3-embedding/)
- [HF: BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) / [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- [HF: EmbeddingGemma GGUF (unsloth)](https://huggingface.co/unsloth/embeddinggemma-300m-GGUF)

### 한국어 벤치마크·리소스·모델
- [한국어 MTEB 리더보드 (su-park)](https://github.com/su-park/mteb_ko_leaderboard) ⭐ nDCG@10 출처
- [KURE — 한국어 retrieval (nlpai-lab)](https://github.com/nlpai-lab/KURE) / [KURE-v1](https://huggingface.co/nlpai-lab/KURE-v1)
- [HF: Ko-StrategyQA 데이터셋](https://huggingface.co/datasets/mteb/Ko-StrategyQA)
- [HF: snowflake-arctic-embed-l-v2.0-ko (dragonkue)](https://huggingface.co/dragonkue/snowflake-arctic-embed-l-v2.0-ko)
- KoE5 — nlpai-lab/KoE5 (multilingual-e5-large 한국어 파인튜닝)

---

## 11. 변경 이력

| 날짜 | 버전 | 내용 |
|---|---|---|
| 2026-06-05 | v1 | 초안. 1차 deep-research(임베딩 개념·학습방식·EmbeddingGemma·한국어 일반). |
| 2026-06-05 | v2 | use case 확정(개인 메모리 앱/Zep.ai형 TKG, 한영 혼용, 일반 도메인). §4 학습 전략, §5 검색 파이프라인, §6 전략 추가. |
| 2026-06-05 | v3 | 2차 deep-research(한국어 retrieval 실측). §3.1 한국어 종합 비교표(nDCG@10), §3.2 평가 데이터셋, §3.3 핵심 딜레마(모바일↔한국어 공백), §3.4 한영 혼용. RTX 3060 8GB 실험환경 명시. [테스트 실행 계획] 문서 연계. |
