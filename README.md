# 축출과 양자화를 결합한 KV 캐시 압축: value 반영 축출의 효과 (재현 코드)

같은 KV 캐시 메모리에서 토큰 축출과 양자화를 결합할 때, 축출 방법(CriticalKV, PyramidKV, SnapKV)과
정밀도(bf16, 8, 4, 2비트)에 따라 장문맥 정확도가 어떻게 달라지는지 분석한 학위논문의 실험 재현 코드입니다.

## 실험 설정

| 항목 | 설정 |
|---|---|
| 모델 | Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct, Qwen3-8B (사고 모드 끔) |
| 데이터 | LongBench 10개 과제, 과제당 100개 표본, 프롬프트 최대 10,000 토큰 |
| 축출 | kvpress 0.5.4 (관측 창 32), CriticalKV는 SnapKV 기반 2단계 선택 (first_stage_ratio 0.5) |
| 양자화 | transformers 양자화 캐시 + HQQ 백엔드, key와 value 모두 토큰 단위 그룹 64, 최근 32개 토큰은 원래 정밀도 |
| 동일 메모리 동작점 | bf16 유지 10%, 8비트 20%, 4비트 40%, 2비트 80% |
| 환경 | GPU 1장(24 GB)에 모델 하나, bf16, FlashAttention-2 |

## 설치와 데이터

```bash
pip install -r requirements.txt
python extension/code/experiments/fetch_longbench.py      # data/longbench/data 에 내려받음
export LONGBENCH_DATA=$PWD/data/longbench/data
pytest tests
```

결과 파일은 `extension/results/<폴더>/`에 JSON으로 저장됩니다. 아래 명령은 모델 하나 기준이며,
`--model`을 `mistralai/Mistral-7B-Instruct-v0.3`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`로 바꿔 세 모델에 반복합니다.
`E=extension/code/experiments`로 두고 실행합니다.

## 1. 동일 메모리 정확도 (제Ⅳ장)

| 결과 | 명령 |
|---|---|
| 비압축(FullKV), SnapKV와 CriticalKV의 bf16 유지 비율 5~50% | `python $E/run_perf_value_aware.py --model M --paired-suite --outdir extension/results/paired_v1` |
| CriticalKV bf16 (유지 10, 20, 40%) | `python $E/run_perf_value_aware.py --model M --quant-isomem --outdir extension/results/quant_isomem_v1` |
| CriticalKV 8비트 | `python $E/quant_real_backend_confirm.py --model M` |
| PyramidKV bf16, 8, 4비트와 CriticalKV 4비트 | `python $E/exp_pyramidkv_headtohead.py --model M` |
| CriticalKV와 PyramidKV 2비트 | `python $E/exp_thesis_gapfill.py --model M --rows CriticalKV_hqq2bit,PyramidKV_hqq2bit --tag e1` |
| Qwen3-8B 비압축 | `python $E/exp_thesis_gapfill.py --model Qwen/Qwen3-8B --rows FullKV --tag e2` |
| SnapKV 네 동작점 (차이의 분해) | `python $E/exp_thesis_gapfill.py --model M --rows R --tag R --outdir extension/results/thesis_snapkv_v1` (R = `SnapKV_bf16`, `SnapKV_hqq8bit`, `SnapKV_hqq4bit`, `SnapKV_hqq2bit`) |

## 2. 메모리와 지연시간 (제Ⅳ장)

| 결과 | 명령 |
|---|---|
| KV 메모리, TTFT, TPOT (8,000 토큰) | `python $E/exp_thesis_latency_memory.py --model M` |
| 디코딩 컴파일 설정의 정확도 (8비트, 4비트) | `python $E/quant_compile_confirm.py --model M`, `python $E/quant_compile_confirm_4bit.py --model M` |

## 3. 원인 분석 (제Ⅴ장)

| 결과 | 명령 |
|---|---|
| 축출 방법별 정답 문단 유지율 (passage_retrieval_en) | `python $E/probe_gold_span_selectors.py --model M` |
| 정답 문단과 나머지 토큰의 양자화 상대 오차 | `python $E/probe_gold_span_quant_error_hqq_v2.py --model M` |
| key 채널 단위 양자화의 오차 | `python $E/probe_gold_span_quant_error_kivi.py --model M` |
| 선택 불일치도 | `python $E/probe_selection_overlap.py --model M --n 100` |
| key 양자화 단위에 따른 정확도 | `python $E/exp_kivi_axis.py --model M --rows R --tag R` (R = `CriticalKV_hqq4_tok`, `CriticalKV_hqq4_ch`, `CriticalKV_hqq2_tok`, `CriticalKV_hqq2_ch`, `PyramidKV_hqq4_ch`, `PyramidKV_hqq2_ch`) |
| 정답과 오답 표본의 유지율 차이 D | `python $E/analyze_dependence_kivi.py` (위의 정확도와 유지율 결과 필요) |
| Qwen3-8B 샘플링 디코딩 확인 | `python $E/diag_qwen3_sampling.py` |

## 4. 통계 검정

두 결과의 차이와 95% 신뢰구간, 유의확률은 표본 단위 쌍체 부트스트랩(10,000회)으로 계산합니다.

```bash
python $E/paired_bootstrap.py <A JSON> <A 방법> <A 행> <B JSON> <B 방법> <B 행>
# 예: 4비트 CriticalKV 구성과 PyramidKV 구성
python $E/paired_bootstrap.py \
  extension/results/pyramidkv_headtohead_v1/value_aware_Mistral-7B-Instruct-v0.3.json CriticalKV_hqq4bit CriticalKV_hqq4bit \
  extension/results/pyramidkv_headtohead_v1/value_aware_Mistral-7B-Instruct-v0.3.json PyramidKV_hqq4bit PyramidKV_hqq4bit
```

## 구성

| 경로 | 내용 |
|---|---|
| `extension/code/experiments/` | 위 실험 스크립트 |
| `extension/code/common/` | HQQ 양자화 왕복, key 채널 단위 양자화 캐시, KV 메모리 측정, Qwen3 사고 모드 처리, 샘플링 디코딩, 선택 불일치도 |
| `extension/code/value_aware/` | 양자화 오차 측정 함수 |
| `extension/code/src/eval/` | LongBench 데이터 로더와 공식 평가 함수 ([THUDM/LongBench](https://github.com/THUDM/LongBench)) |
| `tests/` | 단위 테스트 |
