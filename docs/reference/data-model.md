# 데이터 모델 레퍼런스

> **범위:** 데이터셋, 전처리, 텐서 형상, 노이즈 스케줄, 체크포인트 구조. 파이프라인 설명은 [explanation/architecture.md](../explanation/architecture.md).
> **대상:** 데이터/텐서 흐름을 확인하는 개발자.
> **상태:** 구현 반영 — 검증: 정적 코드 대조 — 기준일 2026-12-19 (기준 커밋 `fa1712e`).

## 1. 데이터셋 · 분할 · 누수 경계

| 데이터셋 | 출처 / 라이선스·비공개 경계 | 분할·규모 | 형상 | 전처리 |
|---|---|---|---|---|
| MNIST | `torchvision.datasets.MNIST`(자동 다운로드, 공개 벤치마크·개인정보 없음, 원본 라이선스 `미확인`) | 공식 `train=True` 60,000장 → 학습, `train=False` 10,000장 → **검증(`val_loader`)으로 직접 사용**(별도 테스트셋 분리 없음) | `[1,28,28]` | `ToTensor` → `Normalize((0.5,),(0.5,))` = $[-1,1]$ |
| Swiss Roll | `sklearn.datasets.make_swiss_roll`(매 스텝 즉석 합성, 공개 합성 분포·개인정보 없음) | 고정 분할 없음(`batch_size`만큼 매 에폭 새로 생성, 평가 시 5,000개 별도 샘플링) | `[N,2]` | 차원 `[2,0]` 선택 후 `/10·[1,-1]` ≈ $[-2,2]$ |

- MNIST 라벨은 [dataset/dataloader.py](../../dataset/dataloader.py) `CustomDataset`이 제거한다(무조건부 생성, 클래스 분포 별도 리샘플링 없음 — 원본 클래스 분포 수치 `미확인`).
- Swiss Roll은 [scripts/test_swiss_roll.py](../../scripts/test_swiss_roll.py) `create_swiss_roll_dataset()`이 매 스텝 새로 생성한다.
- ⚠️ **분할·누수·시드 경계:** [scripts/train.py](../../scripts/train.py) `main()`은 별도 `train/val/test` 3분할을 두지 않고 MNIST 공식 테스트셋(`train=False`)을 `val_loader`로 그대로 쓰며, `val_loss`로 `_best.pth`를 선택하므로 모델 선택이 테스트셋에 노출된다. `shuffle=True` DataLoader와 Swiss Roll 샘플링 모두 난수 시드 고정이 없다([explanation/known-issues.md](../explanation/known-issues.md) §2 D4).

## 2. 노이즈 스케줄

### 2.1 MNIST ([networks/dpm.py](../../networks/dpm.py) `_initialize_diffusion_params()`)

| 버퍼 | 정의 | 형상 |
|---|---|---|
| `beta` | `linspace(beta_start, beta_end, T)` (선형) | `[T]` |
| `alpha` | `1 - beta` | `[T]` |
| `alpha_cum` | `cumprod(alpha)` = $\bar\alpha_t$ | `[T]` |

기본 $\beta\in[0.01,0.05]$, $T=1000$(학습 스크립트 기본값. `DiffusionModel` 클래스 시그니처 자체의 기본 인자는 `trajectory_length=2000`이지만 `scripts/train.py`가 항상 `args.trajectory_length`로 덮어써 실제 MNIST 실행 T는 1000이다 — [explanation/known-issues.md](../explanation/known-issues.md) §3 D8). 평균 $\beta\approx0.03$ → $\bar\alpha_T\approx e^{-30}\approx0$ 이라 $x^{(T)}\approx\mathcal N(0,I)$로 prior와 정합한다. 🟠 DDPM의 흔한 $[10^{-4},0.02]$보다 공격적이고, 2015 논문은 스케줄을 *학습*한다([explanation/known-issues.md](../explanation/known-issues.md) §2 D6).

### 2.2 Swiss Roll ([scripts/test_swiss_roll.py](../../scripts/test_swiss_roll.py) `DiffusionModel`)

`beta = sigmoid(linspace(-18,10,T)) · (beta_max - beta_min) + beta_min`, $\beta_\min=10^{-5}$, $\beta_\max=0.3$, $T=40$. (sigmoid 스케줄)

## 3. 텐서 형상 · I/O · 좌표계 규약

### 3.1 MNIST 파이프라인 (forward)

```text
x⁽⁰⁾            [B, 1, 28, 28]      입력(정규화 [-1,1])
forward_process → noisy_x [B,1,28,28], noise [B,1,28,28], t [1], alpha_cum_t [1,1,1,1]
MLP(x_t)        [B, 20, 28, 28]     20 = 2·n_colors·n_temporal_basis
 reshape        [B, 2, 1, 10, 28, 28]   (μ계수, logσ계수) × n_basis
get_mu_sigma →  mu [B,1,28,28], sigma [B,1,28,28]
```

> 🟠 `t`의 형상이 `[1]`이라 배치 전체가 같은 타임스텝을 공유한다([explanation/known-issues.md](../explanation/known-issues.md) §1 D3).

### 3.2 텐서·dtype·불일치 처리 표

| 경로 | 축 순서 | dtype | 값 범위·채널 의미 | 형상 불일치 시 처리 |
|---|---|---|---|---|
| MNIST 입력 `x` | `(B, C, H, W)` | `float32` (`ToTensor` 출력) | `[-1, 1]` 단일 그레이스케일 채널(`C=1`) | pad/crop/truncate 로직 없음 — `MultiscaleConvolution.forward()`는 `num_scales=4` reflect 패딩 전제라 너무 작은 해상도에서 `RuntimeError`([explanation/known-issues.md](../explanation/known-issues.md) §3 D9), `dpm.py` `get_mu_sigma()`는 `view(batch_size, 2, n_colors, n_temporal_basis, H, W)`로 정적 채널 수(`n_colors`)와 불일치 시 예외 발생 |
| `inpaint` 마스크 (`scripts/infer.py`) | 1D 평탄화(`(B*C*H*W,)`) | `bool` | `True`=원본 유지, `False`=재생성 영역 (좌/우 절반 분할) | `diffusion_step()` 내부에서 `reshape(mu.shape)` 수행 — 원소 수 불일치 시 `RuntimeError` |
| Swiss Roll `batch_data` | `(N, 2)` | 학습: `float32` (`.float()` 변환) / 시각화: `float64` (변환 누락) | 대략 `[-2, 2]`의 2D 좌표 `[z, -x]/10` (물리 좌표계/단위 없음) | `DiffusionEncoder` `nn.Linear(config.data_dim, ...)`에서 차원 불일치 시 `RuntimeError` |
| 좌표계 / 바운딩박스 | 해당 없음 | 해당 없음 | 픽셀·객체 박스 좌표계를 사용하지 않음 | 해당 없음 |

> 참고: `scripts/test_swiss_roll.py` `visualize_diffusion_steps()`는 `create_swiss_roll_dataset()`의 NumPy `float64` 출력을 `.float()` 없이 `torch.from_numpy()`로 넘기는 반면, `train_diffusion_model()`은 `.float()`으로 변환한다(실행 확인 `미실행`).

## 4. 체크포인트 구조

[scripts/trainer.py](../../scripts/trainer.py) `train_epoch()`가 저장하는 dict:

| 키 | 내용 |
|---|---|
| `epoch`, `batch` | 재개 위치 |
| `model_state_dict` | 모델 가중치 |
| `optimizer_state_dict` | Adam 상태 |
| `val_loss` | 검증 손실 |
| `args` | 학습 인자 네임스페이스 |

Swiss Roll([scripts/test_swiss_roll.py](../../scripts/test_swiss_roll.py) `save_model_checkpoint()`)은 `epoch`·`model_state_dict`·`optimizer_state_dict`·`metrics`를 저장한다.

> ⚠️ **저장 형식 충돌:** [scripts/train.py](../../scripts/train.py) `main()`은 학습 종료 직후 `checkpoints/{args.exp_name}_best.pth`에 `model.state_dict()`만 저장하므로, 기본 `save_dir='checkpoints'`일 때 [scripts/trainer.py](../../scripts/trainer.py) `train_epoch()`가 저장한 체크포인트 dict를 덮어쓴다(재개용 `optimizer_state_dict`·`epoch` 키 유실 가능, 정적 독해 기준).

## 5. 외부 아티팩트 · 재현성 · 평가 지표 규약

### 5.1 추적·외부 아티팩트 및 런타임 환경

| 항목 | 위치 / 선언 | 규모·버전 / 해시 | 비고 |
|---|---|---|---|
| MNIST 원본 데이터 | `data/MNIST/raw/` (Git 추적) | 8개 파일 (`63.46 MB`), 개별 SHA256 `미확인` | `train.py` 실행 시 없으면 자동 다운로드 |
| Swiss Roll 산출물 | `test/checkpoints/swiss_roll_diffusion/` 등 `test/` (Git 추적) | 103개 파일 (`104.95 MB`), 개별 체크포인트/플롯 해시 `미확인` | 사전학습 MNIST 가중치(`checkpoints/`)는 미추적 |
| 학습 로그·TensorBoard | `logs/` (5개 파일, `0.25 MB`), `runs/` (5개 파일, `6.38 MB`) | 재현용 config 스냅샷 SHA256 `미확인` | 런타임 산출물 Git 추적 상태 |
| 런타임·CUDA 환경 | [environment.yml](../../environment.yml) | `python=3.9`, `cudatoolkit=11.8`; `pytorch`·`torchvision`·`numpy`·`scikit-learn` 버전 **미핀**, `scipy` **미선언** | 기존 2026-06-17 CPU smoke test 기록은 PyTorch 2.9.1 / NumPy 2.2.6([explanation/known-issues.md](../explanation/known-issues.md) §4) |
| 시드·결정성 | [scripts/train.py](../../scripts/train.py) `main()`, [scripts/test_swiss_roll.py](../../scripts/test_swiss_roll.py) `train_diffusion_model()` | 난수 시드(`torch`/`numpy`/`random`) **미설정**, `torch.backends.cudnn.benchmark = True` | 비결정적 커널 선택 가능(GPU 재현성 `미확인`) |

### 5.2 평가 지표 규약 (코드 정의 기준, 실측치 미기재)

| 구현 | 지표(심볼) | 정의 | 평가셋·샘플 수 | 체크포인트·환경·출처 |
|---|---|---|---|---|
| MNIST | `cost_single_t` NLL (`scripts/trainer.py`, `scripts/validate.py`) | 임의 단일 `t`에서 $x^{(0)}$에 대한 `-Normal(mu, sigma).log_prob(x).mean()` | `train=False` 10,000장(`val_loader`) | 수치 `미실행` / `미측정` (FID·BPD 등 표준 생성 지표 코드 없음 → `해당 없음`) |
| Swiss Roll | `mmd_score` (`calculate_mmd_distance()`) | 가우시안 커널 폭 `0.1` 기반 MMD (best 선택 기준) | 즉석 생성 실제/생성 각 5,000개 | 수치 `미실행` / `미측정` |
| Swiss Roll | `manifold_coverage` (`calculate_manifold_coverage()`) | 실제 점 기준 1-NN 거리가 `0.1` 미만인 비율 | 즉석 생성 실제/생성 각 5,000개 | 수치 `미실행` / `미측정` |
| Swiss Roll | `wasserstein_distance` (`scipy.stats.wasserstein_distance`) | 2D 좌표를 1D로 평탄화한 근사 거리 | 즉석 생성 실제/생성 각 5,000개 | 수치 `미실행` / `미측정` |

> 참고: 이 문서에는 외부 논문·리포트의 단독 수치 인용이 없으며, 모든 학습·평가 실행 지표는 현재 `미실행` 상태다.

## 관련 문서

- [explanation/architecture.md](../explanation/architecture.md) · [explanation/diffusion-method.md](../explanation/diffusion-method.md)
