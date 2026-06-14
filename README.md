# DATA ANALYSIS

통계 기초부터 NumPy·Pandas·시각화·RFM 분석까지, 데이터 분석 전 과정을 학습한 기록.

## 학습 내용

| 폴더 | 주제 | 핵심 내용 |
|------|------|-----------|
| `a_intro` | 통계와 확률 기초 | 변량·도수분포표, 평균·분산·표준편차, 확률변수와 확률분포, 정규분포와 표준화 |
| `b_numpy` | NumPy | ndarray, 인덱싱, 정렬, 벡터와 내적, 선형대수 기초 |
| `c_pandas` | Pandas | DataFrame/Series, 전처리(결측·중복·이상치), 집계, 공공데이터 분석 |
| `d_visualization` | 데이터 시각화 | Matplotlib/Seaborn, 데이터 유형별 차트 선택, 가설 검증 보고서 |
| `e_rfm` | RFM 분석 | Recency·Frequency·Monetary 기반 고객 등급화와 마케팅 전략 |

## 사용 기술

| 구분 | 도구 |
|------|------|
| 언어 | Python |
| 데이터 처리 | NumPy, Pandas |
| 시각화 | Matplotlib, Seaborn |
| 전처리/스케일링 | scikit-learn (MinMaxScaler) |

---

## 데이터 시각화 (d_visualization)

`matplotlib`와 `seaborn`으로 데이터 유형에 맞는 차트를 선택해 시각화한다.

| 차트 | 용도 |
|------|------|
| `lineplot` | 시계열·추세 |
| `histplot` / `displot` | 분포 |
| `bar` / `barplot` | 범주별 비교 |
| `scatterplot` | 두 변수의 관계 |
| `violinplot` | 분포 + 밀도 |

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.family'] = 'Malgun Gothic'   # 한글 폰트
sns.scatterplot(data=df, x='위도', y='1인당_GDP')
plt.show()
```

### 실습 — 위도·1인당 GDP 가설 검증 보고서

> **가설**: 위도가 적도(0°)에서 멀어질수록 1인당 GDP는 상승한다. (World Data 2023, 192개국)

단순히 차트를 그리는 데 그치지 않고, **가설 수립 → 전처리 → 이상치 분석 → 시각화 → 결론 → 한계**까지 분석 전 과정을 정리했다.

**1. 전처리** — `GDP`·`인구수`를 문자열(`$`·쉼표)에서 `float`로 변환, 결측치는 `dropna`, `1인당_GDP` 산출, `위도`는 절대값으로(적도 기준 거리).

```python
global_df['GDP'] = global_df['GDP'].replace('\$', '', regex=True)
global_df['GDP'] = global_df['GDP'].replace(',', '', regex=True).astype(np.float64)

global_df = global_df[~global_df.GDP.isna()].reset_index(drop=True)   # 결측치 제거
global_df['1인당_GDP'] = global_df.GDP / global_df.인구수             # 파생 변수
global_df.위도 = global_df['위도'].abs()                              # 적도 기준 거리
```

**2. 기초 통계** — `describe()`로 GDP·인구가 평균 ≫ 중앙값인 **오른쪽 꼬리가 긴 분포(right-skewed)** 확인.

**3. 이상치 처리** — 1인당 GDP에 **IQR**을 적용하되, 제거하지 않고 두 그룹으로 분리(정상치 167개국 / 이상치 부국 25개국).

![전체 국가 산점도 — 소수 대국(미국·중국 등)이 분포를 지배해 대부분의 국가가 바닥에 깔린다](images/image1.PNG)

```python
gdp_Q1 = global_df.describe().T.loc['1인당_GDP', '25%']
gdp_Q3 = global_df.describe().T.loc['1인당_GDP', '75%']
upper_bound = gdp_Q3 + 1.5 * (gdp_Q3 - gdp_Q1)

condition = (global_df['1인당_GDP'] >= lower_bound) & (global_df['1인당_GDP'] <= upper_bound)
global_df_inners = global_df[condition]    # 정상치 167개국
global_df_outers = global_df[~condition]   # 이상치(부국) 25개국
```

**4. 시각화·결론** — `scatterplot`으로 두 그룹을 나란히 비교.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
sns.scatterplot(data=global_df_inners, x='위도', y='1인당_GDP', hue='인구수', ax=axes[0])
sns.scatterplot(data=global_df_outers, x='위도', y='1인당_GDP', hue='인구수', ax=axes[1])
plt.show()
```

![그룹 분리 산점도 — 정상치 167개국(좌) vs 이상치 부국 25개국(우)](images/images2.PNG)

- 정상치 그룹 → 가설 **약하게 지지**.
- 이상치 그룹(서유럽·북미·북유럽 선진국) → 중·고위도에 집중되어 가설 **강하게 지지**.
- 종합: 위도-GDP 경향은 **"경제 선진국 벨트의 지리적 편중 현상"** 으로 해석하는 것이 타당.

**5. 한계** — 위도는 지리적 변수일 뿐 GDP의 직접 원인이 아니며(제도·자원 등 혼재), 표본 불균형(167 vs 25)·단일 연도(2023) 데이터의 한계가 있다.

---

## RFM 분석 (e_rfm)

사용자별로 얼마나 **최근에(Recency)**, 얼마나 **자주(Frequency)**, 얼마나 **많은 금액(Monetary)**을 지출했는지로 고객을 분류하는 기법. 그룹별로 차별화된 마케팅 전략을 세울 때 쓴다.

### 분석 흐름 (`customer_personality_analysis`)

1. **전처리**: 결측치(중앙값 대체) · 중복 검사 · 이상치 제거(IQR) · 불필요 컬럼 정리
2. **파생 변수**: `Age`, `Childhome`, `Frequency`(구매 횟수 합), `Monetary`(지출 합)
3. **RFM 추출** → **정규화**(`MinMaxScaler`로 0~1 스케일) → **등급화**(Diamond·VIP·Gold·Silver·Bronze)

```python
from sklearn.preprocessing import MinMaxScaler

# RFM 정규화 (0~1 스케일)
cp_rfm_df = cp_df[['Recency', 'Frequency', 'Monetary']]
rfm_normalization = MinMaxScaler().fit_transform(cp_rfm_df)

# RFM 점수 합(Total)으로 등급(Grade) 부여 후 배지로 변환
cp_df['Grade'] = cp_df.Total.apply(get_grade)
cp_df['Badge'] = cp_df.Grade.replace([1, 2, 3, 4, 5],
                                     ['VIP', 'Diamond', 'Gold', 'Silver', 'Bronze'])
```

### 마케팅 전략 제안 (결과)

- 웹 방문이 적은 `Diamond`·`VIP` → 사이트 사용성 개선으로 이탈 방지
- 연령이 낮은 `Bronze`·`Silver` → 현대적인 제품·서비스 홍보
- 교육 수준이 높은 고객 → 전문적이고 깊이 있는 콘텐츠 제공
- 결혼·자녀 여부에 따른 타겟팅 광고 캠페인 구성
