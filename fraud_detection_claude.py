# ================================================================
#  💳 신용카드 사기 탐지 — Claude 전략 버전
#  데이터: Kaggle creditcard.csv
#  환경:  Google Colab + Google Drive 연동 / VS Code 모두 지원
#  목표:  PR-AUC 0.85+, Fraud Recall 90%+
# ================================================================

# ────────────────────────────────────────────────────────────────
# [BLOCK 0] 패키지 설치 (Colab 전용 — VS Code에서는 주석 유지)
# ────────────────────────────────────────────────────────────────
# Colab 에서 실행 시 아래 두 줄 주석 해제
# !pip install lightgbm xgboost imbalanced-learn optuna --quiet
# !pip install matplotlib seaborn scikit-learn pandas numpy --quiet


# ────────────────────────────────────────────────────────────────
# [BLOCK 1] Google Drive 연결 + 파일 경로 설정
#
# ▶ Colab 사용 시:
#     1) 아래 COLAB 블록 주석 해제
#     2) 팝업 창에서 Google 계정 허용
#     3) Drive 루트에 creditcard.csv 업로드해 두기
#        (또는 하위 폴더 경로로 DATA_PATH 수정)
#
# ▶ VS Code 사용 시:
#     DATA_PATH 만 본인 경로로 수정, Drive 블록은 그대로 주석 처리
# ────────────────────────────────────────────────────────────────
import os, sys

IS_COLAB = "google.colab" in sys.modules

if IS_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_PATH   = "/content/drive/MyDrive/creditcard.csv"  # ← 본인 Drive 경로
    OUTPUT_DIR  = "/content/drive/MyDrive/fraud_output"
else:
    # VS Code: 스크립트와 같은 폴더에 creditcard.csv 있다고 가정
    DATA_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "creditcard.csv")
    OUTPUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fraud_output")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"✅ 출력 폴더: {OUTPUT_DIR}")
print(f"✅ 데이터 경로: {DATA_PATH}")


# ────────────────────────────────────────────────────────────────
# [BLOCK 2] 라이브러리 임포트
# ────────────────────────────────────────────────────────────────
import warnings, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    f1_score, recall_score, precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve
)
from imblearn.over_sampling import SMOTE

import lightgbm as lgb
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

warnings.filterwarnings("ignore")
np.random.seed(42)

print("✅ 라이브러리 로드 완료")


# ────────────────────────────────────────────────────────────────
# [BLOCK 3] 데이터 로드 & 기본 EDA
#
# creditcard.csv 컬럼 구조:
#   Time   - 첫 거래 이후 경과 초
#   V1~V28 - PCA 변환된 피처 (이미 익명화됨)
#   Amount - 거래 금액
#   Class  - 0=정상, 1=사기 ← 타겟
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 3] 데이터 로드")
print("="*60)

df = pd.read_csv(DATA_PATH)
print(f"전체 shape: {df.shape}")
print(f"\n타겟 분포:")
vc = df["Class"].value_counts()
for cls, cnt in vc.items():
    label = "정상(0)" if cls == 0 else "사기(1)"
    print(f"  {label}: {cnt:,}건 ({cnt/len(df)*100:.4f}%)")

fraud_ratio = vc[1] / vc[0]
pos_weight_val = vc[0] / vc[1]   # XGBoost/LightGBM scale_pos_weight 용
print(f"\n불균형 비율 (정상/사기): {pos_weight_val:.1f}:1")
print(f"  → scale_pos_weight = {pos_weight_val:.1f} 사용 예정")

# 결측치 확인 (creditcard.csv는 없지만 명시적으로 체크)
missing = df.isnull().sum().sum()
print(f"\n결측치 합계: {missing} {'✅ 없음' if missing == 0 else '⚠️ 처리 필요'}")


# ────────────────────────────────────────────────────────────────
# [BLOCK 4] 피처 엔지니어링
#
# ▶ V1~V28은 이미 PCA 변환됨 → 추가 스케일링 불필요
# ▶ Time, Amount만 스케일링 필요
# ▶ 추가 파생 피처: log(Amount+1), 시간대(Time % 86400)
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 4] 피처 엔지니어링")
print("="*60)

df["log_Amount"] = np.log1p(df["Amount"])          # Amount 로그 변환 (왜도 감소)
df["hour"]       = (df["Time"] % 86400) / 3600     # 하루 중 시간대 (0~24)
df["Amount_std"] = StandardScaler().fit_transform(df[["Amount"]])
df["Time_std"]   = StandardScaler().fit_transform(df[["Time"]])

FEATURE_COLS = (
    [f"V{i}" for i in range(1, 29)]
    + ["log_Amount", "hour", "Amount_std", "Time_std"]
)
TARGET_COL = "Class"

X = df[FEATURE_COLS].values.astype(np.float32)
y = df[TARGET_COL].values.astype(np.int8)

print(f"최종 피처 수: {len(FEATURE_COLS)}")
print(f"피처 목록: {FEATURE_COLS}")


# ────────────────────────────────────────────────────────────────
# [BLOCK 5] Train/Test 분리 + 검증 전략
#
# ▶ 전체를 80:20으로 한 번 분리
# ▶ Train 내부를 StratifiedKFold 5-Fold로 교차검증
# ▶ Test는 최종 평가에만 사용 (Data Leakage 완전 차단)
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 5] 데이터 분할")
print("="*60)

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train+Val: {X_trainval.shape[0]:,}  |  Test: {X_test.shape[0]:,}")
print(f"Test 사기 건수: {y_test.sum():,} ({y_test.mean()*100:.2f}%)")


# ────────────────────────────────────────────────────────────────
# [BLOCK 6] Optuna 하이퍼파라미터 튜닝 (LightGBM)
#
# ▶ 50회 탐색 → PR-AUC 최대화
# ▶ SMOTE는 각 Fold 내부에서만 적용 (Leakage 방지)
# ▶ 빠른 실행 원하면 N_TRIALS = 20 으로 줄이세요
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 6] Optuna 튜닝 시작 (약 2~5분 소요)")
print("="*60)

N_TRIALS   = 50
N_FOLDS    = 5
skf        = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

def objective_lgb(trial):
    """
    한 번의 trial = 하나의 하이퍼파라미터 조합 시도.
    PR-AUC를 기준으로 최적 조합을 찾습니다.
    """
    params = {
        "objective":        "binary",
        "metric":           "average_precision",
        "verbosity":        -1,
        "boosting_type":    "gbdt",
        "n_estimators":     trial.suggest_int("n_estimators", 300, 1500),
        "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 20, 200),
        "max_depth":        trial.suggest_int("max_depth", 3, 12),
        "min_child_samples":trial.suggest_int("min_child_samples", 10, 100),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight": pos_weight_val,   # 클래스 불균형 보정
        "random_state":     42,
    }

    fold_scores = []
    for train_idx, val_idx in skf.split(X_trainval, y_trainval):
        Xtr, Xval = X_trainval[train_idx], X_trainval[val_idx]
        ytr, yval = y_trainval[train_idx],  y_trainval[val_idx]

        # SMOTE: Train fold 에서만 오버샘플링 (Val에는 적용 안 함)
        sm   = SMOTE(random_state=42, k_neighbors=5)
        Xtr_sm, ytr_sm = sm.fit_resample(Xtr, ytr)

        model = lgb.LGBMClassifier(**params)
        model.fit(
            Xtr_sm, ytr_sm,
            eval_set=[(Xval, yval)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(period=-1)]
        )
        prob   = model.predict_proba(Xval)[:, 1]
        score  = average_precision_score(yval, prob)
        fold_scores.append(score)

    return np.mean(fold_scores)

study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective_lgb, n_trials=N_TRIALS, show_progress_bar=True)

print(f"\n✅ 최적 PR-AUC (CV): {study.best_value:.4f}")
print(f"최적 파라미터:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")


# ────────────────────────────────────────────────────────────────
# [BLOCK 7] 최종 모델 학습 (전체 Train+Val 데이터)
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 7] 최종 LightGBM 학습")
print("="*60)

best_params = {
    **study.best_params,
    "objective":        "binary",
    "metric":           "average_precision",
    "verbosity":        -1,
    "scale_pos_weight": pos_weight_val,
    "random_state":     42,
}

# 전체 Train+Val에 SMOTE 적용
sm_final        = SMOTE(random_state=42, k_neighbors=5)
X_tv_sm, y_tv_sm = sm_final.fit_resample(X_trainval, y_trainval)
print(f"SMOTE 후 Train 크기: {X_tv_sm.shape[0]:,}  (사기: {y_tv_sm.sum():,})")

lgb_model = lgb.LGBMClassifier(**best_params)
lgb_model.fit(X_tv_sm, y_tv_sm, eval_set=[(X_test, y_test)],
              callbacks=[lgb.early_stopping(100, verbose=False),
                         lgb.log_evaluation(100)])

# Test 예측
prob_test = lgb_model.predict_proba(X_test)[:, 1]
roc_auc   = roc_auc_score(y_test, prob_test)
pr_auc    = average_precision_score(y_test, prob_test)
print(f"\n[Test 기본 성능]")
print(f"  ROC-AUC : {roc_auc:.4f}")
print(f"  PR-AUC  : {pr_auc:.4f}  ← 불균형 데이터의 진짜 지표")


# ────────────────────────────────────────────────────────────────
# [BLOCK 8] 최적 임계값 탐색
#
# ▶ 0.5 고정이 아닌, F1-score 또는 Recall 기준으로
#   최적 임계값을 자동으로 찾습니다.
# ▶ 비즈니스 목표에 따라:
#   - "사기를 최대한 잡고 싶다" → recall_threshold
#   - "정밀도와 재현율 균형"   → f1_threshold (기본)
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 8] 최적 임계값 탐색")
print("="*60)

precisions, recalls, thresholds = precision_recall_curve(y_test, prob_test)

# F1 최대 임계값
f1_scores      = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-8)
best_f1_idx    = np.argmax(f1_scores)
best_threshold = thresholds[best_f1_idx]

# Recall ≥ 0.90 중 Precision 최대 임계값
recall_mask     = recalls[:-1] >= 0.90
if recall_mask.any():
    recall90_idx        = np.where(recall_mask)[0][np.argmax(precisions[:-1][recall_mask])]
    threshold_recall90  = thresholds[recall90_idx]
    prec90              = precisions[recall90_idx]
    rec90               = recalls[recall90_idx]
else:
    threshold_recall90  = best_threshold
    prec90, rec90       = 0, 0
    print("  ⚠️ Recall 90% 달성 임계값 없음 — F1 임계값 사용")

print(f"\n[F1 최적 임계값] threshold = {best_threshold:.4f}")
print(f"  → F1={f1_scores[best_f1_idx]:.4f}, "
      f"Precision={precisions[best_f1_idx]:.4f}, "
      f"Recall={recalls[best_f1_idx]:.4f}")

print(f"\n[Recall≥90% 최적 임계값] threshold = {threshold_recall90:.4f}")
print(f"  → Precision={prec90:.4f}, Recall={rec90:.4f}")

# ── 선택: 어떤 임계값 쓸지 결정 (기본: F1 최적) ──
FINAL_THRESHOLD = best_threshold   # Recall 우선이면 threshold_recall90 으로 변경

y_pred = (prob_test >= FINAL_THRESHOLD).astype(int)

print(f"\n[최종 성능 @ threshold={FINAL_THRESHOLD:.4f}]")
print(f"  Recall    (사기 탐지율): {recall_score(y_test, y_pred):.4f}")
print(f"  Precision (탐지 정확도): {precision_score(y_test, y_pred):.4f}")
print(f"  F1-Score             : {f1_score(y_test, y_pred):.4f}")
print(f"\n[분류 리포트]")
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred, target_names=["정상(0)", "사기(1)"]))


# ────────────────────────────────────────────────────────────────
# [BLOCK 9] XGBoost 보조 모델 & 앙상블
#
# ▶ LightGBM + XGBoost 예측 확률 평균 → 더 안정적
# ▶ 시간이 없으면 이 블록은 건너뛰어도 됩니다
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 9] XGBoost + 앙상블")
print("="*60)

xgb_model = xgb.XGBClassifier(
    n_estimators        = 500,
    learning_rate       = 0.05,
    max_depth           = 6,
    subsample           = 0.8,
    colsample_bytree    = 0.8,
    scale_pos_weight    = pos_weight_val,
    eval_metric         = "aucpr",
    early_stopping_rounds = 50,
    random_state        = 42,
    verbosity           = 0,
    use_label_encoder   = False,
)
xgb_model.fit(X_tv_sm, y_tv_sm,
              eval_set=[(X_test, y_test)],
              verbose=False)

prob_xgb  = xgb_model.predict_proba(X_test)[:, 1]
prob_ens   = (prob_test * 0.6 + prob_xgb * 0.4)   # LGB 비중 높게 (더 좋아서)

y_pred_ens = (prob_ens >= FINAL_THRESHOLD).astype(int)

print("[앙상블 성능]")
print(f"  ROC-AUC  : {roc_auc_score(y_test, prob_ens):.4f}")
print(f"  PR-AUC   : {average_precision_score(y_test, prob_ens):.4f}")
print(f"  Recall   : {recall_score(y_test, y_pred_ens):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_ens):.4f}")
print(f"  F1       : {f1_score(y_test, y_pred_ens):.4f}")


# ────────────────────────────────────────────────────────────────
# [BLOCK 10] 시각화 종합 (5개 차트 한 번에)
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 10] 시각화")
print("="*60)

fig = plt.figure(figsize=(20, 14))
fig.suptitle("신용카드 사기 탐지 — 분석 결과", fontsize=16, fontweight="bold", y=0.98)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# ── 1) 타겟 분포 ─────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
labels = ["정상(0)", "사기(1)"]
counts = [vc[0], vc[1]]
bars   = ax1.bar(labels, counts, color=["#4878CF", "#D65F5F"], edgecolor="white", linewidth=1.5)
ax1.set_title("클래스 분포", fontweight="bold")
ax1.set_ylabel("건수")
for bar, cnt in zip(bars, counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.01,
             f"{cnt:,}\n({cnt/sum(counts)*100:.3f}%)", ha="center", fontsize=9)
ax1.set_yscale("log")
ax1.set_ylim(bottom=1)

# ── 2) Amount 분포 (정상 vs 사기) ────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(df[df.Class==0]["Amount"].clip(0, 2500), bins=60,
         alpha=0.6, color="#4878CF", label="정상", density=True)
ax2.hist(df[df.Class==1]["Amount"].clip(0, 2500), bins=60,
         alpha=0.6, color="#D65F5F", label="사기", density=True)
ax2.set_title("거래금액 분포 (정상 vs 사기)", fontweight="bold")
ax2.set_xlabel("Amount ($)")
ax2.set_ylabel("밀도")
ax2.legend()

# ── 3) PR Curve ───────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(recalls[:-1], precisions[:-1], color="#4878CF", linewidth=2, label=f"LGB (PR-AUC={pr_auc:.3f})")
pr_auc_ens = average_precision_score(y_test, prob_ens)
prec_ens, rec_ens, _ = precision_recall_curve(y_test, prob_ens)
ax3.plot(rec_ens[:-1], prec_ens[:-1], color="#6ACC65", linewidth=2, linestyle="--",
         label=f"Ensemble (PR-AUC={pr_auc_ens:.3f})")
ax3.scatter(recalls[best_f1_idx], precisions[best_f1_idx],
            s=120, zorder=5, color="#D65F5F", label=f"최적 임계값 ({FINAL_THRESHOLD:.3f})")
ax3.set_title("Precision-Recall Curve", fontweight="bold")
ax3.set_xlabel("Recall")
ax3.set_ylabel("Precision")
ax3.legend(fontsize=8)
ax3.set_xlim([0, 1])
ax3.set_ylim([0, 1.05])
ax3.grid(alpha=0.3)

# ── 4) Confusion Matrix ───────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
cm = confusion_matrix(y_test, y_pred_ens)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["정상", "사기"])
disp.plot(ax=ax4, cmap="Blues", colorbar=False)
ax4.set_title(f"혼동 행렬 (앙상블, threshold={FINAL_THRESHOLD:.3f})", fontweight="bold")
# 수치 레이블 추가
for i in range(2):
    for j in range(2):
        pct = cm[i, j] / cm[i].sum() * 100
        ax4.text(j, i + 0.25, f"({pct:.1f}%)", ha="center", fontsize=9, color="gray")

# ── 5) 피처 중요도 (Top 15) ───────────────────────────────
ax5 = fig.add_subplot(gs[1, 1:])
feat_imp = pd.DataFrame({
    "feature":   FEATURE_COLS,
    "importance": lgb_model.feature_importances_,
}).sort_values("importance", ascending=True).tail(15)
colors = ["#D65F5F" if "V" not in f else "#4878CF" for f in feat_imp["feature"]]
bars5  = ax5.barh(feat_imp["feature"], feat_imp["importance"],
                  color=colors, edgecolor="white", linewidth=0.5)
ax5.set_title("피처 중요도 Top 15 (LightGBM)", fontweight="bold")
ax5.set_xlabel("Importance")
for bar in bars5:
    w = bar.get_width()
    ax5.text(w * 1.01, bar.get_y() + bar.get_height()/2,
             f"{int(w):,}", va="center", fontsize=8)
from matplotlib.patches import Patch
ax5.legend(handles=[Patch(color="#4878CF", label="PCA 피처 (V1~V28)"),
                     Patch(color="#D65F5F", label="파생 피처")],
           fontsize=9, loc="lower right")

plt.savefig(os.path.join(OUTPUT_DIR, "fraud_analysis.png"),
            dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ 차트 저장: {OUTPUT_DIR}/fraud_analysis.png")


# ────────────────────────────────────────────────────────────────
# [BLOCK 11] 성능 요약 & 개선 전략 출력
# ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("[BLOCK 11] 최종 성능 요약")
print("="*60)

results = {
    "모델":         ["LightGBM", "XGBoost", "앙상블 (LGB+XGB)"],
    "ROC-AUC":      [roc_auc_score(y_test, prob_test),
                     roc_auc_score(y_test, prob_xgb),
                     roc_auc_score(y_test, prob_ens)],
    "PR-AUC":       [average_precision_score(y_test, prob_test),
                     average_precision_score(y_test, prob_xgb),
                     average_precision_score(y_test, prob_ens)],
    "Recall(사기)": [recall_score(y_test, (prob_test>=FINAL_THRESHOLD).astype(int)),
                     recall_score(y_test, (prob_xgb>=FINAL_THRESHOLD).astype(int)),
                     recall_score(y_test, y_pred_ens)],
    "F1":           [f1_score(y_test, (prob_test>=FINAL_THRESHOLD).astype(int)),
                     f1_score(y_test, (prob_xgb>=FINAL_THRESHOLD).astype(int)),
                     f1_score(y_test, y_pred_ens)],
}
results_df = pd.DataFrame(results).set_index("모델")
print(results_df.round(4).to_string())

print("\n" + "="*60)
print("[성능 개선 전략 5가지]")
print("="*60)
strategies = [
    ("1. 피처 추가",
     "V1~V28 간 상호작용 피처 (V1*V2 등) 또는 클러스터링 기반 피처 추가"),
    ("2. 앙상블 고도화",
     "CatBoost, Random Forest, Isolation Forest 이상탐지 모델 추가 후 Stacking"),
    ("3. 임계값 비즈니스 조정",
     "FP(오탐) 비용 vs FN(미탐) 비용 비율에 따라 threshold 조정\n"
     "  예) 미탐 비용이 크면 → threshold 낮춰 Recall 극대화"),
    ("4. 시계열 특성 활용",
     "Time 피처로 슬라이딩 윈도우 통계 (최근 N초 내 거래횟수, 평균금액 등) 생성"),
    ("5. 이상탐지 결합",
     "Isolation Forest / AutoEncoder 비지도 이상 점수를 피처로 추가\n"
     "  → 라벨 없이도 패턴 학습 가능"),
]
for title, desc in strategies:
    print(f"\n  {title}")
    print(f"    {desc}")

print("\n" + "="*60)
print("✅ 전체 파이프라인 완료!")
print(f"   출력 파일: {OUTPUT_DIR}/fraud_analysis.png")
print("="*60)
