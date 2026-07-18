import numpy as np
from sklearn.linear_model import LogisticRegression

# 1. 準備訓練數據（故意給一組大約在 60 分上下的資料）
# 特徵 X：學生成績
X = np.array([[35], [42], [55], [59], [61], [65], [78], [90]])
# 標籤 y：0 代表不及格，1 代表及格
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# 2. 初始化並訓練模型
model = LogisticRegression()
model.fit(X, y)

# 3. 提取模型學到的參數
w = model.coef_[0][0]  # 權重 (Weight)
b = model.intercept_[0]  # 截距 (Intercept)

# 4. 計算機率剛好為 50% 的分界線
boundary_score = -b / w

print("=== AI 分界線分析 ===")
print(f"模型權重 (w): {w:.4f}")
print(f"模型截距 (b): {b:.4f}")
print(f"計算出的及格分界線為: {boundary_score:.2f} 分")

# 5. 測試驗證
test_scores = np.array([[59.5], [60.5]])
preds = model.predict(test_scores)
probs = model.predict_proba(test_scores)

print("\n=== 邊界臨界值測試 ===")
for i, score in enumerate([59.5, 60.5]):
    result = "及格" if preds[i] == 1 else "不及格"
    print(f"分數 {score} 分 -> AI 預測: {result} (及格機率: {probs[i][1]*100:.1f}%)")
