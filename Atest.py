import numpy as np
from sklearn.linear_model import LinearRegression

# 特徵 X：[氣溫, 是否為週末]
X = np.array([[28, 0], [30, 1], [32, 0], [35, 1], [25, 0], [34, 0]])

# 標籤 y：銷量
y = np.array([110, 180, 150, 230, 80, 170])

model = LinearRegression()

model.fit(X, y)

w = model.coef_
b = model.intercept_

print("=== AI 銷量預測 ===")
print(f"模型權重 (w): {w}")
print(f"模型截距 (b): {b:.2f}")
print(f"預測銷量 (氣溫 33°C, 週末): {model.predict(np.array([[33,1]]))[0]:.2f} 件")
