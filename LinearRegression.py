import numpy as np
from sklearn.linear_model import LinearRegression

# 1. 準備數據
X = np.array([[1], [2], [3], [5], [8]])
y = np.array(
    [
        85,
        110,
        135,
        185,
        260,
    ]
)

# 2. 初始化模型並訓練
model = LinearRegression()
model.fit(X, y)

print("模型訓練完成！")
print(f"斜率: {model.coef_[0]:.2f}")
print(f"截距: {model.intercept_:.2f}")

# 3. 預測新數據
unknown_data = np.array([[6.5]])
prediction = model.predict(unknown_data)
print(f"\n{prediction[0]:.2f}")
