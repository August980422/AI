import numpy as np
from sklearn.linear_model import LogisticRegression

# 1. 準備訓練數據
# 特徵 X：[讀書時數, 出席率]
X = np.array(
    [
        [2, 50],  # 學生 1
        [1, 40],  # 學生 2
        [8, 90],  # 學生 3
        [9, 85],  # 學生 4
        [5, 70],  # 學生 5
        [3, 60],  # 學生 6
    ]
)

# 標籤 y：0 代表不及格，1 代表及格
y = np.array([0, 0, 1, 1, 1, 0])

# 2. 初始化分類模型並進行訓練
model = LogisticRegression()
model.fit(X, y)

print("分類模型訓練完成！\n")

# 3. 預測全新學生的及格狀況
# 測試數據：學生 A (讀書 7 小時, 出席率 80%)、學生 B (讀書 2 小時, 出席率 45%)
test_data = np.array([[7, 80], [2, 45]])

# 進行類別預測 (輸出 0 或 1)
predictions = model.predict(test_data)

# 取得預測機率 (輸出分別屬於 0 和 1 的機率值)
probabilities = model.predict_proba(test_data)

# 4. 印出預測結果
student_labels = ["學生 A", "學生 B"]
for i, name in enumerate(student_labels):
    result = "及格" if predictions[i] == 1 else "不及格"
    pass_percent = probabilities[i][1] * 100  # 屬於類別 1 (及格) 的機率
    print(f"{name} 預測結果：{result} (預估及格機率：{pass_percent:.1f}%)")
