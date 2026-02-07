import pandas as pd
import numpy as np

# 1. 데이터 준비 
train = pd.read_csv('train.csv').fillna(0)
features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']
X = train[features].values
y = train['SalePrice'].values.reshape(-1, 1) # 계산을 위해 세로 벡터로 변환

# 데이터 스케일링 (수식 모델은 숫자가 너무 크면 터진다. 0~1 사이로 정규화)
X_max = X.max(axis=0)
X_min = X.min(axis=0)
X_scaled = (X - X_min) / (X_max - X_min)
y_max = y.max()
y_min = y.min()
y_scaled = (y - y_min) / (y_max - y_min)

# 2. 파라미터 초기화
n_samples, n_features = X_scaled.shape
W = np.zeros((n_features, 1)) # 변수 개수만큼의 기울기
b = 0
lr = 0.1 # 학습률
epochs = 2000

# 직접 구현한 학습 루프 (Gradient Descent)
for i in range(epochs):
    # (1) 예측: Y = wx + b
    y_pred = np.dot(X_scaled, W) + b

    # (2) 미분값 계산 
    dw = (1/n_samples) * np.dot(X_scaled.T, (y_pred - y_scaled))
    db = (1/n_samples) * np.sum(y_pred - y_scaled)

    # (3) 파라미터 업데이트
    W = W - lr * dw
    b = b - lr * db

    if i % 500 ==0:
        loss = np.mean((y_pred - y_scaled)**2)
        print(f"Epoch {i}, Loss: {loss:.6f}")

# 예측 수행
test = pd.read_csv('test.csv').fillna(0)
X_test = test[features].values

# 테스트 데이터도 동일하게 스케일링
X_test_scaled = (X_test - X_min) / (X_max - X_min)

test_pred_scaled = np.dot(X_test_scaled, W) + b

# 원래 가격대로 복원 (역변환)
final_predictions = test_pred_scaled * (y_max - y_min) + y_min

# 제출 파일 생성
submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': final_predictions.flatten()
})
submission.to_csv('my_submission_2.csv', index=False)
print("수동 계산 모델 예측 완료! my_submission_2.csv")
print("\n학습완료. 직접 만든 모델의 예측값 (상위 5개):")
print(final_predictions[:5])
