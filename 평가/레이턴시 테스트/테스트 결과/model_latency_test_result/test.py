# 2. 테스트 데이터 로딩
import pandas as pd
import numpy as np
import torch
import time
import csv
from sklearn.preprocessing import StandardScaler
import torch.nn as nn

# GPU 사용 가능 여부 확인
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")

import torch
import torch.nn as nn

class UnidirectionalLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, dropout=0.2):
        super(UnidirectionalLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.fc1 = nn.Linear(hidden_size, 32)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(16, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]  # 마지막 time step 출력

        x = self.relu(self.fc1(last_step))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.sigmoid(x)

        return x.squeeze()




csv_path = "./"  # 실제 경로로 변경하세요


test_df = pd.read_csv("merged2.csv", usecols=["VacuumLevel", "Hydraulics"])
scaler = StandardScaler()

# 필수 컬럼 확인
required_cols = ["VacuumLevel", "Hydraulics"]
missing_cols = [col for col in required_cols if col not in test_df.columns]

import torch
import torch.nn as nn
import numpy as np
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# 모델 정의 예시 (참고용)
class UnidirectionalLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, dropout=0.2):
        super(UnidirectionalLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.fc1 = nn.Linear(hidden_size, 32)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(16, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        x = self.relu(self.fc1(last_step))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x.squeeze()
# -------------------------------

def load_trained_model(model_path='model2.pth'):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = UnidirectionalLSTM(
        input_size=checkpoint['model_config']['input_size'],
        hidden_size=checkpoint['model_config']['hidden_size'],
        num_layers=checkpoint['model_config']['num_layers'],
        dropout=checkpoint['model_config']['dropout']
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    scaler = checkpoint['scaler']
    class_weights = checkpoint['class_weights']

    return model, scaler, class_weights

# -------------------------------
# 예측 수행

print("\n🔮 단방향 LSTM 예측 수행 중...")

X_sequences = []
window_size = 10

for i in range(len(test_df) - window_size + 1):
    seq = np.stack([
        test_df["VacuumLevel"].iloc[i:i + window_size].values,
        test_df["Hydraulics"].iloc[i:i + window_size].values
    ], axis=1)  # shape: (10, 2)
    X_sequences.append(seq)

X_tensor = torch.tensor(X_sequences, dtype=torch.float32)
batch_size = 64

# 모델 로드
model_path = 'model2.pth'
model, scaler, class_weights = load_trained_model(model_path)

all_probabilities = []
latency_list = []

model.eval()
with torch.no_grad():
    for i in range(len(X_tensor)):
        single_seq = X_tensor[i:i+1].to(device)  # batch_size=1
        start = time.time()
        output = model(single_seq)
        end = time.time()
        latency = end - start
        latency_list.append(latency)
        all_probabilities.append(output.cpu().item())

# 결과 배열
probabilities = np.array(all_probabilities)
predictions = (probabilities > 0.35).astype(int)

print(f"✅ 예측 완료: {len(predictions)}개 예측")


# latency 통계 계산
latency_array = np.array(latency_list)
avg_latency = latency_array.mean()
max_latency = latency_array.max()
min_latency = latency_array.min()
median_latency = np.median(latency_array)

# 통계 출력
print(f"\n📊 Latency 통계:")
print(f"평균 latency: {avg_latency:.6f} sec")
print(f"최대 latency: {max_latency:.6f} sec")
print(f"최소 latency: {min_latency:.6f} sec")
print(f"중앙값 latency: {median_latency:.6f} sec")

# CSV 저장
latency_df = pd.DataFrame({'batch_index': range(len(latency_list)), 'latency_sec': latency_list})
latency_df.to_csv("./test/predict_latency.csv", index=False, encoding='utf-8-sig')
print("✅ Latency 결과가 'predict_latency.csv'에 저장되었습니다.")