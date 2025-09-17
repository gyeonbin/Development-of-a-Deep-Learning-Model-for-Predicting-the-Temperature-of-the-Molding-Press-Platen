import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

# ======== 모델 정의 ========
class UnidirectionalLSTM(torch.nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, dropout=0.2):
        super(UnidirectionalLSTM, self).__init__()
        self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=False)
        self.fc1 = torch.nn.Linear(hidden_size, 32)
        self.dropout1 = torch.nn.Dropout(dropout)
        self.fc2 = torch.nn.Linear(32, 16)
        self.dropout2 = torch.nn.Dropout(dropout)
        self.fc3 = torch.nn.Linear(16, 1)
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        out = self.relu(self.fc1(lstm_out))
        out = self.dropout1(out)
        out = self.relu(self.fc2(out))
        out = self.dropout2(out)
        out = self.sigmoid(self.fc3(out))
        return out

# ======== 모델 로드 함수 ========
def load_trained_model(model_path):
    checkpoint = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu', weights_only=False)
    config = checkpoint['model_config']
    model = UnidirectionalLSTM(**config)
    model.load_state_dict(checkpoint['model_state_dict'])
    scaler = checkpoint['scaler']
    return model, scaler

# ======== 이벤트 조건 검사 함수 ========
def check_event_conditions(event_list):
    filtered = [ev for ev in event_list if ev in ["작업시작", "가류종료"]]
    for i in range(len(filtered) - 1):
        if filtered[i] == "가류종료" and filtered[i + 1] == "작업시작":
            return False  # 정상
    return True  # 비정상

# ======== 메인 로직 ========
if __name__ == "__main__":
    df_path = "./preprocessed_data/final_merged_1st.csv"
    df = pd.read_csv(df_path)
    df["Time"] = pd.to_datetime(df["Time"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = "./model/model2.pth"
    model, scaler = load_trained_model(model_path)
    model.to(device)
    model.eval()

    df["y_pred_plc"] = np.nan
    df["y_pred_model"] = np.nan

    state = {
        "in_cycle": False,
        "cycle_start_idx": None,
        "cycle_length": 0,
        "gap_count": 0,
        "plc_mode": True,
        "event_list": []
    }

    for i in tqdm(range(len(df))):
        vacuum = df.at[i, "VacuumLevel"]

        if not state["in_cycle"]:
            state["gap_count"] += 1

            if state["gap_count"] > 130:
                state["plc_mode"] = True

            if vacuum > 0 and i > 0 and df.at[i-1, "VacuumLevel"] == 0:
                state["in_cycle"] = True
                state["cycle_start_idx"] = i
                state["cycle_length"] = 1
                state["gap_count"] = 0
                state["event_list"] = []
        else:
            state["cycle_length"] += 1

            events = str(df.at[i, "event"]).split(';') if pd.notna(df.at[i, "event"]) else []
            state["event_list"].extend(events)

            if vacuum == 0:
                if state["cycle_length"] > 130 or check_event_conditions(state["event_list"]):
                    state["plc_mode"] = True
                else:
                    state["plc_mode"] = False

                state["in_cycle"] = False
                state["cycle_length"] = 0
                state["cycle_start_idx"] = None

        if state["plc_mode"]:
            # PLC 모드 시 고정 예측값 (예: 230)
            df.at[i, "y_pred_plc"] = 230
        else:
            if i >= 10:
                seq = df.loc[i-10:i-1, ["VacuumLevel", "Hydraulics"]].values
                seq_norm = scaler.transform(seq).reshape(1, 10, 2)
                with torch.no_grad():
                    output = model(torch.FloatTensor(seq_norm).to(device))
                    pred = 220 if output.item() > 0.5 else 230
                df.at[i, "y_pred_model"] = pred
            else:
                df.at[i, "y_pred_plc"] = 230  # 시퀀스 부족 시 고정값 사용

    save_path = "./preprocessed_data/final_merged_1st_ypred_final.csv"
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"✅ 최종 CSV 저장 완료: {save_path}")
