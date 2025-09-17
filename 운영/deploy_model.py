import torch
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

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
# 1호기: model_path='./model/model_1st.pth'
# 2호기: model_path='./model/model_2nd.pth'
# 모델 구조는 서로 같기 때문에 경로만 수정해 주시면 됩니다.
def load_trained_model(model_path='./model/model_1st.pth'):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint['model_config']
    model = UnidirectionalLSTM(**config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    scaler = checkpoint['scaler']
    class_weights = checkpoint['class_weights']
    return model, scaler, class_weights

# ======== 이벤트 조건 검사 함수 ========
def check_event_conditions(event_list):
    filtered = [ev for ev in event_list if ev in ["작업시작", "가류종료"]]
    for i in range(len(filtered) - 1):
        if filtered[i] == "가류종료" and filtered[i + 1] == "작업시작":
            return False  # 정상
    return True  # 비정상

# GPU 확인
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")


def read_data():
    pass

def execute_control(target_temperature):
    pass

# ======== 제어 시스템 (CSV 테스트 모드) ========
def real_time_control_system(model, scaler, sequence_length=10):
    buffer = []

    # ======== state 딕셔너리 설명 ========
    # in_cycle: 현재 사이클 내부에 있는지 여부
    # cycle_start_idx: 사이클 시작 시 buffer 기준 index
    # cycle_length: 현재 진행 중인 사이클 길이
    # gap_count: 이전 사이클 종료 후 빈 구간 길이
    # plc_mode: True면 PLC 모드, False면 모델 모드
    # event_list: 사이클 도중 이벤트 문자열을 누적 저장
    '''
     설명

    0. 처음 상태에서는 진공도로 정의된 사이클에 대한 state들을 초기화한다.

    while True:
        진공압력 기준으로 사이클 외부에 있을 때:
            gap_count가 130을 넘으면 기존 신호를 사용하도록 설정한다 (plc_mode = True).
            이벤트 조건을 확인했을 때, "가류종료 → 작업시작" 패턴이 없으면 기존 신호를 사용하도록 설정한다. (plc_mode = True).

        진공압력 기준으로 사이클 내부에 있을 때:
            cycle_length를 계속 증가시킨다.
            cycle_length가 130을 넘으면 안전성을 위해 기존 신호를 사용하도록 설정한다. (plc_mode = True).

        vacuum 값이 0으로 떨어지면 사이클이 종료된 것으로 판단하고,
        위 조건들에 따라 최종적으로 기존 신호 또는 모델 예측 신호를 선택한다.

        선택된 target_temperature는 execute_control 함수를 통해 실시간으로 적용되며,
        이후 buffer 크기를 관리하면서 루프가 반복된다.

        
        
    '''
    state = {
        "in_cycle": False,
        "cycle_length": 0,
        "gap_count": 0,
        "plc_mode": True,
        "event_list": []
    }

    print(f"시퀀스 길이 {sequence_length}개가 모이면 예측을 시작합니다.")

    while True:
        data = read_data() #리스트 형태로 vacuum,hydraulics,setTemperature,event를 들고왔다고 가정

        try:

            # 해당변수들에 값을 넣어주시면 됩니다.
            vacuum = float(data[0]) #진공도
            hydraulics = float(data[1]) #유압
            기존신호 = int(data[2]) # 상하판온도설정
            event = str(data[3]) # 작업시작;진공시작;진공종료 이런식으로 각 이벤트들이 세미콜론으로 separation 되도록 만들어진 문자열 정보가 들어오면 됩니다.
        

            buffer.append([vacuum, hydraulics])

            # ======== 사이클 관리 로직 ========
            if not state["in_cycle"]:
                state["gap_count"] += 1

                if state["gap_count"] > 130:
                    state["plc_mode"] = True

                if vacuum > 0 and len(buffer) > 1 and buffer[-2][0] == 0:
                    state["in_cycle"] = True
                    state["cycle_start_idx"] = len(buffer) - 1
                    state["cycle_length"] = 1
                    state["gap_count"] = 0
                    state["event_list"] = []

            else:
                state["cycle_length"] += 1

                events = event.split(';') if event else []
                state["event_list"].extend(events)

                if vacuum == 0:
                    if state["cycle_length"] > 130 or check_event_conditions(state["event_list"]):
                        state["plc_mode"] = True
                    else:
                        state["plc_mode"] = False

                    state["in_cycle"] = False
                    state["cycle_length"] = 0
                    state["cycle_start_idx"] = None

            # ======== 예측 및 컬럼 기록 ========
            if state["plc_mode"]:
                target_temperature = 기존신호
                #PLC 제어신호 발생
            else:
                if len(buffer) >= sequence_length:
                    seq_array = np.array(buffer[-sequence_length:])
                    seq_norm = scaler.transform(seq_array).reshape(1, sequence_length, 2)

                    model.eval()
                    with torch.no_grad():
                        sequence_tensor = torch.FloatTensor(seq_norm).to(device)
                        probability = model(sequence_tensor).cpu().numpy()[0][0]

                    target_temperature = 220 if probability > 0.5 else 230
                    #모델 제어신호 발생

                    # print(f"\n🔮 예측 결과:")
                    # print(f"목표 온도: {target_temperature}°C")
                    # print(f"신뢰도: {max(probability, 1 - probability) * 100:.1f}%")
                else:
                    target_temperature = 기존신호
                    #PLC 제어신호 발생

            execute_control(target_temperature)

            # 버퍼 크기 유지
            if len(buffer) > sequence_length:
                buffer.pop(0)

        except ValueError:
            print("❌ 잘못된 값 입력.")
        except KeyboardInterrupt:
            break



if __name__ == "__main__":
    try:
        model, scaler, class_weights = load_trained_model()
        real_time_control_system(model, scaler)
    except FileNotFoundError:
        print("❌ 훈련된 모델 파일을 찾을 수 없습니다. 먼저 모델을 훈련해주세요.")
