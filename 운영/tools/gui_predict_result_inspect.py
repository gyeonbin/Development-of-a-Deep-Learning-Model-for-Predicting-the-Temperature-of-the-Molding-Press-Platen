import sys
import pandas as pd
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QCheckBox, QHBoxLayout
import pyqtgraph as pg

class GraphWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Merged CSV Viewer (PyQt + pyqtgraph)")
        self.resize(1400, 700)

        # 데이터 로드
        #df = pd.read_csv("preprocessed_data/final_merged_2nd_ypred_final.csv")
        df = pd.read_csv("deploy_model_result.csv")

        self.vacuum = df['VacuumLevel'].values
        self.hydraulics = df['Hydraulics'].values

        # UpperPlateSetTemperature 복원
        if df['UpperPlateSetTemperature'].isin([0, 1, 2]).all():
            temp_map = {0: 215, 1: 220, 2: 230}
            self.temperature = df['UpperPlateSetTemperature'].map(temp_map).values
        else:
            self.temperature = df['UpperPlateSetTemperature'].values

        # y_pred_plc
        if 'y_pred_plc' in df.columns and df['y_pred_plc'].notna().any():
            self.pred_plc = df['y_pred_plc'].values
        else:
            self.pred_plc = None

        # y_pred_model
        if 'y_pred_model' in df.columns and df['y_pred_model'].notna().any():
            self.pred_model = df['y_pred_model'].values
        else:
            self.pred_model = None

        # event 처리
        df['event'] = df['event'].fillna('')
        event_list = ["작업시작", "가류시작", "가류종료", "진공시작", "진공종료"]

        # 이벤트 인덱스 모으기
        event_indices = {event: [] for event in event_list}
        for idx, row in df.iterrows():
            events = row['event'].split(';')
            for ev in events:
                if ev in event_list:
                    event_indices[ev].append(idx)

        # central widget
        central_widget = QWidget()
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        # 체크박스 레이아웃
        checkbox_layout = QHBoxLayout()
        self.chk_pred_plc = QCheckBox("PLC Predict 표시")
        self.chk_pred_plc.setChecked(True)
        self.chk_pred_plc.stateChanged.connect(self.update_plot)
        checkbox_layout.addWidget(self.chk_pred_plc)

        self.chk_pred_model = QCheckBox("Model Predict 표시")
        self.chk_pred_model.setChecked(True)
        self.chk_pred_model.stateChanged.connect(self.update_plot)
        checkbox_layout.addWidget(self.chk_pred_model)

        main_layout.addLayout(checkbox_layout)

        # plot widget
        self.plot_widget = pg.PlotWidget()
        main_layout.addWidget(self.plot_widget)

        # curves 저장용 dict
        self.curves = {}

        # plot curves
        self.curves['vacuum'] = self.plot_widget.plot(self.vacuum, pen='b', name="VacuumLevel")
        self.curves['hydraulics'] = self.plot_widget.plot(self.hydraulics, pen='g', name="Hydraulics")
        self.curves['temperature'] = self.plot_widget.plot(self.temperature, pen='r', name="Temperature")

        if self.pred_plc is not None:
            self.curves['y_pred_plc'] = self.plot_widget.plot(self.pred_plc, pen='y', name="PLC Predict")

        if self.pred_model is not None:
            self.curves['y_pred_model'] = self.plot_widget.plot(self.pred_model, pen='m', name="Model Predict")

        # x축 팬/줌만 허용
        self.plot_widget.setMouseEnabled(x=True, y=False)

        # legend 추가
        self.plot_widget.addLegend()

        # grid
        self.plot_widget.showGrid(x=True, y=True)

    def update_plot(self):
        """체크박스 상태에 따라 curve show/hide"""
        if 'y_pred_plc' in self.curves:
            if self.chk_pred_plc.isChecked():
                self.curves['y_pred_plc'].show()
            else:
                self.curves['y_pred_plc'].hide()

        if 'y_pred_model' in self.curves:
            if self.chk_pred_model.isChecked():
                self.curves['y_pred_model'].show()
            else:
                self.curves['y_pred_model'].hide()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GraphWindow()
    window.show()
    sys.exit(app.exec_())