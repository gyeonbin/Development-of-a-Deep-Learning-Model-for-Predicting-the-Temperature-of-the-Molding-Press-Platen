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
        df = pd.read_csv("./preprocessed_data/final_merged_1st.csv")

        self.vacuum = df['VacuumLevel'].values
        self.hydraulics = df['Hydraulics'].values
        self.temperature = df['UpperPlateSetTemperature'].values

        if 'y_pred_model' in df.columns and df['y_pred_model'].notna().any():
            self.y_pred_model = df['y_pred_model'].values
        else:
            self.y_pred_model = None

        if 'y_pred_plc' in df.columns and df['y_pred_plc'].notna().any():
            self.y_pred_plc = df['y_pred_plc'].values
        else:
            self.y_pred_plc = None

        # event 처리
        df['event'] = df['event'].fillna('')
        event_list = ["작업시작", "가류시작", "가류종료", "진공시작", "진공종료"]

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
        self.chk_pred_model = QCheckBox("Model Predict 표시")
        self.chk_pred_model.setChecked(True)
        self.chk_pred_model.stateChanged.connect(self.update_plot)

        self.chk_pred_plc = QCheckBox("PLC Predict 표시")
        self.chk_pred_plc.setChecked(True)
        self.chk_pred_plc.stateChanged.connect(self.update_plot)

        checkbox_layout.addWidget(self.chk_pred_model)
        checkbox_layout.addWidget(self.chk_pred_plc)
        main_layout.addLayout(checkbox_layout)

        # plot widget
        self.plot_widget = pg.PlotWidget()

        # ====== ✅ 배경색, 축 스타일 변경 ======
        self.plot_widget.setBackground('k')  # 검정색
        self.plot_widget.getAxis('left').setPen(pg.mkPen(color='w'))
        self.plot_widget.getAxis('bottom').setPen(pg.mkPen(color='w'))
        self.plot_widget.getAxis('left').setTextPen(pg.mkPen(color='w'))
        self.plot_widget.getAxis('bottom').setTextPen(pg.mkPen(color='w'))
        # =================================

        main_layout.addWidget(self.plot_widget)

        # curves dict
        self.curves = {}

        # plot curves
        self.curves['vacuum'] = self.plot_widget.plot(self.vacuum, pen='b', name="VacuumLevel")
        self.curves['hydraulics'] = self.plot_widget.plot(self.hydraulics, pen='g', name="Hydraulics")
        self.curves['temperature'] = self.plot_widget.plot(self.temperature, pen='r', name="Set Temperature")

        if self.y_pred_model is not None:
            self.curves['y_pred_model'] = self.plot_widget.plot(self.y_pred_model, pen='y', name="Model Predict")

        if self.y_pred_plc is not None:
            self.curves['y_pred_plc'] = self.plot_widget.plot(self.y_pred_plc, pen='m', name="PLC Predict")

        self.plot_widget.setMouseEnabled(x=True, y=False)
        self.plot_widget.addLegend()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)

        # 이벤트 수직선 추가
        self.show_event_lines = True
        if self.show_event_lines:
            colors = {
                "작업시작": (255, 0, 0),     # 빨간색
                "가류시작": (0, 255, 0),     # 초록색
                "가류종료": (0, 0, 255),     # 파란색
                "진공시작": (255, 165, 0),   # 주황색
                "진공종료": (128, 0, 128),   # 보라색
            }
            for event_name, indices in event_indices.items():
                for idx in indices:
                    v_line = pg.InfiniteLine(pos=idx, angle=90, pen=pg.mkPen(colors[event_name], width=1))
                    self.plot_widget.addItem(v_line)

    def update_plot(self):
        if self.y_pred_model is not None:
            if self.chk_pred_model.isChecked():
                self.curves['y_pred_model'].show()
            else:
                self.curves['y_pred_model'].hide()

        if self.y_pred_plc is not None:
            if self.chk_pred_plc.isChecked():
                self.curves['y_pred_plc'].show()
            else:
                self.curves['y_pred_plc'].hide()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GraphWindow()
    window.show()
    sys.exit(app.exec_())
