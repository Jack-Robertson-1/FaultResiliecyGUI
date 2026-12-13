import sys
from PyQt6.QtWidgets import QApplication, QMainWindow
from PyQt6.QtWidgets import QWidget, QGridLayout, QLabel
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QSizePolicy
from PyQt6.QtWidgets import QGraphicsDropShadowEffect
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QWidget
from PyQt6.QtGui import QPainter, QPainterPath, QColor, QBrush
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QComboBox
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QFileDialog
from PyQt6.QtGui import QIcon
from PyQt6.QtCore import QSize

import cv2
from PyQt6.QtGui import QImage
import torch
from models import models
from decode import load_image_tensor, decode_output
import colorsys
from PyQt6.QtWidgets import QProgressBar
from torchvision.ops import batched_nms
import time

import random
from faults import flip_bits, stuck_bit, flip_bits_count, stuck_bit_count
from methods.ecc import apply_sec, apply_secded, apply_dec, restore_weight

# For app icon
import ctypes
try:
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FaultToleranceDisplay")
except Exception:
    pass

IMAGE_PATH = r"C:\Users\218ro\rareplanes\test\PS-RGB_tiled\108_10400100457A8A00_tile_68.png"

# Colors for faulty vs non-faulty boxes (BGR, since cv2 draws in BGR)
COLOR_NONFAULTY = (0, 255, 0)   # green
COLOR_FAULTY = (0, 0, 255)      # red

# Label text styling
LABEL_FONT = cv2.FONT_HERSHEY_DUPLEX   # cleaner, less blocky than SIMPLEX
LABEL_SCALE = 0.4                       # smaller than the previous 0.6

# Dropdown Style
dropdown_style = """
    QComboBox {
        background-color: white;
        color: black;
        border: 1px solid gray;
        padding: 4px;
    }
    QComboBox QAbstractItemView {
        background-color: white;
        color: black;
        selection-background-color: #B5C6FF;
        selection-color: black;
    }
"""

# Maps dropdown text -> either a bit count (int), "stuck", or None (no fault)
FAULT_TYPE_MAP = {
    "None": None,
    "1 Bit": 1, "2 Bits": 2, "3 Bits": 3, "4 Bits": 4,
    "5 Bits": 5, "6 Bits": 6, "7 Bits": 7,
    "Stuck Bit": "stuck",
}

############### MAIN WINDOW ###############

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fault Tolerance Display")
        self.setWindowTitle("Fault Tolerance Display")
        self.setWindowIcon(QIcon("app_icon.png"))
        self.resize(1300, 700)

        # tracks which image is currently loaded/displayed
        self.current_image_path = IMAGE_PATH

        # Main widget to build on top off
        central_widget = QWidget()
        central_widget.setStyleSheet("""
            QWidget {
                background: qradialgradient(
                    cx: 0.5, cy: 0.5, radius: 0.7, fx: 0.5, fy: 0.5,
                    stop: 0 #1E222B,
                    stop: 1 #171A21
                );
            }
        """) #cx, cy (center of gradient), radius, fx, fy (brightest and lightest spots sit)
        self.setCentralWidget(central_widget)

        # Arranges everything into a row/column grid
        main_layout = QGridLayout()
        central_widget.setLayout(main_layout)

        # For Grid lines
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Make the top bar a trapezoid (GOLD side)
        top_bar_gold = TrapezoidBar()

        top_bar_gold_shadow = QGraphicsDropShadowEffect()
        top_bar_gold_shadow.setBlurRadius(20)
        top_bar_gold_shadow.setColor(QColor(0, 0, 0, 120))   # dark, mostly opaque
        top_bar_gold_shadow.setOffset(0, 6)                   # shifted down - shadow falls below the shape
        top_bar_gold.setGraphicsEffect(top_bar_gold_shadow)

        # Make the top bar a trapezoid (FAULT side)
        top_bar_fault = TrapezoidBar()

        top_bar_fault_shadow = QGraphicsDropShadowEffect()
        top_bar_fault_shadow.setBlurRadius(20)
        top_bar_fault_shadow.setColor(QColor(0, 0, 0, 120))   # dark, mostly opaque
        top_bar_fault_shadow.setOffset(0, 6)                   # shifted down - shadow falls below the shape
        top_bar_fault.setGraphicsEffect(top_bar_fault_shadow)

        # Object Count text, sitting on top of each trapezoid
        self.gold_count_number = QLabel("-")
        self.gold_count_number.setFont(QFont("HP Simplified Jpan", 29))
        self.gold_count_number.setStyleSheet("color: white; background: transparent; border: none;")
        self.gold_count_number.setParent(top_bar_gold)
        self.gold_count_number.adjustSize()

        self.gold_count_label = QLabel("Object Count")
        self.gold_count_label.setFont(QFont("HP Simplified Jpan", 19))
        self.gold_count_label.setStyleSheet("color: #A9ACD3; background: transparent; border: none;")
        self.gold_count_label.setParent(top_bar_gold)
        self.gold_count_label.adjustSize()

        self.fault_count_number = QLabel("-")
        self.fault_count_number.setFont(QFont("HP Simplified Jpan", 29))
        self.fault_count_number.setStyleSheet("color: white; background: transparent; border: none;")
        self.fault_count_number.setParent(top_bar_fault)
        self.fault_count_number.adjustSize()

        self.fault_count_label = QLabel("Object Count")
        self.fault_count_label.setFont(QFont("HP Simplified Jpan", 19))
        self.fault_count_label.setStyleSheet("color: #A9ACD3; background: transparent; border: none;")
        self.fault_count_label.setParent(top_bar_fault)
        self.fault_count_label.adjustSize()

        # Make bottom menu bar
        bottom_menu = BottomMenuBar()
        self.bottom_menu = bottom_menu

        bottom_menu_shadow = QGraphicsDropShadowEffect()
        bottom_menu_shadow.setBlurRadius(20)
        bottom_menu_shadow.setColor(QColor(0, 0, 0, 120))   # dark, mostly opaque
        bottom_menu_shadow.setOffset(0, 6)                   # shifted down - shadow falls below the shape
        bottom_menu.setGraphicsEffect(bottom_menu_shadow)

        # Choose Image box, sitting in the bottom menu's left side
        self.choose_image_box = QWidget(bottom_menu)
        self.choose_image_box.setStyleSheet("""
            background-color: rgba(0, 0, 0, 90);
            border: none;
            border-radius: 10px;
        """)

        self.choose_image_label = QLabel("Choose Image", self.choose_image_box)
        self.choose_image_label.setFont(QFont("Gadugi", 11))
        self.choose_image_label.setStyleSheet("color: white; background: transparent; border: none;")
        self.choose_image_label.adjustSize()

        self.folder_button = QPushButton(self.choose_image_box)
        self.folder_button.setIcon(QIcon("file_icon.png"))
        self.folder_button.setIconSize(QSize(48, 48))
        self.folder_button.setStyleSheet("""
            QPushButton {
                background: transparent;
                border: none;
            }
        """)
        self.folder_button.move(20, 45)
        self.folder_button.setFixedSize(60, 60)
        # now opens an image file picker, not a folder picker
        self.folder_button.clicked.connect(self.choose_image_dialog)

        # Make sidebar
        sidebar = QLabel("")
        sidebar.setStyleSheet("""
            QLabel {
                background: qradialgradient(
                    cx: 0.5, cy: 0.5, radius: 0.5, fx: 0.5, fy: 0.5,
                    stop: 0 #1D1E27,
                    stop: 1 #14151C
                );
                border: none;
                border-left: 3px solid #B5C6FF;
            }
        """)

        # Sidebar Title
        sidebar_title = QLabel()
        sidebar_title.setTextFormat(Qt.TextFormat.RichText)
        sidebar_title.setText(
            '<span style="color: white;">Fault </span>'
            '<span style="color: #E8692A;">Tolerance </span>'
            '<span style="color: white;">Menu</span>'
        )
        sidebar_title.setFont(QFont("Segoe UI Black", 20, QFont.Weight.Bold))
        sidebar_title.setStyleSheet("background: transparent; border: none;")

        # Make title bound of sidebar
        sidebar_title.setParent(sidebar)
        sidebar_title.move(20, 15)
        sidebar_title.adjustSize()

        # Add sidebar combo boxes
        fault_type_label = QLabel("Fault Injection Type")
        fault_type_label.setFont(QFont("Gadugi", 14))
        fault_type_label.setStyleSheet("color: #FCB048; background: transparent; border: none;")
        fault_type_label.setParent(sidebar)
        fault_type_label.move(24, 90)
        fault_type_label.adjustSize()

        self.fault_type_dropdown = QComboBox(sidebar)
        self.fault_type_dropdown.addItems([
            "None", "1 Bit", "2 Bits", "3 Bits", "4 Bits", "5 Bits", "6 Bits", "7 Bits", "Stuck Bit"
        ])
        self.fault_type_dropdown.move(24, 120)
        self.fault_type_dropdown.setFixedWidth(260)

        # Choose Resilience Method label + dropdown
        resilience_label = QLabel("Choose Resilience Method")
        resilience_label.setFont(QFont("Gadugi", 14))
        resilience_label.setStyleSheet("color: #FCB048; background: transparent; border: none;")
        resilience_label.setParent(sidebar)
        resilience_label.move(24, 165)
        resilience_label.adjustSize()

        self.resilience_dropdown = QComboBox(sidebar)
        self.resilience_dropdown.addItems([
            "None", "TMR", "DWC w/ Retry + Vote",
            "Weight ECC (SEC)", "Weight ECC (SECDED)", "Weight ECC (DEC)"
        ])
        self.resilience_dropdown.move(24, 195)
        self.resilience_dropdown.setFixedWidth(260)

        # Sidebar Border Glow
        glow = QGraphicsDropShadowEffect()
        glow.setBlurRadius(15)
        glow.setColor(QColor(181, 198, 255, 70))   # B5C6FF, faint
        glow.setOffset(-3, 0)   # shifted LEFT - glow sits right on/outside the left border
        sidebar.setGraphicsEffect(glow)

        # latency bar - no resilience
        self.latency_no_res_label = QLabel("Latency (No Resilience)")
        self.latency_no_res_label.setFont(QFont("HP Simplified Jpan", 14))
        self.latency_no_res_label.setStyleSheet("color: #9CA3AF; background: transparent; border: none;")
        self.latency_no_res_label.setParent(sidebar)
        self.latency_no_res_label.adjustSize()

        self.latency_no_res_bar = QProgressBar(sidebar)
        self.latency_no_res_bar.setRange(0, 1000)
        self.latency_no_res_bar.setValue(0)
        self.latency_no_res_bar.setTextVisible(False)
        self.latency_no_res_bar.setFixedSize(230, 10)
        self.latency_no_res_bar.setStyleSheet("""
            QProgressBar {
                background-color: #2A2E3B;
                border: none;
                border-radius: 5px;
            }
            QProgressBar::chunk {
                background-color: #E8692A;
                border-radius: 5px;
            }
        """)

        self.latency_no_res_value = QLabel("")
        self.latency_no_res_value.setFont(QFont("Segoe UI Black", 15, QFont.Weight.Bold))
        self.latency_no_res_value.setStyleSheet("color: white; background: transparent; border: none;")
        self.latency_no_res_value.setParent(sidebar)
        self.latency_no_res_value.adjustSize()

        # sdc rate - no resilience
        self.sdc_no_res_label = QLabel("SDC Rate % (Faulty Run)")
        self.sdc_no_res_label.setFont(QFont("HP Simplified Jpan", 14))
        self.sdc_no_res_label.setStyleSheet("color: #9CA3AF; background: transparent; border: none;")
        self.sdc_no_res_label.setParent(sidebar)
        self.sdc_no_res_label.adjustSize()

        self.sdc_no_res_bar = StripedBar("#481C49", "#6D2D70", "#FF56FC", sidebar)

        self.sdc_no_res_value = QLabel("N/A")
        self.sdc_no_res_value.setFont(QFont("Segoe UI Black", 15, QFont.Weight.Bold))
        self.sdc_no_res_value.setStyleSheet("color: white; background: transparent; border: none;")
        self.sdc_no_res_value.setParent(sidebar)
        self.sdc_no_res_value.adjustSize()

        # latency bar - with resilience
        self.latency_with_res_label = QLabel("Latency (With Resilience)")
        self.latency_with_res_label.setFont(QFont("HP Simplified Jpan", 14))
        self.latency_with_res_label.setStyleSheet("color: #9CA3AF; background: transparent; border: none;")
        self.latency_with_res_label.setParent(sidebar)
        self.latency_with_res_label.adjustSize()

        self.latency_with_res_bar = QProgressBar(sidebar)
        self.latency_with_res_bar.setRange(0, 1000)
        self.latency_with_res_bar.setValue(0)
        self.latency_with_res_bar.setTextVisible(False)
        self.latency_with_res_bar.setFixedSize(230, 10)
        self.latency_with_res_bar.setStyleSheet("""
            QProgressBar {
                background-color: #2A2E3B;
                border: none;
                border-radius: 5px;
            }
            QProgressBar::chunk {
                background-color: #38BC00;
                border-radius: 5px;
            }
        """)

        self.latency_with_res_value = QLabel("")
        self.latency_with_res_value.setFont(QFont("Segoe UI Black", 15, QFont.Weight.Bold))
        self.latency_with_res_value.setStyleSheet("color: white; background: transparent; border: none;")
        self.latency_with_res_value.setParent(sidebar)
        self.latency_with_res_value.adjustSize()

        # sdc rate - with resilience
        self.sdc_with_res_label = QLabel("SDC Rate % (Resilient Run)")
        self.sdc_with_res_label.setFont(QFont("HP Simplified Jpan", 14))
        self.sdc_with_res_label.setStyleSheet("color: #9CA3AF; background: transparent; border: none;")
        self.sdc_with_res_label.setParent(sidebar)
        self.sdc_with_res_label.adjustSize()

        self.sdc_with_res_bar = StripedBar("#193A40", "#285A63", "#20D8D2", sidebar)

        self.sdc_with_res_value = QLabel("N/A")
        self.sdc_with_res_value.setFont(QFont("Segoe UI Black", 15, QFont.Weight.Bold))
        self.sdc_with_res_value.setStyleSheet("color: white; background: transparent; border: none;")
        self.sdc_with_res_value.setParent(sidebar)
        self.sdc_with_res_value.adjustSize()

        self.sidebar = sidebar

        # Show Image (GOLD side)
        self.live_video_gold = QLabel()
        self.live_video_gold.setScaledContents(False)
        self.live_video_gold.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.live_video_gold.setStyleSheet("border: 1px solid white; background: transparent;")

        glow_gold = QGraphicsDropShadowEffect()
        glow_gold.setBlurRadius(25)
        glow_gold.setColor(QColor(42, 46, 60, 160))   # white, partially transparent
        glow_gold.setOffset(0, 0)   # centered glow, not a drop shadow to one side
        self.live_video_gold.setGraphicsEffect(glow_gold)

        # Show Image (FAULT side)
        self.live_video_fault = QLabel()
        self.live_video_fault.setScaledContents(False)
        self.live_video_fault.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.live_video_fault.setStyleSheet("border: 1px solid white; background: transparent;")

        glow_fault = QGraphicsDropShadowEffect()
        glow_fault.setBlurRadius(25)
        glow_fault.setColor(QColor(42, 46, 60, 160))   # white, partially transparent
        glow_fault.setOffset(0, 0)   # centered glow, not a drop shadow to one side
        self.live_video_fault.setGraphicsEffect(glow_fault)

        # left tag is "FAULTY RUN" in orange, right tag is "RESILIENT RUN" in green
        self.gold_tag = QLabel("FAULTY RUN")
        self.gold_tag.setFont(QFont("Gadugi", 14, QFont.Weight.Bold))
        self.gold_tag.setStyleSheet("""
            background-color: #E8692A;
            color: white;
            padding: 6px 14px;
        """)
        self.gold_tag.setParent(central_widget)
        self.gold_tag.adjustSize()

        self.fault_tag = QLabel("RESILIENT RUN")
        self.fault_tag.setFont(QFont("Gadugi", 14, QFont.Weight.Bold))
        self.fault_tag.setStyleSheet("""
            background-color: #2C752A;
            color: white;
            padding: 6px 14px;
        """)
        self.fault_tag.setParent(central_widget)
        self.fault_tag.adjustSize()

        gold_tag_shadow = QGraphicsDropShadowEffect()
        gold_tag_shadow.setBlurRadius(15)
        gold_tag_shadow.setColor(QColor(0, 0, 0, 150))
        gold_tag_shadow.setOffset(0, 4)
        self.gold_tag.setGraphicsEffect(gold_tag_shadow)

        fault_tag_shadow = QGraphicsDropShadowEffect()
        fault_tag_shadow.setBlurRadius(15)
        fault_tag_shadow.setColor(QColor(0, 0, 0, 150))
        fault_tag_shadow.setOffset(0, 4)
        self.fault_tag.setGraphicsEffect(fault_tag_shadow)

        # Run Inference Button
        run_button = QPushButton("Run Inference")
        run_button.setFont(QFont("Gadugi", 15))
        run_button.setStyleSheet("""
            QPushButton {
                background-color: #E8692A;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px;
            }
            QPushButton:hover {
                background-color: #D45E24;
            }
            QPushButton:pressed {
                background-color: #BF521F;
            }
        """)
        run_button.setParent(sidebar)
        run_button.setFixedWidth(260)
        run_button.move(24, 260)
        # button triggers inference, doesn't run automatically at startup
        run_button.clicked.connect(self.run_inference)

        # multi-run button grid, 3 rows x 2 columns
        multi_run_style = """
            QPushButton {
                background-color: #8E3120;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 4px;
            }
            QPushButton:hover {
                background-color: #7C2B1C;
            }
            QPushButton:pressed {
                background-color: #682418;
            }
        """

        self.multi_run_buttons = []
        run_counts = [10, 50, 100, 250, 500, 1000]
        for i, n in enumerate(run_counts):
            btn = QPushButton(f"Run {n} times")
            btn.setFont(QFont("Gadugi", 11))
            btn.setStyleSheet(multi_run_style)
            btn.setParent(sidebar)
            row = i // 2
            col = i % 2
            btn.setFixedSize(125, 30)
            btn.move(24 + col * 135, 310 + row * 38)
            btn.clicked.connect(lambda checked, n=n: self.run_multiple(n))
            self.multi_run_buttons.append(btn)

        for label in [top_bar_gold, top_bar_fault, bottom_menu]:
            label.setStyleSheet("background: transparent; border: 1px solid red;") # Make transparent

        main_layout.addWidget(top_bar_gold, 0, 1)
        main_layout.addWidget(top_bar_fault, 0, 3)
        main_layout.addWidget(self.live_video_gold, 2, 1)
        main_layout.addWidget(self.live_video_fault, 2, 3)
        main_layout.setAlignment(self.live_video_gold, Qt.AlignmentFlag.AlignCenter)
        main_layout.setAlignment(self.live_video_fault, Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(bottom_menu, 4, 1, 1, 3)   # spans 1 row, 3 columns
        main_layout.addWidget(sidebar, 0, 5, 5, 1)  # spans all 5 rows, now column 5

        main_layout.setColumnStretch(0, 1)    # left blank margin
        main_layout.setColumnStretch(1, 18)   # gold video column
        main_layout.setColumnStretch(2, 1)    # gap between the two videos
        main_layout.setColumnStretch(3, 18)   # fault video column
        main_layout.setColumnStretch(4, 2)    # right blank margin
        main_layout.setColumnStretch(5, 16)   # sidebar
        main_layout.setRowStretch(0, 8)   # top bar
        main_layout.setRowStretch(1, 1)   # blank gap
        main_layout.setRowStretch(2, 40)  # video - gets most vertical space
        main_layout.setRowStretch(3, 6)   # blank gap / boxes
        main_layout.setRowStretch(4, 16)  # bottom menu

        # Update styles
        self.fault_type_dropdown.setStyleSheet(dropdown_style)
        self.resilience_dropdown.setStyleSheet(dropdown_style)

        self.base_pixmap_gold = None
        self.base_pixmap_fault = None

        # set initial cell sizes before anything tries to scale against them
        self._cell_size_gold = self._grid_cell_size(1)
        self._cell_size_fault = self._grid_cell_size(3)

        # start in the empty/na state before any run has happened
        self._show_single_result(0, 0)
        self.latency_no_res_bar.setValue(0)
        self.latency_no_res_value.setText("")
        self.latency_with_res_bar.setValue(0)
        self.latency_with_res_value.setText("")

        # on startup, just load the plain image with no boxes - inference only runs when a button is clicked
        self.load_plain_image()
        self._warm_up_model()
        self._reposition_everything()

    ##### LOAD THE CURRENT IMAGE, NO BOXES YET #####

    def load_plain_image(self):
        """
        Loads self.current_image_path into both displays with no bounding
        boxes drawn, and resets the object-count text to a placeholder.
        Called on startup and whenever a new image is chosen. Does NOT
        run the model - that only happens in run_inference()/run_multiple().
        """
        plain_pixmap = get_display_image(self.current_image_path)

        self.base_pixmap_gold = plain_pixmap
        self.base_pixmap_fault = plain_pixmap

        self.gold_count_number.setText("-")
        self.gold_count_number.adjustSize()
        self.fault_count_number.setText("-")
        self.fault_count_number.adjustSize()

        self._rescale_to_label()

    ##### FILE PICKER FOR CHOOSING A NEW IMAGE #####

    def choose_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Image",
            r"C:\Users\218ro\rareplanes\test\PS-RGB_tiled",
            "Images (*.png *.jpg *.jpeg)"
        )
        if path:
            self.current_image_path = path
            self.load_plain_image()

    ##### ONE TRIAL - REUSED BY SINGLE RUN AND MULTI RUN #####

    def _run_one_trial(self, fault_spec, resilience_choice, img_tensor):
        """runs one fault+resilience trial, returns the detections and
        timings - shared by run_inference and run_multiple so the actual
        fault/resilience logic only lives in one place"""
        param = idx = orig_val = None

        if fault_spec is not None:
            param, idx, orig_val, corrupted_val, diff = inject_weight_fault_bits(models[0], fault_spec)
            param.data.view(-1)[idx] = corrupted_val

        # time the baseline (no resilience) single-model pass
        t0 = time.time()
        with torch.no_grad():
            raw0 = models[0](img_tensor)
        faulty_detections = decode_output_with_boxes(raw0, models[0])
        torch.cuda.synchronize()
        no_res_ms = (time.time() - t0) * 1000

        # time only the EXTRA work the resilience method adds on top of baseline
        t0 = time.time()

        if resilience_choice == "Weight ECC (SEC)" and fault_spec is not None:
            corrected_val, status = apply_sec(orig_val, corrupted_val, diff)
            param.data.view(-1)[idx] = corrected_val
            with torch.no_grad():
                raw_resilient = models[0](img_tensor)
            resilient_detections = decode_output_with_boxes(raw_resilient, models[0])

        elif resilience_choice == "Weight ECC (SECDED)" and fault_spec is not None:
            corrected_val, status = apply_secded(orig_val, corrupted_val, diff)
            param.data.view(-1)[idx] = corrected_val
            with torch.no_grad():
                raw_resilient = models[0](img_tensor)
            resilient_detections = decode_output_with_boxes(raw_resilient, models[0])

        elif resilience_choice == "Weight ECC (DEC)" and fault_spec is not None:
            corrected_val, status = apply_dec(orig_val, corrupted_val, diff)
            param.data.view(-1)[idx] = corrected_val
            with torch.no_grad():
                raw_resilient = models[0](img_tensor)
            resilient_detections = decode_output_with_boxes(raw_resilient, models[0])

        elif resilience_choice == "TMR":
            with torch.no_grad():
                raw1 = models[1](img_tensor)
                raw2 = models[2](img_tensor)
            boxed_results = [
                faulty_detections,
                decode_output_with_boxes(raw1, models[1]),
                decode_output_with_boxes(raw2, models[2]),
            ]
            counts = [len(r) for r in boxed_results]
            voted_count = max(set(counts), key=counts.count)
            resilient_detections = next(r for r in boxed_results if len(r) == voted_count)

        elif resilience_choice == "DWC w/ Retry + Vote":
            with torch.no_grad():
                raw1 = models[1](img_tensor)
            r1 = decode_output_with_boxes(raw1, models[1])
            if len(faulty_detections) == len(r1):
                resilient_detections = faulty_detections
            else:
                with torch.no_grad():
                    raw2 = models[2](img_tensor)
                r2 = decode_output_with_boxes(raw2, models[2])
                boxed_results = [faulty_detections, r1, r2]
                counts = [len(r) for r in boxed_results]
                voted_count = max(set(counts), key=counts.count)
                resilient_detections = next(r for r in boxed_results if len(r) == voted_count)

        else:  # "None", or Weight ECC variant with no fault selected
            resilient_detections = faulty_detections

        torch.cuda.synchronize()
        extra_ms = (time.time() - t0) * 1000
        with_res_ms = no_res_ms + extra_ms

        if param is not None:
            restore_weight(param, idx, orig_val)

        return faulty_detections, resilient_detections, no_res_ms, with_res_ms

    ##### SINGLE RUN #####

    def run_inference(self):
        """single run - shows this run's latency, sdc bars go back to
        n/a since sdc rate only means something across multiple trials"""
        fault_spec = FAULT_TYPE_MAP[self.fault_type_dropdown.currentText()]
        resilience_choice = self.resilience_dropdown.currentText()

        img_tensor = load_image_tensor(self.current_image_path)
        img_array = (img_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        faulty_detections, resilient_detections, no_res_ms, with_res_ms = self._run_one_trial(
            fault_spec, resilience_choice, img_tensor
        )

        self.base_pixmap_gold = load_image_with_boxes(img_array, faulty_detections)
        self.base_pixmap_fault = load_image_with_boxes(img_array, resilient_detections)

        self.gold_count_number.setText(str(len(faulty_detections)))
        self.gold_count_number.adjustSize()
        self.fault_count_number.setText(str(len(resilient_detections)))
        self.fault_count_number.adjustSize()

        self._show_single_result(no_res_ms, with_res_ms)

        self._rescale_to_label()
        self._reposition_count_text()
        self._reposition_sidebar_bars()

    ##### MULTI RUN #####

    def run_multiple(self, n):
        """runs n trials back to back, tracks average latency for both
        paths and sdc rate (faulty vs golden, resilient vs golden) across
        all n trials. golden comes from models[1], which never gets
        corrupted since inject_weight_fault_bits only ever touches
        models[0]"""
        fault_spec = FAULT_TYPE_MAP[self.fault_type_dropdown.currentText()]
        resilience_choice = self.resilience_dropdown.currentText()

        img_tensor = load_image_tensor(self.current_image_path)
        img_array = (img_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        with torch.no_grad():
            raw_golden = models[1](img_tensor)
        golden_detections = decode_output(raw_golden, models[1])

        total_no_res_ms = 0.0
        total_with_res_ms = 0.0
        sdc_no_res_count = 0
        sdc_with_res_count = 0

        faulty_detections = resilient_detections = []

        for _ in range(n):
            faulty_detections, resilient_detections, no_res_ms, with_res_ms = self._run_one_trial(
                fault_spec, resilience_choice, img_tensor
            )
            total_no_res_ms += no_res_ms
            total_with_res_ms += with_res_ms

            if not classify_boxed(golden_detections, faulty_detections):
                sdc_no_res_count += 1
            if not classify_boxed(golden_detections, resilient_detections):
                sdc_with_res_count += 1

        avg_no_res_ms = total_no_res_ms / n
        avg_with_res_ms = total_with_res_ms / n
        sdc_no_res_pct = sdc_no_res_count / n * 100
        sdc_with_res_pct = sdc_with_res_count / n * 100

        self.base_pixmap_gold = load_image_with_boxes(img_array, faulty_detections)
        self.base_pixmap_fault = load_image_with_boxes(img_array, resilient_detections)

        self.gold_count_number.setText(str(len(faulty_detections)))
        self.gold_count_number.adjustSize()
        self.fault_count_number.setText(str(len(resilient_detections)))
        self.fault_count_number.adjustSize()

        self._show_multi_result(avg_no_res_ms, avg_with_res_ms, sdc_no_res_pct, sdc_with_res_pct)

        self._rescale_to_label()
        self._reposition_count_text()
        self._reposition_sidebar_bars()

    ##### DISPLAY HELPERS FOR SINGLE VS MULTI RUN STATE #####

    def _show_single_result(self, no_res_ms, with_res_ms):
        """plain labels, this run's ms, sdc bars back to n/a"""
        self.latency_no_res_label.setTextFormat(Qt.TextFormat.PlainText)
        self.latency_no_res_label.setText("Latency (No Resilience)")
        self.latency_no_res_label.adjustSize()
        self.latency_with_res_label.setTextFormat(Qt.TextFormat.PlainText)
        self.latency_with_res_label.setText("Latency (With Resilience)")
        self.latency_with_res_label.adjustSize()

        self.latency_no_res_bar.setValue(min(int(round(no_res_ms)), 1000))
        self.latency_no_res_value.setText(f"{no_res_ms:.0f}ms")
        self.latency_no_res_value.adjustSize()

        self.latency_with_res_bar.setValue(min(int(round(with_res_ms)), 1000))
        self.latency_with_res_value.setText(f"{with_res_ms:.0f}ms")
        self.latency_with_res_value.adjustSize()

        self.sdc_no_res_bar.set_na()
        self.sdc_no_res_value.setText("N/A")
        self.sdc_no_res_value.adjustSize()

        self.sdc_with_res_bar.set_na()
        self.sdc_with_res_value.setText("N/A")
        self.sdc_with_res_value.adjustSize()

    def _show_multi_result(self, avg_no_res_ms, avg_with_res_ms, sdc_no_res_pct, sdc_with_res_pct):
        """bold AVG prefix on latency labels, sdc bars filled with
        the real rate from the multi-run"""
        self.latency_no_res_label.setTextFormat(Qt.TextFormat.RichText)
        self.latency_no_res_label.setText("<b>AVG</b> Latency (No Resilience)")
        self.latency_no_res_label.adjustSize()
        self.latency_with_res_label.setTextFormat(Qt.TextFormat.RichText)
        self.latency_with_res_label.setText("<b>AVG</b> Latency (With Resilience)")
        self.latency_with_res_label.adjustSize()

        self.latency_no_res_bar.setValue(min(int(round(avg_no_res_ms)), 1000))
        self.latency_no_res_value.setText(f"{avg_no_res_ms:.0f}ms")
        self.latency_no_res_value.adjustSize()

        self.latency_with_res_bar.setValue(min(int(round(avg_with_res_ms)), 1000))
        self.latency_with_res_value.setText(f"{avg_with_res_ms:.0f}ms")
        self.latency_with_res_value.adjustSize()

        self.sdc_no_res_bar.set_value(sdc_no_res_pct)
        self.sdc_no_res_value.setText(f"{sdc_no_res_pct:.1f}%")
        self.sdc_no_res_value.adjustSize()

        self.sdc_with_res_bar.set_value(sdc_with_res_pct)
        self.sdc_with_res_value.setText(f"{sdc_with_res_pct:.1f}%")
        self.sdc_with_res_value.adjustSize()

    ##### FOR WHEN WINDOW IS RESIZED #####

    def resizeEvent(self, event):
        # capture the available cell size before the labels shrink to image size
        self._cell_size_gold = self._grid_cell_size(1)
        self._cell_size_fault = self._grid_cell_size(3)
        self._reposition_everything()
        super().resizeEvent(event)

    def _grid_cell_size(self, column):
        # approximate available cell size from the grid's current column/row stretch
        total_w = self.centralWidget().width()
        total_h = self.centralWidget().height()
        col_stretches = {0: 1, 1: 18, 2: 1, 3: 18, 4: 2, 5: 16}
        row_stretches = {0: 8, 1: 1, 2: 40, 3: 6, 4: 16}
        col_total = sum(col_stretches.values())
        row_total = sum(row_stretches.values())
        w = int(total_w * col_stretches[column] / col_total)
        h = int(total_h * row_stretches[2] / row_total)
        return QSize(w, h)

    # bundles every reposition call in one place - used on resize AND once at startup
    def _reposition_everything(self):
        self._rescale_to_label()
        self._reposition_sidebar_bars()
        self._reposition_tags()
        self._reposition_count_text()
        self._reposition_choose_image_box()

    def _reposition_count_text(self):
        left_margin = 55

        gold_parent_height = self.gold_count_number.parentWidget().height()
        number_y = (gold_parent_height - self.gold_count_number.height()) // 2

        self.gold_count_number.move(left_margin, number_y)
        self.gold_count_label.move(
            left_margin + self.gold_count_number.width() + 5,
            number_y + (self.gold_count_number.height() - self.gold_count_label.height()) // 2 + 5
        )

        fault_parent_height = self.fault_count_number.parentWidget().height()
        fault_number_y = (fault_parent_height - self.fault_count_number.height()) // 2

        self.fault_count_number.move(left_margin, fault_number_y)
        self.fault_count_label.move(
            left_margin + self.fault_count_number.width() + 5,
            fault_number_y + (self.fault_count_number.height() - self.fault_count_label.height()) // 2 + 5
        )

    def _reposition_tags(self):
        gold_geo = self.live_video_gold.geometry()
        fault_geo = self.live_video_fault.geometry()
        menu_geo = self.bottom_menu.geometry()

        # available vertical space between video bottom and menu top
        gap_top = gold_geo.y() + gold_geo.height()
        gap_bottom = menu_geo.y()
        gap_height = gap_bottom - gap_top

        # center the tag vertically within that gap, never overlapping either side
        tag_y = gap_top + (gap_height - self.gold_tag.height()) // 2

        gold_x = gold_geo.x() + (gold_geo.width() - self.gold_tag.width()) // 2
        self.gold_tag.move(gold_x, tag_y)

        fault_x = fault_geo.x() + (fault_geo.width() - self.fault_tag.width()) // 2
        self.fault_tag.move(fault_x, tag_y)

    def _reposition_sidebar_bars(self):
        sidebar_height = self.sidebar.height()
        bottom_margin = 65

        sdc_with_y = sidebar_height - bottom_margin
        latency_with_y = sdc_with_y - 60
        sdc_no_y = latency_with_y - 60
        latency_no_y = sdc_no_y - 60

        self.latency_no_res_label.move(24, latency_no_y)
        self.latency_no_res_bar.move(24, latency_no_y + 25)
        self.latency_no_res_value.move(275, latency_no_y + 20)

        self.sdc_no_res_label.move(24, sdc_no_y)
        self.sdc_no_res_bar.move(24, sdc_no_y + 25)
        self.sdc_no_res_value.move(275, sdc_no_y + 20)

        self.latency_with_res_label.move(24, latency_with_y)
        self.latency_with_res_bar.move(24, latency_with_y + 25)
        self.latency_with_res_value.move(275, latency_with_y + 20)

        self.sdc_with_res_label.move(24, sdc_with_y)
        self.sdc_with_res_bar.move(24, sdc_with_y + 25)
        self.sdc_with_res_value.move(275, sdc_with_y + 20)

    def _reposition_choose_image_box(self):
        self.choose_image_box.move(30, 15)
        self.choose_image_box.setFixedSize(150, 100)   # taller than before

        box_width = self.choose_image_box.width()

        choose_image_label_width = self.choose_image_label.width()
        self.choose_image_label.move((box_width - choose_image_label_width) // 2, 10)

        icon_size = 70
        self.folder_button.setIconSize(QSize(icon_size, icon_size))
        self.folder_button.setFixedSize(icon_size, icon_size)
        self.folder_button.move((box_width - icon_size) // 2, 30)

    def _rescale_to_label(self):
        if self.base_pixmap_gold is not None:
            # scale against the cell size we stored, not the label's own size,
            # since the label now shrinks to match the image
            scaled_gold = self.base_pixmap_gold.scaled(
                self._cell_size_gold.width(),
                self._cell_size_gold.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.live_video_gold.setFixedSize(scaled_gold.size())
            self.live_video_gold.setPixmap(scaled_gold)

        if self.base_pixmap_fault is not None:
            scaled_fault = self.base_pixmap_fault.scaled(
                self._cell_size_fault.width(),
                self._cell_size_fault.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.live_video_fault.setFixedSize(scaled_fault.size())
            self.live_video_fault.setPixmap(scaled_fault)

    def _warm_up_model(self):
        """runs one throwaway inference at startup so the first real
        click of run inference isn't also the gpu's first ever call.
        also runs one with a fault injected, since the corrupted weight
        can trigger a different (not-yet-jit-compiled) kernel path"""
        img_tensor = load_image_tensor(self.current_image_path)
        with torch.no_grad():
            models[0](img_tensor)
            models[1](img_tensor)
            models[2](img_tensor)

        param, idx, orig_val, corrupted_val, diff = inject_weight_fault_bits(models[0], 1)
        param.data.view(-1)[idx] = corrupted_val
        with torch.no_grad():
            models[0](img_tensor)
        restore_weight(param, idx, orig_val)

############### DRAW A TRAPEZOID ###############

class TrapezoidBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(60)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        cut = 40

        path = QPainterPath()
        path.moveTo(QPointF(0, 0))          # top-left, full width
        path.lineTo(QPointF(w, 0))          # top-right, full width
        path.lineTo(QPointF(w - cut, h))    # bottom-right, pulled inward
        path.lineTo(QPointF(cut, h))        # bottom-left, pulled inward
        path.closeSubpath()

        painter.fillPath(path, QBrush(QColor("#494E6B")))

############### DRAW BOTTOM MENU SHAPE ###############

class BottomMenuBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(60)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        corner_cut = 20   # size of the 45-degree cut - equal in both directions for a true 45°

        path = QPainterPath()
        path.moveTo(QPointF(corner_cut, 0))           # start after the top-left cut
        path.lineTo(QPointF(w - corner_cut, 0))       # top edge, stopping before top-right cut
        path.lineTo(QPointF(w, corner_cut))           # diagonal cut on top-right
        path.lineTo(QPointF(w, h))                    # right edge, straight down
        path.lineTo(QPointF(0, h))                    # bottom edge, straight across
        path.lineTo(QPointF(0, corner_cut))           # left edge, straight up
        path.closeSubpath()                           # diagonal cut on top-left, back to start

        painter.fillPath(path, QBrush(QColor("#30365D")))

############### STRIPED/FILLED BAR FOR SDC RATE ###############

class StripedBar(QWidget):
    """shows diagonal two-color stripes when no sdc data exists yet (na mode),
    or a normal filled bar once a real percentage is known (value mode)"""
    def __init__(self, stripe_color1, stripe_color2, fill_color, parent=None):
        super().__init__(parent)
        self.stripe_color1 = QColor(stripe_color1)
        self.stripe_color2 = QColor(stripe_color2)
        self.fill_color = QColor(fill_color)
        self.mode = "na"
        self.value = 0
        self.setFixedSize(230, 10)

    def set_na(self):
        self.mode = "na"
        self.update()

    def set_value(self, pct):
        self.mode = "value"
        self.value = max(0, min(100, pct))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()

        path = QPainterPath()
        path.addRoundedRect(float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()), 5, 5)
        painter.setClipPath(path)

        if self.mode == "na":
            painter.fillRect(rect, QColor("#2A2E3B"))
            stripe_width = 10
            step = stripe_width * 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#3E4456"))
            x = -rect.height()
            while x < rect.width() + rect.height():
                poly_points = [
                    QPointF(x, rect.height()),
                    QPointF(x + rect.height(), 0),
                    QPointF(x + rect.height() + stripe_width, 0),
                    QPointF(x + stripe_width, rect.height()),
                ]
                painter.drawPolygon(poly_points)
                x += step
        else:
            painter.fillRect(rect, QColor("#2A2E3B"))
            filled_w = int(rect.width() * self.value / 100)
            painter.fillRect(0, 0, filled_w, rect.height(), self.fill_color)
            
############### LOAD IMAGE WITH BOXES (faulty + non-faulty) ###############

def load_image_with_boxes(img_array, nonfaulty_detections, faulty_detections=None):
    """
    Draws non-faulty detections in green and faulty detections (if given)
    in red, on the same image, so they can be visually compared directly.
    """
    img = img_array.copy()

    # Non-faulty (baseline / majority-voted) detections
    for (x1, y1, x2, y2), cls, conf in nonfaulty_detections:
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_NONFAULTY, 1)
        text = f"{cls}  {conf:.2f}"
        cv2.putText(img, text, (x1, y2 + 14), LABEL_FONT, LABEL_SCALE, COLOR_NONFAULTY, 1, cv2.LINE_AA)

    # Faulty detections, drawn on top in a different color
    if faulty_detections:
        for (x1, y1, x2, y2), cls, conf in faulty_detections:
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_FAULTY, 1)
            text = f"{cls}  {conf:.2f}"
            cv2.putText(img, text, (x1, y1 - 5), LABEL_FONT, LABEL_SCALE, COLOR_FAULTY, 1, cv2.LINE_AA)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)

############### GET THE DETECTION ###############

def inject_neuron_fault(model, fault_spec):
    """Same mechanism as faults.inject_fault_direct, but takes an exact bit
    count (int) or 'stuck' directly, so the GUI's per-bit dropdown options
    (1 Bit...7 Bits) can be honored exactly instead of only single/multi/stuck."""
    if fault_spec is None:
        return None
    target_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    layer_idx = random.randint(0, len(target_layers) - 1)
    target_layer = target_layers[layer_idx]

    def hook(module, input_val, output):
        _, C, H, W = output.shape
        c = random.randint(0, C - 1)
        h = random.randint(0, H - 1)
        w = random.randint(0, W - 1)
        orig_val = output[0, c, h, w].item()
        if fault_spec == "stuck":
            output[0, c, h, w] = stuck_bit(orig_val)
        else:
            output[0, c, h, w] = flip_bits(orig_val, fault_spec)
        return output

    return target_layer.register_forward_hook(hook)

def inject_weight_fault_bits(model, fault_spec):
    """Same idea as ecc.inject_weight_fault, but for an exact bit count or
    'stuck', since Weight ECC needs weight-level (not neuron-hook) corruption."""
    target_params = [p for name, p in model.named_parameters() if "weight" in name]
    param = random.choice(target_params)
    flat = param.data.view(-1)
    idx = random.randint(0, flat.numel() - 1)
    orig_val = flat[idx].item()
    if fault_spec == "stuck":
        corrupted_val, diff = stuck_bit_count(orig_val)
    else:
        corrupted_val, diff = flip_bits_count(orig_val, fault_spec)
    return param, idx, orig_val, corrupted_val, diff

def get_real_detection(path, model_index=0):
    img_tensor = load_image_tensor(path)

    with torch.no_grad():
        raw = models[model_index](img_tensor)

    detect_layer = models[model_index].model[-1]
    preds = raw[0] if isinstance(raw, tuple) else raw
    preds = preds.transpose(1, 2)
    out = detect_layer.postprocess(preds)[0]
    mask = out[:, 4] > 0.25
    out = out[mask]

    img_array = (img_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    detections = []
    for row in out:
        cx, cy, w, h = row[0].item(), row[1].item(), row[2].item(), row[3].item()
        conf = row[4].item()
        cls = int(row[5].item())
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        detections.append(((x1, y1, x2, y2), cls, conf))

    return detections, img_array

def decode_output_with_boxes(raw_output, model):
    """same as decode.decode_output but keeps box coords for drawing.
    needs the same nms step or counts balloon with duplicate boxes.
    also drops any detection with nan/inf coords, since a severe bit
    flip can corrupt a weight badly enough to produce them"""
    detect_layer = model.model[-1]
    preds = raw_output[0] if isinstance(raw_output, tuple) else raw_output
    preds = preds.transpose(1, 2)
    out = detect_layer.postprocess(preds)[0]
    mask = out[:, 4] > 0.25
    out = out[mask]
    if out.shape[0] == 0:
        return []

    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

    finite_mask = torch.isfinite(boxes_xyxy).all(dim=1) & torch.isfinite(out[:, 4])
    out = out[finite_mask]
    boxes_xyxy = boxes_xyxy[finite_mask]
    if out.shape[0] == 0:
        return []

    scores = out[:, 4]
    classes = out[:, 5]
    keep = batched_nms(boxes_xyxy, scores, classes, iou_threshold=0.45)
    out = out[keep]
    boxes_xyxy = boxes_xyxy[keep]

    detections = []
    for row, box in zip(out, boxes_xyxy):
        conf = row[4].item()
        cls = int(row[5].item())
        x1v, y1v, x2v, y2v = int(box[0].item()), int(box[1].item()), int(box[2].item()), int(box[3].item())
        detections.append(((x1v, y1v, x2v, y2v), cls, conf))
    return detections

def classify_boxed(golden_detections, detections):
    """same comparison idea as methods.common.classify, adapted for our
    (box, cls, conf) tuples instead of (cls, conf). true = masked/correct,
    false = sdc"""
    golden_classes = sorted([g[0] for g in golden_detections])
    result_classes = sorted([d[1] for d in detections])
    return golden_classes == result_classes

# loads+letterboxes an image for display only, no model run, so "Choose Image" doesn't trigger inference
def get_display_image(path):
    img_tensor = load_image_tensor(path)
    img_array = (img_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)

############### PRETTY COLORS ###############

def get_class_color(cls):
    golden_ratio = 0.618033988749895
    hue = (cls * golden_ratio) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))

############### MAIN CODE ###############

app = QApplication(sys.argv)    # Engine to power GUI
window = MainWindow()           # Create instance of class window
window.show()                   # Show da window
window.resize(window.width() + 1, window.height())
window.resize(window.width() - 1, window.height())
app.exec()                      # Start the loop