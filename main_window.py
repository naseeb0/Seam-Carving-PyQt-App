import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSpinBox, QSlider, QCheckBox,
    QFileDialog, QMessageBox, QGroupBox,
    QSplitter, QProgressDialog, QFrame, QSizePolicy
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from PyQt6.QtGui import QPixmap, QImage, QFont, QAction
from seam_carving import SeamCarving


class WorkerThread(QThread):
    """Thread for seam carving operations to prevent UI freezing"""
    progress = pyqtSignal(int)
    finished = pyqtSignal(np.ndarray, list)  # result + empty list (for compatibility)
    error = pyqtSignal(str)
    
    def __init__(self, image, operation, **kwargs):
        super().__init__()
        self.image = image
        self.operation = operation
        self.kwargs = kwargs
        self._is_cancelled = False
    
    def cancel(self):
        self._is_cancelled = True
    
    def run(self):
        try:
            if self.operation == 'resize_width':
                new_width = self.kwargs.get('new_width')
                protection_mask = self.kwargs.get('protection_mask')
                
                if new_width is None:
                    self.error.emit("No width specified")
                    return
                
                def progress_callback(p):
                    if not self._is_cancelled:
                        self.progress.emit(p)
                
                result = SeamCarving.resize_width(
                    self.image, new_width,
                    protection_mask=protection_mask,
                    progress_callback=progress_callback
                )
                self.finished.emit(result, [])
                
            elif self.operation == 'resize_height':
                new_height = self.kwargs.get('new_height')
                protection_mask = self.kwargs.get('protection_mask')
                
                if new_height is None:
                    self.error.emit("No height specified")
                    return
                
                def progress_callback(p):
                    if not self._is_cancelled:
                        self.progress.emit(p)
                
                result = SeamCarving.resize_height(
                    self.image, new_height,
                    protection_mask=protection_mask,
                    progress_callback=progress_callback
                )
                self.finished.emit(result, [])
                
            elif self.operation == 'remove_object':
                mask = self.kwargs.get('mask')
                if mask is None:
                    self.error.emit("No mask specified")
                    return
                
                if not np.any(mask > 0):
                    self.error.emit("Please draw on the image to mark the object to remove")
                    return
                
                def progress_callback(p):
                    if not self._is_cancelled:
                        self.progress.emit(p)
                
                result = SeamCarving.remove_object(self.image, mask, progress_callback=progress_callback)
                self.progress.emit(100)
                self.finished.emit(result, [])
                
        except Exception as e:
            self.error.emit(str(e))


class CanvasWidget(QLabel):
    """Interactive canvas for drawing object masks and protection masks"""
    mask_updated = pyqtSignal(np.ndarray)
    protection_mask_updated = pyqtSignal(np.ndarray)
    
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.display_image = None
        self.mask = None  # For object removal
        self.protection_mask = None  # For protecting areas
        self.drawing = False
        self.brush_size = 20
        self.brush_color = 255  # White for marking object
        self.mode = 'remove'  # 'remove' or 'protect'
        self.last_point = None
        self.setMouseTracking(True)
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.offset_x = 0
        self.offset_y = 0
    
    def set_image(self, image):
        self.original_image = image
        if image is not None:
            h, w = image.shape[:2]
            self.mask = np.zeros((h, w), dtype=np.uint8)
            self.protection_mask = np.zeros((h, w), dtype=np.uint8)
            self.update_display()
    
    def set_mode(self, mode):
        """Set drawing mode: 'remove' or 'protect'"""
        self.mode = mode
    
    def update_display(self):
        if self.original_image is None:
            return
        
        # Create display image (original + mask overlay)
        display = self.original_image.copy()
        
        # Overlay protection mask (green)
        if self.protection_mask is not None and np.any(self.protection_mask > 0):
            overlay = display.copy()
            overlay[self.protection_mask > 0] = [80, 255, 80]  # Green highlight
            display = cv2.addWeighted(display, 0.7, overlay, 0.3, 0)
        
        # Overlay removal mask (red)
        if self.mask is not None and np.any(self.mask > 0):
            overlay = display.copy()
            overlay[self.mask > 0] = [255, 80, 80]  # Red highlight
            display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)
        
        self.display_image = display
        
        # Convert to QPixmap
        height, width, channel = display.shape
        bytes_per_line = 3 * width
        q_img = QImage(display.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
        
        # Scale to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        label_size = self.size()
        scaled_pixmap = pixmap.scaled(
            label_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        # Calculate scaling factors and offsets for coordinate mapping
        self.scale_x = width / scaled_pixmap.width() if scaled_pixmap.width() > 0 else 1.0
        self.scale_y = height / scaled_pixmap.height() if scaled_pixmap.height() > 0 else 1.0
        self.offset_x = (label_size.width() - scaled_pixmap.width()) // 2
        self.offset_y = (label_size.height() - scaled_pixmap.height()) // 2
        
        self.setPixmap(scaled_pixmap)
    
    def map_to_image_coords(self, point):
        """Map widget coordinates to image coordinates"""
        x = int((point.x() - self.offset_x) * self.scale_x)
        y = int((point.y() - self.offset_y) * self.scale_y)
        return x, y
    
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.original_image is not None:
            self.drawing = True
            self.last_point = event.pos()
            self.draw_point(self.last_point)
    
    def mouseMoveEvent(self, event):
        if self.drawing and self.last_point and self.original_image is not None:
            current_point = event.pos()
            self.draw_line(self.last_point, current_point)
            self.last_point = current_point
    
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False
            self.last_point = None
            if self.mask is not None:
                self.mask_updated.emit(self.mask.copy())
    
    def draw_point(self, point):
        if self.original_image is None:
            return
        
        img_x, img_y = self.map_to_image_coords(point)
        
        # Ensure coordinates are within bounds
        if self.mode == 'remove':
            if self.mask is None:
                return
            h, w = self.mask.shape
            if 0 <= img_x < w and 0 <= img_y < h:
                cv2.circle(self.mask, (img_x, img_y), self.brush_size, self.brush_color, -1)
                self.update_display()
                self.mask_updated.emit(self.mask.copy())
        elif self.mode == 'protect':
            if self.protection_mask is None:
                return
            h, w = self.protection_mask.shape
            if 0 <= img_x < w and 0 <= img_y < h:
                cv2.circle(self.protection_mask, (img_x, img_y), self.brush_size, self.brush_color, -1)
                self.update_display()
                self.protection_mask_updated.emit(self.protection_mask.copy())
    
    def draw_line(self, start, end):
        if self.original_image is None:
            return
        
        start_x, start_y = self.map_to_image_coords(start)
        end_x, end_y = self.map_to_image_coords(end)
        
        if self.mode == 'remove':
            if self.mask is None:
                return
            cv2.line(self.mask, (start_x, start_y), (end_x, end_y), 
                    self.brush_color, self.brush_size * 2)
            self.update_display()
            self.mask_updated.emit(self.mask.copy())
        elif self.mode == 'protect':
            if self.protection_mask is None:
                return
            cv2.line(self.protection_mask, (start_x, start_y), (end_x, end_y), 
                    self.brush_color, self.brush_size * 2)
            self.update_display()
            self.protection_mask_updated.emit(self.protection_mask.copy())
    
    def clear_mask(self):
        if self.mask is not None:
            self.mask.fill(0)
            self.update_display()
            self.mask_updated.emit(self.mask.copy())
    
    def clear_protection_mask(self):
        if self.protection_mask is not None:
            self.protection_mask.fill(0)
            self.update_display()
            self.protection_mask_updated.emit(self.protection_mask.copy())
    
    def clear_all_masks(self):
        self.clear_mask()
        self.clear_protection_mask()
    
    def set_brush_size(self, size):
        self.brush_size = size
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.original_image is not None:
            self.update_display()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.processed_image = None
        self.worker_thread = None
        self.progress_dialog = None
        self.history = []  # For undo functionality
        self.init_ui()
        self.apply_styles()
    
    def init_ui(self):
        self.setWindowTitle("Seam Carving - Naseeb, Pankaj, Shyam, Mekoya")
        self.setGeometry(100, 100, 1400, 850)
        self.setMinimumSize(1000, 700)
        
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)
        
        # Splitter for left and right panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel (Controls)
        left_widget = QWidget()
        left_widget.setMaximumWidth(380)
        left_widget.setMinimumWidth(320)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(12)
        
        # Title
        title_label = QLabel("Seam Carving")
        title_label.setObjectName("titleLabel")
        left_layout.addWidget(title_label)
        
        # File operations
        file_group = QGroupBox("📁 File Operations")
        file_layout = QVBoxLayout()
        file_layout.setSpacing(8)
        
        self.open_btn = QPushButton("Open Image")
        self.open_btn.clicked.connect(self.open_image)
        self.open_btn.setMinimumHeight(40)
        file_layout.addWidget(self.open_btn)
        
        self.save_btn = QPushButton("Save Result")
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setMinimumHeight(40)
        file_layout.addWidget(self.save_btn)
        
        file_group.setLayout(file_layout)
        left_layout.addWidget(file_group)
        
        # Resize controls
        resize_group = QGroupBox("📐 Seam Carving Resize (Expand/Shrink)")
        resize_layout = QVBoxLayout()
        resize_layout.setSpacing(10)
        
        resize_info = QLabel("Supports both expansion and reduction")
        resize_info.setObjectName("instructionLabel")
        resize_layout.addWidget(resize_info)
        
        # Width resize
        width_layout = QHBoxLayout()
        width_label = QLabel("New Width:")
        width_label.setMinimumWidth(80)
        width_layout.addWidget(width_label)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(10, 5000)
        self.width_spin.setValue(500)
        self.width_spin.setMinimumHeight(35)
        width_layout.addWidget(self.width_spin)
        self.resize_width_btn = QPushButton("Apply")
        self.resize_width_btn.clicked.connect(self.resize_width)
        self.resize_width_btn.setMinimumHeight(35)
        self.resize_width_btn.setMaximumWidth(80)
        width_layout.addWidget(self.resize_width_btn)
        resize_layout.addLayout(width_layout)
        
        # Height resize
        height_layout = QHBoxLayout()
        height_label = QLabel("New Height:")
        height_label.setMinimumWidth(80)
        height_layout.addWidget(height_label)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(10, 5000)
        self.height_spin.setValue(500)
        self.height_spin.setMinimumHeight(35)
        height_layout.addWidget(self.height_spin)
        self.resize_height_btn = QPushButton("Apply")
        self.resize_height_btn.clicked.connect(self.resize_height)
        self.resize_height_btn.setMinimumHeight(35)
        self.resize_height_btn.setMaximumWidth(80)
        height_layout.addWidget(self.resize_height_btn)
        resize_layout.addLayout(height_layout)
        
        resize_group.setLayout(resize_layout)
        left_layout.addWidget(resize_group)
        
        
        # Object removal controls
        object_group = QGroupBox("🎯 Object Removal")
        object_layout = QVBoxLayout()
        object_layout.setSpacing(10)
        
        instruction_label = QLabel("Draw on canvas: Red = Remove")
        instruction_label.setWordWrap(True)
        instruction_label.setObjectName("instructionLabel")
        object_layout.addWidget(instruction_label)
        
        # Brush controls
        brush_layout = QHBoxLayout()
        brush_layout.addWidget(QLabel("Brush Size:"))
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(5, 100)
        self.brush_slider.setValue(20)
        self.brush_slider.valueChanged.connect(self.update_brush_size)
        brush_layout.addWidget(self.brush_slider)
        self.brush_label = QLabel("20px")
        self.brush_label.setMinimumWidth(45)
        brush_layout.addWidget(self.brush_label)
        object_layout.addLayout(brush_layout)
        
        # Object removal buttons
        button_layout = QHBoxLayout()
        self.clear_mask_btn = QPushButton("Clear All")
        self.clear_mask_btn.clicked.connect(self.clear_all_masks)
        self.clear_mask_btn.setMinimumHeight(38)
        self.remove_object_btn = QPushButton("Remove Object")
        self.remove_object_btn.clicked.connect(self.remove_object)
        self.remove_object_btn.setMinimumHeight(38)
        self.remove_object_btn.setObjectName("primaryButton")
        button_layout.addWidget(self.clear_mask_btn)
        button_layout.addWidget(self.remove_object_btn)
        object_layout.addLayout(button_layout)
        
        object_group.setLayout(object_layout)
        left_layout.addWidget(object_group)
        
        # Edit controls
        edit_group = QGroupBox("✏️ Edit")
        edit_layout = QHBoxLayout()
        
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self.reset_image)
        self.reset_btn.setMinimumHeight(35)
        edit_layout.addWidget(self.reset_btn)
        
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo_operation)
        self.undo_btn.setMinimumHeight(35)
        edit_layout.addWidget(self.undo_btn)
        
        edit_group.setLayout(edit_layout)
        left_layout.addWidget(edit_group)
        
        # Status label (minimal)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("statusLabel")
        left_layout.addWidget(self.status_label)
        
        left_layout.addStretch()
        
        # Right panel (Image displays)
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(15)
        
        # Top row - Original and Energy/Seams visualization
        top_frame = QFrame()
        top_layout = QHBoxLayout(top_frame)
        top_layout.setSpacing(15)
        
        # Original image display with visualization toggle
        original_container = QWidget()
        original_container_layout = QVBoxLayout(original_container)
        original_container_layout.setContentsMargins(0, 0, 0, 0)
        original_container_layout.setSpacing(5)
        
        original_header = QHBoxLayout()
        original_title = QLabel("Input Image")
        original_title.setObjectName("sectionTitle")
        original_header.addWidget(original_title)
        self.input_dims_label = QLabel("")
        self.input_dims_label.setObjectName("dimsLabel")
        original_header.addWidget(self.input_dims_label)
        original_header.addStretch()
        self.input_vis_checkbox = QCheckBox("Energy + Seams")
        self.input_vis_checkbox.setObjectName("visCheckbox")
        self.input_vis_checkbox.stateChanged.connect(self.update_input_display)
        original_header.addWidget(self.input_vis_checkbox)
        original_container_layout.addLayout(original_header)
        
        self.original_label = QLabel("Load an image to begin")
        self.original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_label.setMinimumSize(350, 280)
        self.original_label.setObjectName("imageDisplay")
        self.original_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        original_container_layout.addWidget(self.original_label)
        
        top_layout.addWidget(original_container)
        
        # Output image display with visualization toggle
        output_container = QWidget()
        output_container_layout = QVBoxLayout(output_container)
        output_container_layout.setContentsMargins(0, 0, 0, 0)
        output_container_layout.setSpacing(5)
        
        output_header = QHBoxLayout()
        self.output_title = QLabel("Output Image")
        self.output_title.setObjectName("sectionTitle")
        output_header.addWidget(self.output_title)
        self.output_dims_label = QLabel("")
        self.output_dims_label.setObjectName("dimsLabel")
        output_header.addWidget(self.output_dims_label)
        output_header.addStretch()
        self.output_vis_checkbox = QCheckBox("Energy + Seams")
        self.output_vis_checkbox.setObjectName("visCheckbox")
        self.output_vis_checkbox.stateChanged.connect(self.update_output_display)
        output_header.addWidget(self.output_vis_checkbox)
        output_container_layout.addLayout(output_header)
        
        self.result_label = QLabel("Process an image to see results")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setMinimumSize(350, 280)
        self.result_label.setObjectName("imageDisplay")
        self.result_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        output_container_layout.addWidget(self.result_label)
        
        top_layout.addWidget(output_container)
        
        right_layout.addWidget(top_frame)
        
        # Bottom row - Canvas for object marking
        bottom_frame = QFrame()
        bottom_layout = QHBoxLayout(bottom_frame)
        bottom_layout.setSpacing(15)
        
        # Canvas for object marking
        canvas_container = QWidget()
        canvas_container_layout = QVBoxLayout(canvas_container)
        canvas_container_layout.setContentsMargins(0, 0, 0, 0)
        
        canvas_title = QLabel("Drawing Canvas - Draw to mark objects for removal (Red)")
        canvas_title.setObjectName("sectionTitle")
        canvas_container_layout.addWidget(canvas_title)
        
        self.canvas = CanvasWidget()
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setMinimumSize(700, 280)
        self.canvas.setObjectName("canvasDisplay")
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.setText("Load an image to draw")
        canvas_container_layout.addWidget(self.canvas)
        
        bottom_layout.addWidget(canvas_container)
        
        right_layout.addWidget(bottom_frame)
        
        # Add widgets to splitter
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([350, 1050])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(splitter)
        
        # Menu bar
        self.create_menu_bar()
        
        # Set initial states
        self.update_buttons_state(False)
    
    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #e0e0e0;
                font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
                font-size: 13px;
            }
            #titleLabel {
                font-size: 22px;
                font-weight: bold;
                color: #ffffff;
                padding: 10px 0;
                margin-bottom: 5px;
            }
            #sectionTitle {
                font-size: 13px;
                font-weight: 600;
                color: #9e9e9e;
                padding: 5px 0;
            }
            #dimsLabel {
                font-size: 11px;
                color: #7cb342;
                font-weight: 500;
                padding: 3px 8px;
                margin-left: 8px;
            }
            #instructionLabel {
                color: #9e9e9e;
                font-size: 11px;
                font-style: italic;
            }
            #statusLabel {
                color: #4caf50;
                font-weight: 500;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 13px;
                border: 1px solid #424242;
                border-radius: 6px;
                margin-top: 12px;
                padding: 15px 12px 12px 12px;
                background-color: #2d2d2d;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px;
                color: #e0e0e0;
            }
            QPushButton {
                background-color: #3c3c3c;
                border: 1px solid #4a4a4a;
                border-radius: 4px;
                padding: 8px 16px;
                color: #e0e0e0;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #4a4a4a;
                border-color: #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #5a5a5a;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
                border-color: #3a3a3a;
                color: #666666;
            }
            #primaryButton {
                background-color: #4caf50;
                color: #ffffff;
                font-weight: bold;
                border: none;
            }
            #primaryButton:hover {
                background-color: #5cbf60;
            }
            #primaryButton:pressed {
                background-color: #3d9140;
            }
            #primaryButton:disabled {
                background-color: #3c3c3c;
                color: #666666;
            }
            QSpinBox {
                background-color: #3c3c3c;
                border: 1px solid #4a4a4a;
                border-radius: 4px;
                padding: 5px 10px;
                color: #e0e0e0;
            }
            QSpinBox:focus {
                border-color: #6a6a6a;
            }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: #4a4a4a;
                border: none;
                width: 20px;
            }
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {
                background-color: #5a5a5a;
            }
            QSlider::groove:horizontal {
                background: #4a4a4a;
                height: 4px;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #e0e0e0;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::handle:horizontal:hover {
                background: #ffffff;
            }
            QSlider::sub-page:horizontal {
                background: #4caf50;
                border-radius: 2px;
            }
            #imageDisplay, #canvasDisplay {
                background-color: #121212;
                border: 1px solid #3a3a3a;
                border-radius: 6px;
                padding: 5px;
            }
            #canvasDisplay {
                border: 2px dashed #4a4a4a;
            }
            #canvasDisplay:hover {
                border-color: #6a6a6a;
            }
            QMenuBar {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border-bottom: 1px solid #3a3a3a;
                padding: 4px;
            }
            QMenuBar::item {
                padding: 6px 12px;
                border-radius: 4px;
            }
            QMenuBar::item:selected {
                background-color: #3c3c3c;
            }
            QMenu {
                background-color: #2d2d2d;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
                padding: 4px;
            }
            QMenu::item {
                padding: 8px 24px;
                border-radius: 3px;
            }
            QMenu::item:selected {
                background-color: #4a4a4a;
            }
            QMenu::separator {
                height: 1px;
                background-color: #3a3a3a;
                margin: 4px 8px;
            }
            QProgressDialog {
                background-color: #1e1e1e;
            }
            QProgressBar {
                background-color: #3c3c3c;
                border: none;
                border-radius: 3px;
                height: 6px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #4caf50;
                border-radius: 3px;
            }
            QSplitter::handle {
                background-color: #3a3a3a;
                width: 1px;
            }
            QLabel {
                background-color: transparent;
            }
            QScrollBar:vertical {
                background-color: #1e1e1e;
                width: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background-color: #4a4a4a;
                border-radius: 6px;
                min-height: 30px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #5a5a5a;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
            #visCheckbox {
                color: #9e9e9e;
                font-size: 11px;
            }
            #visCheckbox::indicator {
                width: 14px;
                height: 14px;
                border-radius: 3px;
                border: 1px solid #4a4a4a;
                background-color: #3c3c3c;
            }
            #visCheckbox::indicator:checked {
                background-color: #4caf50;
                border-color: #4caf50;
            }
            #visCheckbox::indicator:hover {
                border-color: #6a6a6a;
            }
        """)
    
    def create_menu_bar(self):
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        open_action = QAction("Open Image", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)
        
        save_action = QAction("Save Result", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_result)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("Edit")
        
        reset_action = QAction("Reset", self)
        reset_action.setShortcut("Ctrl+R")
        reset_action.triggered.connect(self.reset_image)
        edit_menu.addAction(reset_action)
        
        undo_action = QAction("Undo", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self.undo_operation)
        edit_menu.addAction(undo_action)
        
        clear_action = QAction("Clear Mask", self)
        clear_action.setShortcut("Ctrl+D")
        clear_action.triggered.connect(self.clear_mask)
        edit_menu.addAction(clear_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = QAction("About Seam Carving", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def show_about(self):
        QMessageBox.about(self, "About Seam Carving",
            "<h3>Seam Carving</h3>"
            "<p>A content-aware image resizing tool using the seam carving algorithm.</p>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>Content-aware width/height reduction</li>"
            "<li>Object removal by marking</li>"
            "<li>Energy map visualization</li>"
            "<li>Seam path visualization</li>"
            "</ul>"
            "<p><b>Algorithm:</b> Dynamic programming to find minimum energy seams</p>"
            "<p>First Semester Project - Computer Vision</p>"
        )
    
    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", 
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;All Files (*)"
        )
        
        if file_path:
            try:
                # Read image using OpenCV
                image = cv2.imread(file_path)
                if image is None:
                    QMessageBox.critical(self, "Error", "Could not open image file.")
                    return
                
                # Convert BGR to RGB for display
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                self.original_image = image_rgb
                self.processed_image = image_rgb.copy()
                self.history = [image_rgb.copy()]
                
                # Update displays
                self.update_image_display(self.original_label, self.original_image)
                self.update_image_display(self.result_label, self.processed_image)
                
                # Update canvas
                self.canvas.set_image(self.original_image)
                self.canvas.set_mode('remove')  # Always use remove mode
                
                # Update spin boxes with current dimensions
                self.width_spin.setValue(self.original_image.shape[1])
                self.height_spin.setValue(self.original_image.shape[0])
                
                # Update dimension labels
                h, w = self.original_image.shape[:2]
                self.input_dims_label.setText(f"({w} × {h})")
                self.output_dims_label.setText(f"({w} × {h})")
                
                filename = file_path.split('/')[-1]
                self.status_label.setText(f"Loaded: {filename}")
                
                # Reset checkboxes and update displays
                self.input_vis_checkbox.setChecked(False)
                self.output_vis_checkbox.setChecked(False)
                
                # Enable buttons
                self.update_buttons_state(True)
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error loading image: {str(e)}")
    
    def update_image_display(self, label, image):
        if image is None:
            return
        
        height, width = image.shape[:2]
        channels = 3 if len(image.shape) == 3 else 1
        
        if channels == 3:
            bytes_per_line = 3 * width
            q_img = QImage(image.tobytes(), width, height, bytes_per_line, QImage.Format.Format_RGB888)
        else:
            bytes_per_line = width
            q_img = QImage(image.tobytes(), width, height, bytes_per_line, QImage.Format.Format_Grayscale8)
        
        # Scale image to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            label.size(), 
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        label.setPixmap(scaled_pixmap)
    
    def resize_width(self):
        if self.original_image is None:
            return
        
        new_width = self.width_spin.value()
        current_width = self.processed_image.shape[1] if self.processed_image is not None else self.original_image.shape[1]
        
        if new_width == current_width:
            return
        
        # Check if protected areas might be cut (only for reduction)
        if new_width < current_width and self.canvas.protection_mask is not None:
            if np.any(self.canvas.protection_mask > 0):
                # Estimate if protected areas might be affected
                protected_cols = np.any(self.canvas.protection_mask > 0, axis=0)
                protected_width = np.sum(protected_cols)
                reduction = current_width - new_width
                
                if reduction > current_width * 0.5:  # More than 50% reduction
                    reply = QMessageBox.warning(
                        self, "Warning",
                        f"Large reduction ({reduction} pixels) may affect protected areas.\n"
                        f"Protected area spans {protected_width} columns.\n"
                        "Continue anyway?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                    )
                    if reply == QMessageBox.StandardButton.No:
                        return
        
        protection_mask = self.canvas.protection_mask if self.canvas.protection_mask is not None and np.any(self.canvas.protection_mask > 0) else None
        self.start_operation('resize_width', new_width=new_width, protection_mask=protection_mask)
    
    def resize_height(self):
        if self.original_image is None:
            return
        
        new_height = self.height_spin.value()
        current_height = self.processed_image.shape[0] if self.processed_image is not None else self.original_image.shape[0]
        
        if new_height == current_height:
            return
        
        # Check if protected areas might be cut (only for reduction)
        if new_height < current_height and self.canvas.protection_mask is not None:
            if np.any(self.canvas.protection_mask > 0):
                # Estimate if protected areas might be affected
                protected_rows = np.any(self.canvas.protection_mask > 0, axis=1)
                protected_height = np.sum(protected_rows)
                reduction = current_height - new_height
                
                if reduction > current_height * 0.5:  # More than 50% reduction
                    reply = QMessageBox.warning(
                        self, "Warning",
                        f"Large reduction ({reduction} pixels) may affect protected areas.\n"
                        f"Protected area spans {protected_height} rows.\n"
                        "Continue anyway?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                    )
                    if reply == QMessageBox.StandardButton.No:
                        return
        
        protection_mask = self.canvas.protection_mask if self.canvas.protection_mask is not None and np.any(self.canvas.protection_mask > 0) else None
        self.start_operation('resize_height', new_height=new_height, protection_mask=protection_mask)
    
    def remove_object(self):
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please load an image first.")
            return
        
        if self.canvas.mask is None or not np.any(self.canvas.mask > 0):
            QMessageBox.warning(self, "Warning", 
                "Please draw on the canvas to mark the object you want to remove.")
            return
        
        self.start_operation('remove_object', mask=self.canvas.mask.copy())
    
    def start_operation(self, operation, **kwargs):
        """Start a seam carving operation with progress dialog"""
        
        # Save current state for undo
        if self.processed_image is not None:
            self.history.append(self.processed_image.copy())
            if len(self.history) > 10:  # Limit history
                self.history.pop(0)
        
        # Use processed image as source if available
        source_image = self.processed_image if self.processed_image is not None else self.original_image
        
        # Create progress dialog
        self.progress_dialog = QProgressDialog(
            f"Processing ({operation.replace('_', ' ')})...", 
            "Cancel", 0, 100, self
        )
        self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress_dialog.setMinimumDuration(0)
        self.progress_dialog.setValue(0)
        
        # Create and start worker thread
        self.worker_thread = WorkerThread(source_image, operation, **kwargs)
        self.worker_thread.progress.connect(self.on_progress)
        self.worker_thread.finished.connect(self.on_operation_finished)
        self.worker_thread.error.connect(self.on_worker_error)
        self.progress_dialog.canceled.connect(self.cancel_operation)
        self.worker_thread.start()
        
        self.update_buttons_state(False)
        self.status_label.setText(f"Processing: {operation.replace('_', ' ')}...")
    
    def on_progress(self, value):
        if self.progress_dialog:
            self.progress_dialog.setValue(value)
    
    def cancel_operation(self):
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.cancel()
            self.worker_thread.wait()
            self.status_label.setText("Operation cancelled.")
            self.update_buttons_state(True)
    
    def on_operation_finished(self, result_image, frames=None):
        self.processed_image = result_image
        
        # Update output display (respects checkbox state)
        self.update_output_display()
        
        # Update dimensions label
        h, w = result_image.shape[:2]
        self.output_dims_label.setText(f"({w} × {h})")
        self.status_label.setText("✓ Completed!")
        
        if self.progress_dialog:
            self.progress_dialog.setValue(100)
            self.progress_dialog.close()
        
        self.update_buttons_state(True)
        
        # Update spin boxes with new dimensions
        self.width_spin.setValue(w)
        self.height_spin.setValue(h)
    
    def on_worker_error(self, error_msg):
        if self.progress_dialog:
            self.progress_dialog.close()
        
        QMessageBox.critical(self, "Error", f"Processing error: {error_msg}")
        self.status_label.setText(f"Error: {error_msg}")
        self.update_buttons_state(True)
    
    def update_input_display(self):
        """Update input image display based on checkbox state"""
        if self.original_image is None:
            return
        
        if self.input_vis_checkbox.isChecked():
            # Show energy + seams visualization
            combined_vis = SeamCarving.get_combined_visualization(self.original_image, num_seams=6)
            self.update_image_display(self.original_label, combined_vis)
        else:
            # Show original image
            self.update_image_display(self.original_label, self.original_image)
    
    def update_output_display(self):
        """Update output image display based on checkbox state"""
        if self.processed_image is None:
            return
        
        if self.output_vis_checkbox.isChecked():
            # Show energy + seams visualization for output
            combined_vis = SeamCarving.get_combined_visualization(self.processed_image, num_seams=6)
            self.update_image_display(self.result_label, combined_vis)
            h, w = self.processed_image.shape[:2]
            self.output_title.setText(f"Output Image ({w} × {h}) - Energy + Seams")
        else:
            # Show processed image
            self.update_image_display(self.result_label, self.processed_image)
            h, w = self.processed_image.shape[:2]
            self.output_title.setText(f"Output Image ({w} × {h})")
    
    def update_brush_size(self):
        size = self.brush_slider.value()
        self.canvas.set_brush_size(size)
        self.brush_label.setText(f"{size}px")
    
    def clear_mask(self):
        self.canvas.clear_mask()
        self.status_label.setText("Mask cleared.")
    
    def clear_all_masks(self):
        self.canvas.clear_all_masks()
        self.status_label.setText("All masks cleared.")
    
    def save_result(self):
        if self.processed_image is None:
            QMessageBox.warning(self, "Warning", "No result to save.")
            return
        
        file_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Image", "seam_carved_result.png",
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;BMP Image (*.bmp);;All Files (*)"
        )
        
        if file_path:
            try:
                # Convert RGB to BGR for OpenCV save
                result_bgr = cv2.cvtColor(self.processed_image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(file_path, result_bgr)
                self.status_label.setText(f"✓ Saved: {file_path.split('/')[-1]}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error saving image: {str(e)}")
    
    def reset_image(self):
        if self.original_image is not None:
            self.processed_image = self.original_image.copy()
            self.update_image_display(self.result_label, self.processed_image)
            self.canvas.clear_mask()
            self.history = [self.original_image.copy()]
            
            h, w = self.original_image.shape[:2]
            self.output_dims_label.setText(f"({w} × {h})")
            self.width_spin.setValue(w)
            self.height_spin.setValue(h)
            self.status_label.setText("Reset")
    
    def undo_operation(self):
        if len(self.history) > 1:
            self.history.pop()  # Remove current state
            self.processed_image = self.history[-1].copy()
            self.update_image_display(self.result_label, self.processed_image)
            
            h, w = self.processed_image.shape[:2]
            self.output_dims_label.setText(f"({w} × {h})")
            self.width_spin.setValue(w)
            self.height_spin.setValue(h)
            self.status_label.setText("Undo")
        else:
            self.reset_image()
    
    def update_buttons_state(self, enabled):
        self.resize_width_btn.setEnabled(enabled)
        self.resize_height_btn.setEnabled(enabled)
        self.remove_object_btn.setEnabled(enabled)
        self.clear_mask_btn.setEnabled(enabled)
        self.brush_slider.setEnabled(enabled)
        self.width_spin.setEnabled(enabled)
        self.height_spin.setEnabled(enabled)
        self.save_btn.setEnabled(enabled and self.processed_image is not None)
        self.reset_btn.setEnabled(enabled and self.original_image is not None)
        self.undo_btn.setEnabled(enabled and len(self.history) > 1)
        self.input_vis_checkbox.setEnabled(enabled and self.original_image is not None)
        self.output_vis_checkbox.setEnabled(enabled and self.processed_image is not None)
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Update image displays when window is resized
        if self.original_image is not None:
            self.update_input_display()
        if self.processed_image is not None:
            self.update_output_display()

