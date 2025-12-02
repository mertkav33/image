import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import cv2

from object_counter import count_opencv
from yolo_counter import count_yolo


# ------------------- PENCERE -------------------

window = tk.Tk()
window.title("Automatic Object Counter")
window.geometry("1200x650")

panel_original = None
panel_result = None
label_count = None

# Engine: "opencv" / "yolo"
engine_var = tk.StringVar(value="opencv")
# Mode:
mode_var = tk.StringVar(value="general")
# min_area slider
min_area_var = tk.IntVar(value=100)



# ---------------------------------------------------------
# 🔥 GÜNCEL TÜM OpenCV MODLARI (object_counter ile uyumlu)
# ---------------------------------------------------------

OPENCV_MODES = [
    "general",
    "simple",
    "books_edges",
    "kitap",
    "circle",
    "yuvarlak",
    "para",
    "coin",
    "triangle",
    "ucgen",
    "rectangle",
    "dikdortgen",
    "color_red",
    "color_yellow"
]

# YOLO modları
YOLO_MODES = ["books", "all", "person", "vehicle", "animal"]


# ------------------- FONKSİYONLAR -------------------

def on_engine_change(event=None):
    """Engine (opencv / yolo) değişince mod listesini güncelle."""
    engine = engine_var.get()

    if engine == "opencv":
        mode_combo["values"] = OPENCV_MODES
        mode_var.set(OPENCV_MODES[0])
        min_area_scale.config(state="normal")  # OpenCV için aktif

    else:
        mode_combo["values"] = YOLO_MODES
        mode_var.set(YOLO_MODES[0])
        min_area_scale.config(state="disabled")  # YOLO için gereksiz


def select_image():
    global panel_original, panel_result, label_count

    path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
    )
    if not path:
        return

    engine = engine_var.get()
    mode = mode_var.get()
    min_area = min_area_var.get()

    # ---------- SAYIM ----------
    if engine == "opencv":
        count, output_img = count_opencv(path, mode=mode, min_area=min_area)
    else:
        count, output_img = count_yolo(path, mode=mode)

    if output_img is None:
        return

    # --------- ORİJİNAL ---------
    original_pil = Image.open(path).resize((550, 400))
    original_tk = ImageTk.PhotoImage(original_pil)

    if panel_original is None:
        panel_original = tk.Label(window, image=original_tk)
        panel_original.grid(row=0, column=0, padx=10, pady=10)
    else:
        panel_original.configure(image=original_tk)
    panel_original.image = original_tk

    # --------- SONUÇ GÖRSELİ ---------
    output_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
    output_pil = Image.fromarray(output_rgb).resize((550, 400))
    output_tk = ImageTk.PhotoImage(output_pil)

    if panel_result is None:
        panel_result = tk.Label(window, image=output_tk)
        panel_result.grid(row=0, column=1, padx=10, pady=10)
    else:
        panel_result.configure(image=output_tk)
    panel_result.image = output_tk

    # --------- BİLGİ YAZISI ---------
    text = f"Engine: {engine} | Mode: {mode} | min_area: {min_area} | Object Count: {count}"

    if label_count is None:
        label_count = tk.Label(window, text=text, font=("Arial", 16))
        label_count.grid(row=1, column=0, columnspan=2, pady=10)
    else:
        label_count.configure(text=text)


# ------------------- KONTROLLER -------------------

control_frame = tk.Frame(window)
control_frame.grid(row=2, column=0, columnspan=2, pady=15)

# Engine seçimi
tk.Label(control_frame, text="Engine:", font=("Arial", 12)).grid(row=0, column=0, padx=5)
engine_combo = ttk.Combobox(
    control_frame,
    textvariable=engine_var,
    values=["opencv", "yolo"],
    state="readonly",
    width=10
)
engine_combo.grid(row=0, column=1, padx=5)
engine_combo.bind("<<ComboboxSelected>>", on_engine_change)

# Mode seçimi
tk.Label(control_frame, text="Mode:", font=("Arial", 12)).grid(row=0, column=2, padx=5)
mode_combo = ttk.Combobox(
    control_frame,
    textvariable=mode_var,
    values=OPENCV_MODES,
    state="readonly",
    width=15
)
mode_combo.grid(row=0, column=3, padx=5)

# min_area slider
tk.Label(control_frame, text="min_area:", font=("Arial", 12)).grid(row=0, column=4, padx=5)
min_area_scale = tk.Scale(
    control_frame,
    from_=50,
    to=10000,
    orient=tk.HORIZONTAL,
    variable=min_area_var,
    length=250
)
min_area_scale.grid(row=0, column=5, padx=5)

# Resim seç butonu
btn = tk.Button(control_frame, text="Select Image", width=20, command=select_image)
btn.grid(row=0, column=6, padx=10)

# Başlangıçta engine modlarını ayarla
on_engine_change()

window.mainloop()
