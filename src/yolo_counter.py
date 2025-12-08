import os
import csv
import time
from datetime import datetime

import numpy as np
import cv2
import torch
from ultralytics import YOLO

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ---------------------------------------------------------
# AYARLAR VE SABİTLER
# ---------------------------------------------------------
MODEL_PATH = "yolov8s.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Renkler (BGR)
COLOR_TEXT = (0, 255, 255)
COLOR_BOX = (0, 255, 0)
COLOR_CONTOUR = (0, 0, 255)
COLOR_HUD_BG = (30, 30, 30)

# ---------------------------------------------------------
# MODEL YÜKLEME
# ---------------------------------------------------------
print(f"YOLO Modeli yükleniyor ({DEVICE})...")
try:
    model = YOLO(MODEL_PATH)
    model.to(DEVICE)
    print("Model başarıyla yüklendi.")
except Exception as e:
    print(f"Model yüklenirken hata oluştu: {e}")
    print("İnternet bağlantınızı ve model yolunu kontrol edin.")
    exit()

# ---------------------------------------------------------
# SINIF TANIMLARI
# ---------------------------------------------------------
CLASSES = {
    "person": [0],
    "vehicle": [2, 3, 5, 7],  # car, motorbike, bus, truck
    "animal": [14, 15, 16, 17, 18, 19],
    "books": [73],
    "coins": None,
    "all": None,
}

# ---------------------------------------------------------
# 1. LOG
# ---------------------------------------------------------
def log_result(csv_path, image_name, method, mode, count, extra=None):
    file_exists = os.path.isfile(csv_path)
    try:
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not file_exists:
                w.writerow(["Tarih", "Dosya", "Yontem", "Mod", "Sayi", "Ekstra Bilgi"])
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            w.writerow([ts, image_name, method, mode, count, extra])
    except Exception as e:
        print(f"[HATA] Log yazılamadı: {e}")

# ---------------------------------------------------------
# 2. YOLO SAYIM
# ---------------------------------------------------------
def count_yolo(image_path, mode="books", conf=0.25, iou=0.45,
               min_area_ratio=0.0002, draw=True):
    img = cv2.imread(image_path)
    if img is None:
        return 0, None

    h, w = img.shape[:2]
    img_area = h * w

    current_conf = 0.15 if mode == "all" else conf

    res = model.predict(
        img,
        imgsz=1280,
        conf=current_conf,
        iou=iou,
        agnostic_nms=True,
        verbose=False,
        device=DEVICE
    )[0]

    allowed_ids = CLASSES.get(mode, None)
    count = 0

    if res.boxes is None:
        return 0, img

    names = model.names

    for box, cls_id_t, conf_score in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
        cls_id = int(cls_id_t)

        if allowed_ids is not None and cls_id not in allowed_ids:
            continue

        x1, y1, x2, y2 = map(int, box)
        box_area = (x2 - x1) * (y2 - y1)
        if box_area < min_area_ratio * img_area:
            continue

        if draw:
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_BOX, 2)
            label = f"{names.get(cls_id, str(cls_id))} {conf_score:.2f}"
            (tw, th), _ = cv2.getTextSize(label,
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - 20), (x1 + tw, y1),
                          COLOR_BOX, -1)
            cv2.putText(img, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 1, cv2.LINE_AA)

        count += 1

    return count, img if draw else None

# ---------------------------------------------------------
# 3. GELİŞMİŞ OPENCV
# ---------------------------------------------------------

# ---- COINS ----
def _cluster_circles(circles, factor=0.9):
    """
    Aynı paraya ait birden fazla daireyi tek saymak için basit cluster.

    factor:
      - 0.9 gibi yüksek bir değer → merkezler, yarıçapın %90'ından yakınsa
        aynı coin kabul edilir (yani agresif bir birleştirme).
    """
    if circles is None or len(circles[0]) == 0:
        return []

    pts = circles[0].astype(np.float32)  # Nx3 (x, y, r)
    used = np.zeros(len(pts), dtype=bool)
    clusters = []

    for i, (x, y, r) in enumerate(pts):
        if used[i]:
            continue

        cluster = [i]
        used[i] = True

        for j in range(i + 1, len(pts)):
            if used[j]:
                continue

            x2, y2, r2 = pts[j]
            d = np.hypot(x - x2, y - y2)

            # Merkez mesafesi, küçük yarıçapın factor * r'inden küçükse aynı coin
            if d < min(r, r2) * factor:
                used[j] = True
                cluster.append(j)

        clusters.append(cluster)

    return clusters



def count_coins_hough(image, draw=True):
    """Bozuk para sayımı: Hough Circle + agressive cluster."""
    vis = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Kontrastı artır (coins için iyi olur)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # Gürültü azaltma
    blur = cv2.GaussianBlur(gray_eq, (7, 7), 0)

    H, W = gray.shape[:2]
    min_dim = min(H, W)

    # Boyuta göre radius aralığı (resim farklı çözünürlükte olursa da çalışsın)
    minRadius = int(min_dim * 0.06)   # yaklaşık %6
    maxRadius = int(min_dim * 0.14)   # yaklaşık %14

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.1,
        minDist=int(min_dim * 0.22),   # coinler arası min mesafe (satırda sıkışık değilse)
        param1=120,                    # Canny high threshold
        param2=45,                     # tespit eşiği → daha yüksek = daha az daire
        minRadius=minRadius,
        maxRadius=maxRadius
    )

    if circles is None:
        return 0, vis

    circles = np.uint16(np.around(circles))

    # Aynı paraya ait daireleri birleştir
    clusters = _cluster_circles(circles, factor=0.9)
    count = len(clusters)

    if draw:
        idx = 1
        for cluster in clusters:
            # cluster içindeki dairelerin ortalamasını al
            xs = []
            ys = []
            rs = []
            for i in cluster:
                x, y, r = circles[0][i]
                xs.append(x)
                ys.append(y)
                rs.append(r)
            cx = int(np.mean(xs))
            cy = int(np.mean(ys))
            cr = int(np.mean(rs))

            cv2.circle(vis, (cx, cy), cr, (0, 0, 255), 2)
            cv2.circle(vis, (cx, cy), 2, (0, 255, 255), 3)
            cv2.putText(
                vis, str(idx),
                (cx - 10, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 0), 2
            )
            idx += 1

    return count, vis

# ---- BOOKS ----
def count_books_watershed(image, min_area_ratio=0.0005, draw=True):
    vis = image.copy()
    H, W = image.shape[:2]
    min_area = (H * W) * min_area_ratio

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # kitaplar genelde açık zeminde: inverse Otsu iyi işliyor
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

    # biraz daha düşük threshold (0.5 -> 0.4 civarı)
    _, sure_fg = cv2.threshold(
        dist_transform, 0.4 * dist_transform.max(), 255, 0
    )

    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(image, markers)

    count = 0
    unique_markers = np.unique(markers)

    for m in unique_markers:
        if m <= 1:
            continue

        mask = np.zeros_like(gray, dtype=np.uint8)
        mask[markers == m] = 255

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        # en büyük konturu al
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(c)
        count += 1
        if draw:
            cv2.rectangle(vis, (x, y), (x + w, y + h), COLOR_CONTOUR, 2)
            cv2.putText(vis, str(count), (x, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1)

    vis[markers == -1] = [0, 255, 0]
    return count, vis

# ---- GENEL / VEHICLE ----
def count_general_contours(image, mode="vehicle",
                           min_area_ratio=0.0005, draw=True):
    """Araçlar ve basit nesneler için kontur tabanlı sayaç."""
    vis = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    H, W = image.shape[:2]
    min_area = (H * W) * min_area_ratio

    if mode == "vehicle":
        # PARK ALANI → üstteki duvar kısmını keselim (sadece alt 60% ile çalış)
        roi_top = int(H * 0.35)
        roi_bottom = H
        blur_roi = blur[roi_top:roi_bottom, :]

        # Kenar + hafif dilate + küçük kernel ile close
        edges = cv2.Canny(blur_roi, 80, 180)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)
        processed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(
            processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        count = 0
        car_heights = []  # tipik araç yüksekliğini bulmak için

        # Önce kaba bir filtre ile olası araç konturlarını topla
        candidates = []
        for c in contours:
            c = c + np.array([[[0, roi_top]]])  # ROI offset ekle
            area = cv2.contourArea(c)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(c)

            # Tüm şeridi kaplayan dev blob'u at
            if w > 0.9 * W and h > 0.3 * H:
                continue

            aspect = w / float(h)
            if aspect < 0.6 or aspect > 3.5:
                continue

            candidates.append((c, (x, y, w, h)))
            car_heights.append(h)

        if len(candidates) == 0:
            return 0, vis

        # Tipik araç yüksekliği (medyan) – aşırı küçük/büyükleri eleyelim
        car_heights = np.array(car_heights)
        median_h = np.median(car_heights)

        for c, (x, y, w, h) in candidates:
            # yüksekliği, medyanın yarısından küçükse ya da 1.7 katından büyükse at
            if h < 0.5 * median_h or h > 1.7 * median_h:
                continue

            count += 1
            if draw:
                cv2.rectangle(vis, (x, y), (x + w, y + h), COLOR_CONTOUR, 2)
                cv2.putText(
                    vis, str(count),
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    COLOR_CONTOUR, 2
                )

        return count, vis

    # ------------------ DİĞER MODLAR (all, animal, vs.) ------------------
    else:
        _, thresh = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        if cv2.countNonZero(thresh) > (H * W / 2):
            thresh = cv2.bitwise_not(thresh)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        processed = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,
                                     kernel, iterations=1)

        contours, _ = cv2.findContours(
            processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        count = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(c)

            if w > 0.95 * W or h > 0.95 * H:
                continue

            aspect = w / float(h)
            if aspect < 0.15 or aspect > 6.0:
                continue

            count += 1
            if draw:
                cv2.rectangle(vis, (x, y), (x + w, y + h),
                              COLOR_CONTOUR, 2)
                cv2.putText(vis, str(count), (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            COLOR_CONTOUR, 1)

        return count, vis


def smart_opencv_counter(image, mode="books", min_area_ratio=0.0005):
    if image is None:
        return 0, None

    if mode == "coins":
        return count_coins_hough(image, draw=True)
    elif mode == "books":
        return count_books_watershed(image,
                                     min_area_ratio=min_area_ratio,
                                     draw=True)
    else:
        return count_general_contours(image, mode=mode,
                                      min_area_ratio=min_area_ratio,
                                      draw=True)

# ---------------------------------------------------------
# 4. GUI
# ---------------------------------------------------------
def auto_tune_params(image_path, base_conf=0.10):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0.25, 0.0005

        res = model.predict(img, imgsz=640, conf=base_conf,
                            verbose=False, device=DEVICE)[0]
        confs = res.boxes.conf.cpu().numpy()
        if len(confs) > 0:
            avg_conf = np.mean(confs)
            return max(0.15, min(avg_conf * 0.9, 0.6)), 0.0005
    except Exception:
        pass
    return 0.25, 0.0005


def create_pdf_report(image, yolo_count, cv_count, mode, filename):
    try:
        c = canvas.Canvas(filename, pagesize=A4)
        w, h = A4

        c.setFont("Helvetica-Bold", 20)
        c.drawString(50, h - 50, "Object Counting Analysis Report")

        c.setFont("Helvetica", 12)
        c.drawString(50, h - 90, f"Analysis Mode: {mode.upper()}")
        c.drawString(50, h - 110,
                     f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, h - 150, f"YOLO (AI) Count: {yolo_count}")
        c.drawString(50, h - 170, f"OpenCV (Classic) Count: {cv_count}")

        c.setFont("Helvetica-Oblique", 10)
        c.drawString(50, h - 200, "Detailed visualization image below:")

        tmp = "temp_pdf_vis.jpg"
        cv2.imwrite(tmp, image)

        ih, iw = image.shape[:2]
        ratio = min((w - 100) / iw, (h - 250) / ih)
        c.drawImage(tmp, 50, h - 220 - (ih * ratio),
                    width=iw * ratio, height=ih * ratio)
        c.save()

        if os.path.exists(tmp):
            os.remove(tmp)

        return True
    except Exception as e:
        print(f"PDF Hatası: {e}")
        return False


def gui_compare(image_path, initial_mode="books"):
    window_name = "Smart Object Counter v2.0"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # resmi bir kere oku
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        print("Resim okunamadı.")
        return

    zoom_start, zoom_end = None, None
    zoom_dragging = False

    def on_mouse(event, x, y, flags, param):
        nonlocal zoom_start, zoom_end, zoom_dragging
        if event == cv2.EVENT_LBUTTONDOWN:
            zoom_start = (x, y)
            zoom_dragging = True
        elif event == cv2.EVENT_MOUSEMOVE and zoom_dragging:
            zoom_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            zoom_end = (x, y)
            zoom_dragging = False

    cv2.setMouseCallback(window_name, on_mouse)

    auto_conf, auto_area = auto_tune_params(image_path)

    cv2.createTrackbar("AI Conf %", window_name,
                       int(auto_conf * 100), 100, lambda x: None)
    cv2.createTrackbar("Min Area", window_name, 50, 500,
                       lambda x: None)  # 50 => 0.0005

    current_mode = initial_mode
    csv_file = "sayim_sonuclari.csv"

    while True:
        t_start = time.time()

        c_val = cv2.getTrackbarPos("AI Conf %", window_name)
        a_val = cv2.getTrackbarPos("Min Area", window_name)

        conf_thr = max(0.01, c_val / 100.0)
        min_area_ratio = max(0.0001, a_val / 100000.0)

        y_count, y_img = count_yolo(image_path, mode=current_mode,
                                    conf=conf_thr,
                                    min_area_ratio=min_area_ratio)

        o_count, o_img = smart_opencv_counter(orig_img.copy(),
                                              mode=current_mode,
                                              min_area_ratio=min_area_ratio)

        if y_img is None or o_img is None:
            print("Görüntü işleme hatası.")
            break

        h_target = 600
        sy = h_target / y_img.shape[0]
        so = h_target / o_img.shape[0]

        y_res = cv2.resize(y_img, (int(y_img.shape[1] * sy), h_target))
        o_res = cv2.resize(o_img, (int(o_img.shape[1] * so), h_target))

        combined = cv2.hconcat([y_res, o_res])

        # HUD
        cv2.rectangle(combined, (0, 0),
                      (combined.shape[1], 80), COLOR_HUD_BG, -1)

        cv2.putText(combined, "YOLO (AI)", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        cv2.putText(combined, f"Count: {y_count}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        mid_x = combined.shape[1] // 2
        cv2.putText(combined, "OPENCV (Algorithmic)", (mid_x + 20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        cv2.putText(combined, f"Count: {o_count}", (mid_x + 20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

        cv2.putText(combined, f"MODE: {current_mode.upper()}",
                    (mid_x - 100, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.rectangle(combined,
                      (0, combined.shape[0] - 40),
                      (combined.shape[1], combined.shape[0]),
                      COLOR_HUD_BG, -1)
        help_txt = ("Keys: [1]Books [2]Coins [3]Vehicle [4]All | "
                    "[S]ave(Log+Img) [P]DF Report [ESC]Exit")
        cv2.putText(combined, help_txt,
                    (10, combined.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)

        if zoom_dragging and zoom_start and zoom_end:
            cv2.rectangle(combined, zoom_start, zoom_end,
                          (0, 165, 255), 2)

        fps = 1.0 / (time.time() - t_start)
        cv2.putText(combined, f"FPS: {fps:.1f}",
                    (combined.shape[1] - 100, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (100, 100, 100), 1)

        cv2.imshow(window_name, combined)

        # zoom
        if not zoom_dragging and zoom_start and zoom_end:
            x1, y1 = zoom_start
            x2, y2 = zoom_end
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])
            if x2 - x1 > 10 and y2 - y1 > 10:
                roi = combined[y1:y2, x1:x2]
                if roi.size > 0:
                    zv = cv2.resize(roi, None, fx=2, fy=2)
                    cv2.imshow("Zoom View", zv)
            zoom_start, zoom_end = None, None

        key = cv2.waitKey(10) & 0xFF
        if key == 27:
            break

        if key == ord('1'):
            current_mode = "books"
        if key == ord('2'):
            current_mode = "coins"
        if key == ord('3'):
            current_mode = "vehicle"
        if key == ord('4'):
            current_mode = "all"

        if key in (ord('s'), ord('S')):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"result_{current_mode}_{ts}.jpg"
            cv2.imwrite(fname, combined)
            log_result(csv_file, os.path.basename(image_path),
                       "YOLO", current_mode, y_count, f"Conf:{conf_thr}")
            log_result(csv_file, os.path.basename(image_path),
                       "OpenCV", current_mode, o_count,
                       f"Area:{min_area_ratio}")
            print(f"[BILGI] Görüntü kaydedildi: {fname}")
            print(f"[BILGI] Veriler loglandı: {csv_file}")

        if key in (ord('p'), ord('P')):
            pdf_name = f"Report_{current_mode}_{datetime.now().strftime('%H%M%S')}.pdf"
            if create_pdf_report(combined, y_count, o_count,
                                 current_mode, pdf_name):
                print(f"[BASARILI] PDF oluşturuldu: {pdf_name}")

    cv2.destroyAllWindows()

# ---------------------------------------------------------
# 5. TKINTER BAŞLANGIÇ
# ---------------------------------------------------------
def main_menu():
    root = tk.Tk()
    root.title("Smart Counter - Başlangıç")
    root.geometry("400x350")

    style = ttk.Style()
    style.configure("TButton", font=("Helvetica", 12), padding=10)
    style.configure("TLabel", font=("Helvetica", 11))

    selected_file = tk.StringVar()
    selected_mode = tk.StringVar(value="books")

    def select_file():
        path = filedialog.askopenfilename(
            title="Resim Seç",
            filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp")]
        )
        if path:
            selected_file.set(path)
            lbl_file.config(text=f"...{os.path.basename(path)}")

    def start_app():
        if not selected_file.get():
            messagebox.showwarning("Uyarı", "Lütfen bir resim seçiniz!")
            return
        root.destroy()
        gui_compare(selected_file.get(), selected_mode.get())

    ttk.Label(root, text="SMART OBJECT COUNTER",
              font=("Helvetica", 16, "bold")).pack(pady=20)

    frame_file = ttk.Frame(root)
    frame_file.pack(pady=10, fill="x", padx=20)
    ttk.Button(frame_file, text="Resim Seç",
               command=select_file).pack(side="left")
    lbl_file = ttk.Label(frame_file, text="Dosya seçilmedi")
    lbl_file.pack(side="left", padx=10)

    ttk.Label(root, text="Başlangıç Modu:").pack(pady=(20, 5))
    modes = ["books", "coins", "vehicle", "all"]
    combo = ttk.Combobox(root, textvariable=selected_mode,
                         values=modes, state="readonly",
                         font=("Helvetica", 11))
    combo.pack(pady=5)
    combo.current(0)

    ttk.Button(root, text="BAŞLAT",
               command=start_app).pack(pady=30, fill="x", padx=50)

    ttk.Label(root,
              text="Program içinde '1-4' tuşları ile mod değişebilir.",
              font=("Helvetica", 8)
              ).pack(side="bottom", pady=10)

    root.mainloop()


if __name__ == "__main__":
    main_menu()
