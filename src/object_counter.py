import cv2
import numpy as np
import os

# ---------------------------------------------------------
# 1) WATERSHED GENEL SAYIM (OPENCV - "general")
#    -> min_area hem oran (0–1) hem piksel olarak çalışır
# ---------------------------------------------------------
def _count_watershed(image, min_area=0.001, max_area=0.5,
                     min_ar=0.2, max_ar=5.0):
    """
    min_area, max_area: image alanına oran (0-1 arası) veya piksel
    min_ar, max_ar: bounding box en/boy oranı filtresi
    """
    orig = image.copy()
    h, w = orig.shape[:2]
    img_area = h * w

    # min_area oran mı piksel mi?
    if min_area < 1.0:
        min_area_px = img_area * min_area
    else:
        min_area_px = min_area

    if max_area <= 1.0:
        max_area_px = img_area * max_area
    else:
        max_area_px = max_area

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Watershed için genelde binary inverse daha iyi
    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # Arka plan
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Distance transform → foreground mask
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    # 0.25–0.5 arası denenebilir, burada 0.3 kullandık
    _, sure_fg = cv2.threshold(
        dist_transform, 0.3 * dist_transform.max(), 255, 0
    )

    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(orig, markers)

    output = orig.copy()
    valid_count = 0

    for label in np.unique(markers):
        # 1: arka plan, -1: sınır
        if label <= 1:
            continue

        mask = np.uint8(markers == label)
        cnts, _ = cv2.findContours(
            mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not cnts:
            continue

        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)

        # Alan filtresi
        if area < min_area_px or area > max_area_px:
            continue

        x, y, w_box, h_box = cv2.boundingRect(cnt)
        aspect = w_box / float(h_box + 1e-6)

        # Şekil filtresi (aşırı ince/uzun şeyleri ele)
        if aspect < min_ar or aspect > max_ar:
            continue

        cv2.rectangle(output, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        valid_count += 1

    cv2.putText(output, f"Count: {valid_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)

    return valid_count, output


# ---------------------------------------------------------
# 2) BASİT KONTUR SAYIMI ("simple")
# ---------------------------------------------------------
def _count_simple(image, min_area=0.001, max_area=0.5,
                  min_ar=0.2, max_ar=5.0):
    """
    min_area, max_area: image alanına oran (0-1 arası) veya piksel
    min_ar, max_ar: bounding box en/boy oranı
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Arka plan beyazsa tersine çevir
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)

    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = image.shape[:2]
    img_area = h * w

    if min_area < 1.0:
        min_area_px = img_area * min_area
    else:
        min_area_px = min_area

    if max_area <= 1.0:
        max_area_px = img_area * max_area
    else:
        max_area_px = max_area

    output = image.copy()
    count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px or area > max_area_px:
            continue

        x, y, w_box, h_box = cv2.boundingRect(cnt)
        aspect = w_box / float(h_box + 1e-6)

        if aspect < min_ar or aspect > max_ar:
            continue

        cv2.rectangle(output, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        count += 1

    cv2.putText(output, f"Count: {count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)

    return count, output


# ---------------------------------------------------------
# 3) KİTAP BENZERİ DİKDÖRTGENLER ("books_edges")
# ---------------------------------------------------------
def _count_books_edges(image, min_area=3000):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    output = image.copy()
    count = 0

    h, w = image.shape[:2]
    img_area = h * w

    # Oran desteği
    if min_area < 1.0:
        min_area_px = img_area * min_area
    else:
        min_area_px = min_area

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue

        x, y, w_box, h_box = cv2.boundingRect(cnt)
        aspect = w_box / float(h_box + 1e-6)

        # Çok aşırı ince / uzun olmayan dikdörtgenler
        if aspect < 0.3 or aspect > 10:
            continue

        cv2.rectangle(output, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        count += 1

    cv2.putText(output, f"Count: {count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)

    return count, output


# ---------------------------------------------------------
# 4) RENK TABANLI SAYIM (HSV) ("color_red", "color_yellow")
# ---------------------------------------------------------
def _count_color(image, lower_hsv, upper_hsv, min_area=100):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower = np.array(lower_hsv, dtype=np.uint8)
    upper = np.array(upper_hsv, dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    output = image.copy()
    count = 0

    h, w = image.shape[:2]
    img_area = h * w

    if min_area < 1.0:
        min_area_px = img_area * min_area
    else:
        min_area_px = min_area

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue

        x, y, w_box, h_box = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        count += 1

    cv2.putText(output, f"Count: {count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)

    return count, output


# ---------------------------------------------------------
# 5) HoughCircles ile YUVARLAK / PARA SAYIMI ("circle", "coin", "para")
# ---------------------------------------------------------
def _count_hough_circles(image,
                         dp=1.2,
                         min_dist=30,
                         param1=100,
                         param2=25,
                         min_radius=10,
                         max_radius=0):
    """
    HoughCircles tabanlı dairesel obje/para sayımı.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,  # tespit hassasiyeti
        minRadius=min_radius,
        maxRadius=max_radius
    )

    output = image.copy()
    count = 0

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            cv2.circle(output, (x, y), r, (0, 255, 0), 2)
            cv2.circle(output, (x, y), 2, (0, 0, 255), -1)
            count += 1

    cv2.putText(output, f"Count: {count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)

    return count, output


# ---------------------------------------------------------
# 6) POLYGON / ŞEKİL SAYIMI ("triangle", "rectangle", "square")
# ---------------------------------------------------------
def _count_shape(image, target="rectangle",
                 min_area=0.001,
                 epsilon_ratio=0.02):
    """
    target: "triangle", "rectangle", "square"
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)

    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = image.shape[:2]
    img_area = h * w

    if min_area < 1.0:
        min_area_px = img_area * min_area
    else:
        min_area_px = min_area

    output = image.copy()
    count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon_ratio * peri, True)
        sides = len(approx)

        is_shape = False

        if target == "triangle" and sides == 3:
            is_shape = True
        elif target in ("rectangle", "square") and sides == 4:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            aspect = w_box / float(h_box + 1e-6)
            if target == "square":
                is_shape = 0.9 <= aspect <= 1.1
            else:
                is_shape = 0.3 <= aspect <= 3.5

        if not is_shape:
            continue

        cv2.drawContours(output, [approx], -1, (0, 255, 0), 2)
        count += 1

    cv2.putText(output, f"{target} Count: {count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)

    return count, output


# ---------------------------------------------------------
# 7) DIŞARIYA AÇILAN ANA FONKSİYON
#    mode =
#      "general", "simple", "books_edges",
#      "color_red", "color_yellow",
#      "circle", "triangle", "rectangle",
#      "para", "coin", "kitap"
# ---------------------------------------------------------
def count_opencv(image_path, mode="general", min_area=0.001):
    """
    min_area:
        - 0–1 arası → oran (ör: 0.002 = görüntü alanının %0.2'si)
        - 1'den büyük → piksel alanı

    mode örnekleri:
      - "general"  : watershed
      - "simple"   : basit kontur
      - "books_edges" veya "kitap" : kitap/dikdörtgen benzeri
      - "color_red", "color_yellow"
      - "circle"   : genel yuvarlaklar
      - "para", "coin" : HoughCircles ile para sayımı
      - "triangle" : üçgen sayımı
      - "rectangle": dikdörtgen sayımı
    """
    image = cv2.imread(image_path)
    if image is None:
        print("HATA: Resim yüklenemedi:", image_path)
        return 0, None

    if mode == "general":
        return _count_watershed(image, min_area=min_area)

    elif mode == "simple":
        return _count_simple(image, min_area=min_area)

    elif mode in ("books_edges", "kitap"):
        return _count_books_edges(image, min_area=min_area)

    elif mode == "color_red":
        lower = (0, 80, 80)
        upper = (10, 255, 255)
        return _count_color(image, lower, upper, min_area=min_area)

    elif mode == "color_yellow":
        lower = (20, 80, 80)
        upper = (35, 255, 255)
        return _count_color(image, lower, upper, min_area=min_area)

    elif mode in ("circle", "yuvarlak"):
        return _count_hough_circles(image)

    elif mode in ("para", "coin"):
        # İstersen buraya min/max radius ile Türk paralarına göre sınır koyabilirsin
        return _count_hough_circles(image)

    elif mode in ("triangle", "ucgen"):
        return _count_shape(image, target="triangle", min_area=min_area)

    elif mode in ("rectangle", "dikdortgen"):
        return _count_shape(image, target="rectangle", min_area=min_area)

    else:
        # bilinmeyen mode gelirse general çalışsın
        return _count_watershed(image, min_area=min_area)


# Küçük test
def main():
    base = os.path.dirname(__file__)
    img_path = os.path.join(base, "..", "images", "objects1.jpg")

    test_modes = [
        "general", "simple", "books_edges",
        "circle", "triangle", "rectangle",
        "para", "color_red", "color_yellow"
    ]

    for m in test_modes:
        c, out = count_opencv(img_path, mode=m, min_area=0.002)
        print(f"Mode: {m} | Count: {c}")
        if out is not None:
            save_path = os.path.join(base, "..", "results", f"result_{m}.jpg")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, out)


if __name__ == "__main__":
    main()
