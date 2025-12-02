import cv2
from ultralytics import YOLO
import os

# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------
# İstersen yine 'yolov8n.pt' kullanabilirsin; 's' biraz daha isabetli
MODEL_PATH = "yolov8s.pt"   # yoksa 'yolov8n.pt' de olur
model = YOLO(MODEL_PATH)

# Temel eşikler
CONF_DEFAULT = 0.25   # normal modlar için
CONF_ALL     = 0.12   # "all" modunda küçük objeleri kaçırmamak için biraz düşük
IOU_THRESH   = 0.5

# ---------------------------------------------------------
# COCO sınıf id'leri
# ---------------------------------------------------------
BOOK      = 73
PERSON    = 0
CAR       = 2
MOTORBIKE = 3
BUS       = 5
TRUCK     = 7
DOG       = 16
CAT       = 15
BIRD      = 14
HORSE     = 17
COW       = 19
SHEEP     = 18

YOLO_MODES = {
    "books":   [BOOK],
    "person":  [PERSON],
    "vehicle": [CAR, MOTORBIKE, BUS, TRUCK],
    "animal":  [DOG, CAT, BIRD, HORSE, COW, SHEEP],
    "all":     None,   # None => tüm sınıflar
}


def count_yolo(image_path, mode="books"):
    """
    YOLO tabanlı sayım.
    mode: "books", "all", "person", "vehicle", "animal"
    """
    img = cv2.imread(image_path)
    if img is None:
        print("HATA: Resim yüklenemedi:", image_path)
        return 0, None

    h, w = img.shape[:2]
    img_area = h * w

    # "all" modunda daha fazla obje yakalamak için conf biraz düşürülüyor
    if mode == "all":
        conf_thr = CONF_ALL
    else:
        conf_thr = CONF_DEFAULT

    # Daha iyi küçük obje tespiti için çözünürlüğü büyüttük
    results = model.predict(
        img,
        imgsz=1280,          # önce 640 / 960'tı, 1280 küçük objeler için daha iyi
        conf=conf_thr,
        iou=IOU_THRESH,
        agnostic_nms=True,   # sınıftan bağımsız NMS
        verbose=False
    )[0]

    allowed_classes = YOLO_MODES.get(mode, None)  # None => tüm sınıflar
    count = 0

    if results.boxes is None or len(results.boxes) == 0:
        return 0, img

    for box, cls, conf in zip(results.boxes.xyxy,
                              results.boxes.cls,
                              results.boxes.conf):

        cls_id = int(cls)

        # Mode'a göre klas filtrele
        if allowed_classes is not None and cls_id not in allowed_classes:
            continue

        if conf < conf_thr:
            continue

        x1, y1, x2, y2 = map(int, box)

        # Güvenlik – sınır içinde kal
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # Aşırı küçük kutuları gürültü olarak at (ör: 0.02% alanın altı)
        box_area = (x2 - x1) * (y2 - y1)
        if box_area < 0.0002 * img_area:
            continue

        # Kutu çiz
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"id:{cls_id} {conf:.2f}"
        cv2.putText(
            img, label, (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (0, 255, 0), 1, cv2.LINE_AA
        )
        count += 1

    return count, img


def main():
    base = os.path.dirname(__file__)
    img_path = os.path.join(base, "..", "images", "books1.jpg")

    for m in ["books", "all", "person", "vehicle", "animal"]:
        c, out = count_yolo(img_path, mode=m)
        print(f"YOLO mode: {m} | Count: {c}")
        if out is not None:
            save_path = os.path.join(base, "..", "results", f"result_yolo_{m}.jpg")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, out)


if __name__ == "__main__":
    main()
