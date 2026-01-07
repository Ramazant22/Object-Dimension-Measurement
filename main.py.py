import cv2
import numpy as np
from scipy.spatial import distance as dist
import datetime 

def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

def order_points(pts):
    xSorted = pts[np.argsort(pts[:, 0]), :]
    leftMost = xSorted[:2, :]
    rightMost = xSorted[2:, :]
    leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
    (tl, bl) = leftMost
    D = dist.cdist(tl[np.newaxis], rightMost, "euclidean")[0]
    (br, tr) = rightMost[np.argsort(D)[::-1], :]
    return np.array([tl, tr, br, bl], dtype="float32")

# --- SABİT AYARLAR ---
KAMERA_ID = 1          # DroidCam 1, PC 0
REFERANS_GENISLIK_CM = 8.56 
HASSASIYET_AYARI = 110 # Ayar çubuğu yerine buraya sabit sayı yazdık

cap = cv2.VideoCapture(KAMERA_ID)
mesaj_goster_sayac = 0


print("'s' tuşu ile fotoğraf kaydet.")
print("'q' tuşu ile çık.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    h_img, w_img = frame.shape[:2]

    # Görüntü İşleme
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Sabit hassasiyet değeri kullanılıyor
    _, mask = cv2.threshold(blur, HASSASIYET_AYARI, 255, cv2.THRESH_BINARY_INV)

    mask = cv2.dilate(mask, None, iterations=3)
    mask = cv2.erode(mask, None, iterations=2)

    cnts, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_cnts = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 2000: continue
            
        # Kenar Temizliği
        x, y, w, h = cv2.boundingRect(c)
        if x < 5 or y < 5 or (x + w) > (w_img - 5) or (y + h) > (h_img - 5):
            continue
            
        valid_cnts.append(c)

    pixelsPerMetric = None
    referans_index = -1
    
    # --- 1. TUR: REFERANS BUL ---
    for i, c in enumerate(valid_cnts):
        box = cv2.minAreaRect(c)
        (x, y), (w, h), angle = box
        ar = w / float(h)
        
        is_card_shape = (1.45 < ar < 1.70) or (0.55 < ar < 0.70)
        
        if is_card_shape:
            # Renk Kontrolü
            mask_check = np.zeros(gray.shape, dtype="uint8")
            cv2.drawContours(mask_check, [c], -1, 255, -1)
            mean_val = cv2.mean(gray, mask=mask_check)[0]
            
            if mean_val < 100: # Koyu renkli
                max_dim = max(w, h)
                pixelsPerMetric = max_dim / REFERANS_GENISLIK_CM
                referans_index = i
                
                box_pts = cv2.boxPoints(box) if int(cv2.__version__.split(".")[0]) > 3 else cv2.cv.BoxPoints(box)
                box_pts = np.array(box_pts, dtype="int")
                cv2.drawContours(frame, [box_pts], -1, (0, 255, 0), 2)
                cv2.putText(frame, "REFERANS", (int(box_pts[0][0]), int(box_pts[0][1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                break

    # --- 2. TUR: ÖLÇÜM ---
    if pixelsPerMetric is not None:
        for j, c in enumerate(valid_cnts):
            if j == referans_index: continue

            box = cv2.minAreaRect(c)
            box_pts = cv2.boxPoints(box) if int(cv2.__version__.split(".")[0]) > 3 else cv2.cv.BoxPoints(box)
            box_pts = np.array(box_pts, dtype="int")
            box_pts = order_points(box_pts)
            
            cv2.drawContours(frame, [box_pts.astype("int")], -1, (255, 0, 0), 2)
            
            (tl, tr, br, bl) = box_pts
            
            width_px = dist.euclidean(tl, tr)
            width_cm = width_px / pixelsPerMetric
            (midX_W, midY_W) = midpoint(tl, tr)
            
            height_px = dist.euclidean(tr, br)
            height_cm = height_px / pixelsPerMetric
            (midX_H, midY_H) = midpoint(tr, br)
            
            cv2.putText(frame, "G: {:.1f}cm".format(width_cm), (int(midX_W - 20), int(midY_W - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            
            cv2.putText(frame, "Y: {:.1f}cm".format(height_cm), (int(midX_H + 5), int(midY_H)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # --- KAYIT MESAJI ---
    if mesaj_goster_sayac > 0:
        cv2.putText(frame, "FOTOGRAF KAYDEDILDI!", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        mesaj_goster_sayac -= 1

    cv2.imshow("Proje Ekrani", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        zaman = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        cv2.imwrite(f"olcum_{zaman}.jpg", frame)
        mesaj_goster_sayac = 30

cap.release()
cv2.destroyAllWindows()