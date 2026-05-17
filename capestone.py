import cv2
import numpy as np
import imutils

cap = cv2.VideoCapture(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

LEBAR_ASLI_HP = 7.5 

print("Kamera aktif! Tekan tombol 'q' pada keyboard untuk keluar.")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Gagal membaca frame dari kamera. Cek koneksi webcam!")
        break

    frame = imutils.resize(frame, width=800)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    edged = cv2.Canny(gray, 50, 100)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    if len(cnts) > 0:
        c = max(cnts, key=cv2.contourArea)

        if cv2.contourArea(c) > 2000:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.int32(box)

            cv2.drawContours(frame, [box], -1, (0, 255, 0), 2)

            (lebar_piksel, panjang_piksel) = rect[1]
            
            if lebar_piksel > panjang_piksel:
                lebar_piksel, panjang_piksel = panjang_piksel, lebar_piksel

            if lebar_piksel > 0:
                ppm = lebar_piksel / LEBAR_ASLI_HP
                panjang_asli_cm = panjang_piksel / ppm

                cv2.putText(frame, f"Lebar: {LEBAR_ASLI_HP:.1f} cm (Kalibrasi)", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Panjang: {panjang_asli_cm:.1f} cm", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Automated Dimensional Inspection - Prototype", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()