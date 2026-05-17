import cv2
import numpy as np
import imutils

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

FAKTOR_PPM = 30.4

toleransi_cm = 0.3  # Batas offset 3 mm (0.3 cm)

master_box = {
    "Box X1": {"lebar": 5.0, "panjang": 7.5},
    "Box X3": {"lebar": 7.8, "panjang": 10.0}
}

print("Kamera aktif! Tekan tombol 'q' pada keyboard untuk keluar.")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Gagal membaca frame.")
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
                lebar_asli_cm = lebar_piksel / FAKTOR_PPM
                panjang_asli_cm = panjang_piksel / FAKTOR_PPM

                status_kelayakan = "NG (Not Good)"
                warna_status = (0, 0, 255)  # Default: Merah
                
                for nama_box, ukuran in master_box.items():
                    selisih_lebar = abs(lebar_asli_cm - ukuran["lebar"])
                    selisih_panjang = abs(panjang_asli_cm - ukuran["panjang"])
                    
                    if selisih_lebar <= toleransi_cm and selisih_panjang <= toleransi_cm:
                        status_kelayakan = f"OK ({nama_box})"
                        warna_status = (0, 255, 0)  # Hijau
                        break 

                cv2.drawContours(frame, [box], -1, warna_status, 2)
                
                cv2.putText(frame, f"Status  : {status_kelayakan}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, warna_status, 3)
                cv2.putText(frame, f"Lebar   : {lebar_asli_cm:.2f} cm", (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"Panjang : {panjang_asli_cm:.2f} cm", (10, 100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Automated Dimensional Inspection - Prototype", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()