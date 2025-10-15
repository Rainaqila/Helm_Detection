import cv2
from ultralytics import YOLO

# --- Muat Model Terbaik ---
# Pastikan path ini menunjuk ke file best.pt yang ada di folder yang sama
MODEL_PATH = 'best.pt'
try:
    model = YOLO(MODEL_PATH) 
except Exception as e:
    print(f"Error memuat model: {e}")
    print("Pastikan file 'best.pt' ada di folder yang sama dengan script ini.")
    exit()

# --- Akses Webcam ---
# ID 0 adalah default untuk webcam internal
cap = cv2.VideoCapture(0) 

if not cap.isOpened():
    print("Error: Gagal membuka webcam. Pastikan tidak ada aplikasi lain yang menggunakan kamera.")
    exit()

print("Deteksi Real-Time dimulai. Tekan 'q' di jendela pop-up untuk keluar.")

# --- Loop Deteksi Real-Time ---
while True:
    # Baca frame dari kamera
    ret, frame = cap.read()
    
    if not ret:
        print("Gagal mengambil frame dari kamera.")
        break

    # Lakukan Inferensi (prediksi)
    # stream=True dan conf=0.4 membantu mempercepat proses untuk real-time
    results = model(frame, stream=True, conf=0.4, verbose=False) 

    # Visualisasi Hasil
    annotated_frame = frame
    for r in results:
        # r.plot() menambahkan bounding box, label, dan confidence score
        annotated_frame = r.plot() 
        
    # Tampilkan frame di jendela baru (Jendela desktop)
    cv2.imshow('Real-Time Helmet Detection', annotated_frame)

    # Keluar dari loop jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan dan tutup semua jendela saat loop berakhir
cap.release()
cv2.destroyAllWindows()