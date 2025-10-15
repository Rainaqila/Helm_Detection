import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io
import os
import cv2
import tempfile
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av

# --- 1. KONFIGURASI HALAMAN (HARUS DI AWAL) ---
st.set_page_config(page_title="Helmet Detection App", page_icon="🚨", layout="wide")
st.title("🚨 Aplikasi Deteksi Helm Pengendara 🏍️")
st.write("Unggah foto, video file, atau gunakan webcam untuk mendeteksi penggunaan helm secara otomatis.")

# --- 2. DEFINISI FUNGSI DAN MUAT MODEL ---

# Path ke model yang sudah didownload
MODEL_PATH = 'best.pt' 

@st.cache_resource 
def load_yolo_model():
    """Memuat model YOLOv8 dan memberikan feedback jika gagal."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"File model tidak ditemukan di: {MODEL_PATH}. Pastikan file 'best.pt' ada di direktori yang sama.")
        return None
    try:
        return YOLO(MODEL_PATH)
    except Exception as e:
        st.error(f"Gagal memuat model YOLO: {e}")
        return None

# --- 3. KELAS PEMROSES VIDEO REAL-TIME (streamlit-webrtc) ---
class YOLOVideoTransformer(VideoTransformerBase):
    def __init__(self, model):
        self.model = model

    def transform(self, frame: av.VideoFrame) -> np.ndarray:
        # Mengubah frame AV menjadi format BGR
        img = frame.to_ndarray(format="bgr") 

        # Melakukan deteksi (Inferensi)
        # conf=0.4 adalah confidence threshold
        results = self.model.predict(source=img, conf=0.4, verbose=False)
        
        # Mengambil frame yang sudah diberi anotasi
        annotated_frame = img
        for r in results:
            annotated_frame = r.plot()
            
        # Mengembalikan frame yang sudah diproses (dalam BGR)
        return annotated_frame


# --- 4. FUNGSI PEMROSES FILE (Foto & Video) ---

def process_image(model, image_pil):
    """Memproses gambar tunggal."""
    img_np = np.array(image_pil)
    results = model.predict(source=img_np, imgsz=640, conf=0.40, save=False, stream=False, verbose=False)
    
    for r in results:
        im_array = r.plot()
        im_rgb = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
        return im_rgb, r.boxes

def process_video_file(model, video_path):
    """Memproses file video frame per frame."""
    video_capture = cv2.VideoCapture(video_path)
    if not video_capture.isOpened():
        st.error("Gagal membuka file video.")
        return None

    frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video_capture.get(cv2.CAP_PROP_FPS)

    output_filename = "output_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_filename, fourcc, fps, (frame_width, frame_height))

    st.info("Memproses video... Mohon tunggu. Proses ini bisa memakan waktu lama.")
    progress_bar = st.progress(0)
    frame_count = 0
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            break

        results = model.predict(source=frame, imgsz=640, conf=0.40, save=False, stream=False, verbose=False)

        for r in results:
            annotated_frame = r.plot()
            out.write(annotated_frame)

        frame_count += 1
        progress_bar.progress(int((frame_count / total_frames) * 100))

    video_capture.release()
    out.release()
    progress_bar.progress(100)
    st.success("Video berhasil diproses!")
    return output_filename

# --- 5. LOGIKA UTAMA STREAMLIT UI ---

model = load_yolo_model()
if model is None:
    st.stop() 

mode = st.selectbox(
    "Pilih mode deteksi:",
    ("Foto dari File", "Video dari File", "Real-Time Webcam")
)

# --- Mode Foto dari File ---
if mode == "Foto dari File":
    uploaded_file = st.file_uploader("Unggah file Foto (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Gambar yang Diunggah", use_column_width=True)
        
        if st.button("Jalankan Deteksi Foto"):
            st.subheader("Hasil Deteksi Foto:")
            with st.spinner('Model sedang memproses gambar...'):
                processed_img_rgb, boxes = process_image(model, image)
            
            st.image(processed_img_rgb, caption="Deteksi Selesai", use_column_width=True)
            
            # Tampilkan detail statistik
            st.markdown("#### Statistik Deteksi:")
            if boxes and len(boxes) > 0:
                for i, box in enumerate(boxes):
                    class_id = int(box.cls.item())
                    conf = box.conf.item()
                    class_name = model.names[class_id]
                    st.write(f"**Objek {i+1}:** {class_name} (Confidence: {conf:.2f})")
            else:
                st.info("Tidak ada objek terdeteksi.")

# --- Mode Video dari File ---
elif mode == "Video dari File":
    uploaded_file = st.file_uploader("Unggah file Video (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"])
    if uploaded_file is not None:
        
        with tempfile.NamedTemporaryFile(delete=False) as tfile:
            tfile.write(uploaded_file.read())
            temp_path = tfile.name
        
        st.video(uploaded_file, format='video/mp4', start_time=0)
        
        if st.button("Jalankan Deteksi Video"):
            st.subheader("Hasil Deteksi Video:")
            with st.spinner('Model sedang memproses video. Mohon bersabar...'):
                output_video_path = process_video_file(model, temp_path)
            
            if output_video_path and os.path.exists(output_video_path):
                with open(output_video_path, 'rb') as video_file:
                    video_bytes = video_file.read()
                    st.video(video_bytes)
                    
                    st.download_button(
                        label="Download Video Hasil Deteksi",
                        data=video_bytes,
                        file_name="deteksi_helm_output.mp4",
                        mime="video/mp4"
                    )
            os.unlink(temp_path) 

# --- Mode Real-Time Webcam ---
elif mode == "Real-Time Webcam":
    st.subheader("Deteksi Helm Real-Time via Webcam")
    st.warning("Pastikan Anda memberikan izin akses kamera ke browser Anda.")
    st.info("Tekan tombol 'START' di bawah untuk memulai.")
    
    webrtc_streamer(
        key="realtime-detection",
        video_transformer_factory=lambda: YOLOVideoTransformer(model),
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}, 
        media_stream_constraints={"video": True, "audio": False},
        sendback_video=False 
    )
    st.write("Deteksi akan muncul di atas setelah Anda memberikan izin kamera.")

# --- Footer Status ---
st.sidebar.header("Status Model")
st.sidebar.success("Model YOLOv8 telah dimuat dan siap digunakan.")