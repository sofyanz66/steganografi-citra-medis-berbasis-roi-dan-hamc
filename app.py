import sys
import os
from flask import Flask, request, render_template, jsonify, url_for, send_from_directory, send_file, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.utils import secure_filename
import io
import zipfile
from Crypto.PublicKey import RSA
import base64
import cv2
from datetime import datetime, timedelta
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import math
from skimage.metrics import structural_similarity as compare_ssim
import uuid
import hashlib


# Menambahkan folder utama ke path agar bisa import stegAES
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from stegAES import Activity
app = Flask(__name__)
app.secret_key = 'medstegano_super_secret_key_123!'

# ==========================================================
# --- KONFIGURASI DATABASE (SUDAH DIPERBAIKI KE FOLDER INSTANCE) ---
# ==========================================================

# 1. Kunci lokasi folder 'webapp' (tempat app.py ini berada)
webapp_dir = os.path.abspath(os.path.dirname(__file__))

# 2. Naik satu level ke folder utama 'stegAES'
stegaes_root = os.path.dirname(webapp_dir)

# 3. Arahkan ke folder 'instance' dan cari file 'medsteganog.db'
instance_path = os.path.join(stegaes_root, 'instance')
database_file = os.path.join(instance_path, 'medsteganog.db')

# (Opsional) Buat foldernya jika tidak sengaja terhapus
if not os.path.exists(instance_path):
    os.makedirs(instance_path)

# 4. Terapkan jalur pasti tersebut ke SQLAlchemy
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + database_file
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class Account(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    fullname = db.Column(db.String(100), nullable=True)  
    medical_id = db.Column(db.String(50), nullable=True) 
    hospital_name = db.Column(db.String(100), nullable=True) 
    role = db.Column(db.String(50), default='Medical Forensics')
    encrypted_keystore = db.Column(db.Text, nullable=True)

# Model Database untuk 8 Menu Dashboard Anda
class UserIdentity(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), nullable=False)
    unit = db.Column(db.String(100))
    public_key = db.Column(db.Text)

class TrustedContact(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    contact_name = db.Column(db.String(100))
    contact_public_key = db.Column(db.Text)
    user_id = db.Column(db.Integer, db.ForeignKey('account.id'), nullable=False)

class MedicalLedger(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_name = db.Column(db.String(100))
    patient_id = db.Column(db.String(50))
    file_path = db.Column(db.String(200))
    psnr = db.Column(db.Float)
    ssim = db.Column(db.Float)
    status = db.Column(db.String(20)) # 'sent', 'decoded', atau 'failed'
    hospital_origin = db.Column(db.String(100), nullable=True)
    recipient_id = db.Column(db.Integer, db.ForeignKey('account.id'), nullable=True)
    # --- TAMBAHAN UNTUK AUDIT FORENSIK ---
    hmac_signature = db.Column(db.String(100), nullable=True) 
    integrity_status = db.Column(db.String(50), nullable=True) 
    # -------------------------------------

    # --- TAMBAHAN BARU: PENYIMPANAN AUTO-ROI ---
    roi_x = db.Column(db.Integer, nullable=True)
    roi_y = db.Column(db.Integer, nullable=True)
    roi_w = db.Column(db.Integer, nullable=True)
    roi_h = db.Column(db.Integer, nullable=True)
    # -------------------------------------------
    
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())


# Konfigurasi Folder & Ukuran File
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB

# Pastikan folder uploads tersedia
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])



def get_base64(img_path):
    print("\n--- DEBUG BASE64 ---")
    print(f"1. Flask mencoba mencari file di: {img_path}")
    
    if not img_path:
        print("❌ ERROR: Nama/Path file kosong!")
        return ""
        
    if not os.path.exists(img_path):
        print("❌ ERROR FATAL: File FISIK TIDAK DITEMUKAN di dalam folder sistem!")
        print("   (Mungkin lokasi UPLOAD_FOLDER salah atau file kehapus duluan)")
        return ""
        
    try:
        with open(img_path, "rb") as image_file:
            encoded_bytes = base64.b64encode(image_file.read())
            decoded_string = encoded_bytes.decode('utf-8') # <- Ini membuang b'...'
            print(f"✅ SUKSES: Gambar diubah ke Base64 (Panjang: {len(decoded_string)} karakter)")
            return decoded_string
    except Exception as e:
        print(f"❌ ERROR SAAT MEMBACA: {e}")
        return ""


def calculate_forensic_metrics(original_image_path, stego_image_path):
    """
    Fungsi analitik tambahan untuk Lab Forensik (Menghasilkan MSE dan Histogram)
    """
    try:
        img1 = cv2.imread(original_image_path)
        img2 = cv2.imread(stego_image_path)

        if img1 is None or img2 is None:
            return None

        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        # Hitung MSE (Mean Squared Error)
        mse_val = np.mean((img1.astype("float") - img2.astype("float")) ** 2)

        # Hitung Ulang PSNR & SSIM untuk akurasi medis
        if mse_val == 0:
            psnr_val = 100.0
        else:
            psnr_val = 20 * math.log10(255.0 / math.sqrt(mse_val)) # <-- SEKARANG SUDAH BENAR (12 spasi)

        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        ssim_val, _ = compare_ssim(img1_gray, img2_gray, full=True)

        # Ekstrak Data Histogram
        hist_orig = cv2.calcHist([img1_gray], [0], None, [256], [0, 256]).flatten().tolist()
        hist_stego = cv2.calcHist([img2_gray], [0], None, [256], [0, 256]).flatten().tolist()

        return {
            "mse": round(mse_val, 4),
            "psnr": round(psnr_val, 2),
            "ssim": round(ssim_val, 4),
            "histogram_data": {
                "labels": list(range(256)),
                "original": hist_orig,
                "stego": hist_stego
            }
        }
    except Exception as e:
        print(f"Error Forensik Lanjutan: {e}")
        return None

# ==========================================
# FITUR LAB FORENSIK (NEW)
# ==========================================
@app.route('/api/forensic/analyze', methods=['POST'])
def forensic_analyze():
    try:
        # 1. Pastikan user login
        if 'user_id' not in session:
            return jsonify({"status": "error", "message": "Unauthorized"}), 401

        # 2. Tangkap file gambar yang dikirim dari Frontend
        original_image = request.files.get('original_image')
        stego_image = request.files.get('stego_image')

        if not original_image or not stego_image:
            return jsonify({"status": "error", "message": "Citra asli dan citra stego wajib diunggah"}), 400

        # 3. Buat nama file sementara yang unik menggunakan UUID
        unique_id = str(uuid.uuid4())
        orig_path = os.path.join(app.config['UPLOAD_FOLDER'], f'forensic_orig_{unique_id}.png')
        stego_path = os.path.join(app.config['UPLOAD_FOLDER'], f'forensic_stego_{unique_id}.png')

        # 4. Simpan gambar ke folder uploads
        original_image.save(orig_path)
        stego_image.save(stego_path)

        # 5. PANGGIL FUNGSI HEBAT BUATANMU
        metrics = calculate_forensic_metrics(orig_path, stego_path)

        # 6. CLEAN UP: Langsung hapus gambar dari server agar memori tidak penuh
        if os.path.exists(orig_path):
            os.remove(orig_path)
        if os.path.exists(stego_path):
            os.remove(stego_path)

        # Jika fungsi gagal memproses gambar
        if metrics is None:
            return jsonify({"status": "error", "message": "Gagal membaca atau memproses gambar. Pastikan format valid."}), 400

        # 7. KIRIM HASIL KE FRONTEND (Sesuai format yang dibutuhkan Chart.js)
        return jsonify({
            "status": "success",
            "mse": metrics["mse"],
            "psnr": metrics["psnr"],
            "ssim": metrics["ssim"],
            # Ambil langsung array dari dictionary fungsi kamu
            "original_hist": metrics["histogram_data"]["original"],
            "stego_hist": metrics["histogram_data"]["stego"]
        })

    except Exception as e:
        print(f"Error pada API Forensic: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/dashboard/stats', methods=['GET'])
def dashboard_stats():
    if 'user_id' not in session:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
        
    hospital_name = session.get('hospital_name')
    user_id = session.get('user_id')
    
    # --- 1. HITUNG KPI STATISTIK ---
    total_sent = MedicalLedger.query.filter_by(hospital_origin=hospital_name, status='sent').count()
    total_received = MedicalLedger.query.filter_by(recipient_id=user_id, status='decoded').count()
    
    from sqlalchemy import func
    avg_psnr = db.session.query(func.avg(MedicalLedger.psnr)).filter_by(hospital_origin=hospital_name).scalar()
    avg_psnr = round(avg_psnr, 2) if avg_psnr else 0.0
    
    # PERBAIKAN: Hitung semua status bahaya (TAMPERED, UNAUTHORIZED) untuk Dasbor
    integrity_fails = MedicalLedger.query.filter(
        db.or_(MedicalLedger.hospital_origin == hospital_name, MedicalLedger.recipient_id == user_id),
        MedicalLedger.integrity_status.in_(['TAMPERED', 'UNAUTHORIZED'])
    ).count()
    
    # --- 2. AUDIT TRAIL ---
    recent_logs = MedicalLedger.query.filter(
        db.or_(MedicalLedger.hospital_origin == hospital_name, MedicalLedger.recipient_id == user_id)
    ).order_by(MedicalLedger.timestamp.desc()).limit(3).all()
    
    audit_data = []
    for log in recent_logs:
        # PERBAIKAN: Sesuaikan dengan status baru
        if log.integrity_status in ['TAMPERED', 'UNAUTHORIZED']:
            tipe, judul, pesan = 'warning', 'Peringatan Keamanan!', f"Status: {log.integrity_status} pada transmisi."
        elif log.status == 'sent':
            tipe, judul, pesan = 'success', 'Data Terenkripsi Dikirim', f"Tujuan jaringan. ID Pasien: {log.patient_id}"
        else:
            tipe, judul, pesan = 'success', 'Dekripsi Berhasil', f"File {log.patient_id} tervalidasi aman."

        waktu_tampil = log.timestamp if log.timestamp else datetime.now()
        
        audit_data.append({
            "type": tipe,
            "title": judul,
            "message": pesan,
            "time": waktu_tampil.strftime("%H:%M - %d %b %Y")
        })

    # --- 3. DATA GRAFIK ---
    chart_records = MedicalLedger.query.filter(
        db.or_(MedicalLedger.hospital_origin == hospital_name, MedicalLedger.recipient_id == user_id)
    ).filter(MedicalLedger.psnr.isnot(None)).order_by(MedicalLedger.timestamp.asc()).limit(10).all()
    
    chart_labels, chart_psnrs, chart_ssims, chart_payloads = [], [], [], []
    
    for record in chart_records:
        chart_labels.append(f"ID: {record.patient_id}")
        chart_psnrs.append(round(record.psnr, 2) if record.psnr else 0)
        chart_ssims.append(round(record.ssim, 4) if hasattr(record, 'ssim') and record.ssim else 0.9985)
        chart_payloads.append(150)

    # --- RETURN JSON ---
    return jsonify({
        "status": "success",
        "data": {
            "kpi": {
                "sent": total_sent,
                "received": total_received,
                "avg_psnr": avg_psnr,
                "warnings": integrity_fails
            },
            "chart": {
                "labels": chart_labels,
                "payloads": chart_payloads,
                "psnrs": chart_psnrs,
                "ssims": chart_ssims
            },
            "audit": audit_data
        }
    })
    
@app.route('/api/vault/generate', methods=['POST'])
def generate_vault_identity():
    if 'user_id' not in session:
        return jsonify({"status": "error", "message": "Sesi berakhir, silakan login ulang"}), 401
        
    try:
        # 1. Ambil data dari session user yang sedang login
        current_username = session.get('username')
        current_fullname = session.get('fullname', current_username)
        current_hospital = session.get('hospital_name', 'General Hospital')

        # 2. Generate RSA Key Pair
        key = RSA.generate(2048)
        private_key = key.export_key().decode('utf-8')
        public_key = key.publickey().export_key().decode('utf-8')

        # 3. Simpan/Update Public Key ke Database (Hanya untuk user yang sedang login)
        # Cari apakah user ini sudah punya identitas sebelumnya
        existing_identity = UserIdentity.query.filter_by(username=current_username).first()
        
        if existing_identity:
            # Update yang sudah ada
            existing_identity.public_key = public_key
            existing_identity.unit = current_hospital
        else:
            # Buat identitas baru jika belum ada
            new_identity = UserIdentity(
                username=current_username,
                unit=current_hospital,
                public_key=public_key
            )
            db.session.add(new_identity)
        
        db.session.commit()

        # 4. Berikan respon balik yang dinamis
        return jsonify({
            "status": "success",
            "username": current_fullname,
            "unit": current_hospital,
            "public_key": public_key,
            "private_key": private_key, # PENTING: Private key tidak disimpan di DB, hanya diberikan ke user
            "fingerprint": "SHA256:" + hashlib.sha256(public_key.encode()).hexdigest()[:16]
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/vault/save_keystore', methods=['POST'])
def save_keystore():
    if 'user_id' not in session:
        return jsonify({"status": "error", "message": "Harap login terlebih dahulu!"}), 401
        
    encrypted_text = request.form.get('encrypted_keystore')
    if not encrypted_text:
        return jsonify({"status": "error", "message": "Data kunci terenkripsi kosong!"}), 400
        
    # Simpan ke database pengguna yang sedang login
    user = Account.query.get(session['user_id'])
    user.encrypted_keystore = encrypted_text
    db.session.commit()
    
    return jsonify({"status": "success", "message": "Kunci berhasil diamankan di Brankas Cloud!"})

@app.route('/api/vault/status', methods=['GET'])
def get_vault_status():
    # 1. Pastikan user sudah login
    if 'user_id' not in session:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
        
    # 2. Cari identitas KHUSUS untuk user yang sedang login
    current_username = session.get('username')
    identity = UserIdentity.query.filter_by(username=current_username).first()
    
    if identity:
        # 3. Hitung fingerprint yang lebih realistik untuk demo
        import hashlib
        key_hash = hashlib.sha256(identity.public_key.encode()).hexdigest()
        fingerprint = f"SHA256:{key_hash[:16]}..."

        return jsonify({
            "status": "success",
            "data": { 
                "username": identity.username,
                "unit": identity.unit, # Menampilkan RSUD A atau RSUD B
                "public_key": identity.public_key,
                "fingerprint": fingerprint
            }
        })
    
    # Jika belum pernah generate kunci
    return jsonify({"status": "empty"})

@app.route('/api/get_trusted_institutions', methods=['GET'])
def get_trusted_institutions():
    try:
        user_id = session.get('user_id')
        current_hospital = session.get('hospital_name')

        # 2. Jika tidak login, jangan tampilkan apa-apa
        if not user_id:
            return jsonify({'status': 'success', 'data': []})

        # 3. Filter: Hanya ambil kontak milik user yang sedang login 
        # DAN bukan nama rumah sakitnya sendiri
        contacts = TrustedContact.query.filter(
            TrustedContact.user_id == user_id,
            db.func.lower(TrustedContact.contact_name) != current_hospital.lower() if current_hospital else True
        ).all()
    
            
        output = []
        for c in contacts:
            output.append({
                'id': c.id,
                'contact_name': c.contact_name,       
                'contact_public_key': c.contact_public_key 
            })
        return jsonify({'status': 'success', 'data': output})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/network/add', methods=['POST'])
def add_network_contact():
    try:
        # 1. Ambil ID user dan Nama RS dari session
        user_id = session.get('user_id')
        current_hospital = session.get('hospital_name')

        if not user_id:
            return jsonify({"error": "Sesi berakhir, silakan login kembali"}), 401

        contact_name = request.form.get('contact_name')
        # Ambil kunci dari textarea (jika ada)
        public_key_content = request.form.get('public_key_text') 

        # Jika user memilih upload file, prioritaskan file tersebut
        key_file = request.files.get('key_file')
        if key_file:
            public_key_content = key_file.read().decode('utf-8')

        if not contact_name or not public_key_content:
            return jsonify({"error": "Nama instansi dan isi Kunci Publik wajib diisi"}), 400

        # 2. VALIDASI: Jangan biarkan RS menambahkan dirinya sendiri
        if current_hospital and contact_name.lower() == current_hospital.lower():
            return jsonify({"error": "Anda tidak perlu menambahkan instansi Anda sendiri."}), 400

        # 3. VALIDASI: Jangan biarkan ada duplikat untuk user yang sama
        existing = TrustedContact.query.filter(
            TrustedContact.user_id == user_id,
            db.func.lower(TrustedContact.contact_name) == contact_name.lower()
        ).first()
        if existing:
            return jsonify({"error": f"Instansi {contact_name} sudah ada di daftar Anda."}), 400

        # 4. Simpan ke Database (Sertakan user_id)
        new_contact = TrustedContact(
            contact_name=contact_name,
            contact_public_key=public_key_content,
            user_id=user_id  # <--- SANGAT PENTING: Menandai pemilik kontak
        )
        db.session.add(new_contact)
        db.session.commit()

        return jsonify({"message": f"Kontak {contact_name} berhasil ditambahkan"}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": str(e)}), 500

@app.route('/api/network/delete/<int:contact_id>', methods=['DELETE'])
def delete_network_contact(contact_id):
    try:
        contact = TrustedContact.query.get(contact_id)
        if not contact:
            return jsonify({"status": "error", "message": "Instansi tidak ditemukan"}), 404
        
        db.session.delete(contact)
        db.session.commit()
        return jsonify({"status": "success", "message": "Instansi dihapus dari jaringan"})
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/network/list', methods=['GET'])
def list_network_contacts():
    try:
        # Gunakan session.get('user_id') - Ini sudah benar di kode Anda
        user_id = session.get('user_id')
        current_hospital = session.get('hospital_name')

        if not user_id:
            return jsonify([])

        # Filter database
        contacts = TrustedContact.query.filter(
            TrustedContact.user_id == user_id
        ).all()

        # LOGIKA PERBAIKAN: Jangan memfilter 'current_hospital' di query 
        # jika data yang muncul masih sering hilang. Biarkan filter dilakukan di loop.
        contact_list = []
        for c in contacts:
            # Lewati jika itu adalah nama rumah sakit sendiri (agar tidak muncul di daftar tujuan)
            if current_hospital and c.contact_name.lower() == current_hospital.lower():
                continue
                
            short_key = (c.contact_public_key[:10] + '...' + c.contact_public_key[-10:]) if c.contact_public_key else "-"
            contact_list.append({
                "id": c.id,
                "name": c.contact_name,
                "key_preview": short_key
            })
            
        return jsonify(contact_list)
    except Exception as e:
        print(f"Error pada list_network: {str(e)}") # Agar terlihat di terminal jika error
        return jsonify({"error": str(e)}), 500
        

@app.route('/api/stats')
def get_stats():
    # 1. Pastikan user login agar bisa ambil hospital_name dari session
    if 'user_id' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    current_hospital = session.get('hospital_name')

    # 2. Tambahkan filter_by agar grafik hanya menampilkan data milik RS yang sedang login
    # Ubah limit menjadi 30 atau 50 agar grafik memanjang ke samping sesuai keinginan Anda
    stats = MedicalLedger.query.filter_by(hospital_origin=current_hospital)\
                               .order_by(MedicalLedger.id.desc())\
                               .limit(30).all()
    
    # 3. Balikkan urutan agar data yang muncul di grafik dari kiri (lama) ke kanan (terbaru)
    stats.reverse()
    
    return jsonify({
        "labels": [f"ID: {s.patient_id}" for s in stats],
        "psnr": [round(s.psnr, 2) if s.psnr else 0 for s in stats],
        "ssim": [round(s.ssim, 4) if s.ssim else 0 for s in stats]
    })

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/history', methods=['GET'])
def get_history():
    try:
        if 'user_id' not in session:
            return jsonify({"status": "error", "message": "Unauthorized"}), 401
      
        user_id = session.get('user_id')
        current_hospital = session.get('hospital_name')
        
        # LOGIKA CERDAS: Ambil data jika Anda pengirim ATAU Anda penerima
        results = db.session.query(MedicalLedger, TrustedContact.contact_name)\
                    .outerjoin(TrustedContact, MedicalLedger.recipient_id == TrustedContact.id)\
                    .filter(
                        db.or_(
                            MedicalLedger.hospital_origin == current_hospital,
                            MedicalLedger.recipient_id == user_id
                        )
                    )\
                    .order_by(MedicalLedger.timestamp.desc()).all()

        # --- LOGIKA STATISTIK CERDAS ---
        # Hanya hitung dari 'results' yang difilter, bukan dari seluruh tabel DB
        authentic_count = 0
        tampered_count = 0
        
        # --- LOGIKA STATISTIK CERDAS ---
        data = []
        total_data = len(results)
        
        # PERBAIKAN: Tambahkan syarat item.status == 'decoded'
        # Jadi kita hanya menghitung keaslian data yang DITERIMA, bukan yang dikirim.
        authentic_count = sum(1 for item, name in results if item.status == 'decoded' and item.integrity_status and item.integrity_status.upper() == "AUTHENTIC")
        
        tampered_count = sum(1 for item, name in results if item.status == 'decoded' and item.integrity_status and item.integrity_status.upper() in ["TAMPERED", "UNAUTHORIZED", "MODIFIED", "ERROR"])
        
        for item, recipient_name in results:
            short_hmac = f"{item.hmac_signature[:12]}..." if item.hmac_signature and item.hmac_signature not in ["Verified", "Mismatch/None"] else  item.hmac_signature
            
           
            # Jika recipient_name kosong (Internal), baru tampilkan "Internal / Self"
            display_recipient = recipient_name if recipient_name else "Internal / Mandiri"
            
            data.append({
                "id": item.id,
                "patient_name": item.patient_name,
                "patient_id": item.patient_id,
                "file_path": item.file_path,
                "status": item.status, 
                "hmac_signature": short_hmac,
                "integrity_status": item.integrity_status,
                "hospital": item.hospital_origin, # Nama RS Pengirim
                "recipient_name": display_recipient, # Nama RS Penerima
                "timestamp": item.timestamp.strftime("%d %b %Y, %H:%M:%S") if item.timestamp else "Unknown"
            })
            
        return jsonify({
            "status": "success", 
            "data": data,
            "stats": {"total": total_data, "authentic": authentic_count, "tampered": tampered_count}
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/encode', methods=['POST'])
def encode():
    key_path = None 
    img_path = None
    zip_path = None
    
    try:
        image = request.files.get('image')
        zip_file = request.files.get('zip_file')
        message = request.form.get('message', '') 

        # --- PERBAIKAN 1: LOGIKA ROI ANTI-GAGAL (FLOAT SAFE) ---
        roi_x = request.form.get('roi_x')
        roi_y = request.form.get('roi_y')
        roi_w = request.form.get('roi_w')
        roi_h = request.form.get('roi_h')
        
        roi_data = None
        if roi_x and roi_y and roi_w and roi_h:
            try:
                roi_data = {
                    'x': int(float(roi_x)),
                    'y': int(float(roi_y)),
                    'w': int(float(roi_w)),
                    'h': int(float(roi_h))
                }
                if roi_data['w'] <= 0 or roi_data['h'] <= 0:
                    roi_data = None
            except ValueError:
                roi_data = None
        
        recipient_id = request.form.get('recipient_id') or request.form.get('public_key_text')

        if not recipient_id:
             return jsonify({"error": "Form ID Instansi kosong. Mohon pilih ulang instansi tujuan."}), 400

        contact = TrustedContact.query.get(recipient_id)
        if not contact:
            return jsonify({"error": f"Instansi dengan ID {recipient_id} tidak ditemukan di database"}), 400

        sender_name = session.get('hospital_name', 'RS-PENGIRIM')
        receiver_name = contact.contact_name
            
        # --- PERBAIKAN 2: FORMAT KUNCI PUBLIC (PEM FIXER) ---
        raw_key = contact.contact_public_key.strip()
        if "-----BEGIN PUBLIC KEY-----" in raw_key and "\n" not in raw_key.replace("-----BEGIN PUBLIC KEY-----", ""):
            header = "-----BEGIN PUBLIC KEY-----"
            footer = "-----END PUBLIC KEY-----"
            body = raw_key.replace(header, "").replace(footer, "").strip()
            body = "".join(body.split())
            formatted_body = "\n".join([body[i:i+64] for i in range(0, len(body), 64)])
            public_key_text = f"{header}\n{formatted_body}\n{footer}"
        else:
            public_key_text = raw_key

        if not image:
            return jsonify({"error": "File citra medis wajib diunggah"}), 400

        img_filename = secure_filename(image.filename)
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], img_filename)
        image.save(img_path)

        key_path = os.path.join(app.config['UPLOAD_FOLDER'], f'recipient_key_temp_{uuid.uuid4().hex}.pem')
        with open(key_path, 'w', encoding='utf-8') as f:
            f.write(public_key_text)

        if zip_file and zip_file.filename != '':
            zip_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(zip_file.filename))
            zip_file.save(zip_path)

        # EKSEKUSI STEGANOGRAFI 
        activity = Activity(img_path, message, zip_path, key_path, 'encode', save=True, roi=roi_data, sender=sender_name, receiver=receiver_name)
        result_img_path, psnr_value, ssim_value, hmac_hash = activity.execute()
        
        # RADAR PENCARI GAMBAR
        filename = str(result_img_path).replace('\\', '/').split('/')[-1]
        if not os.path.exists(result_img_path):
            path_uploads = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            path_root = os.path.join(os.getcwd(), filename)
            if os.path.exists(path_uploads):
                result_img_path = path_uploads
            elif os.path.exists(path_root):
                import shutil
                shutil.move(path_root, path_uploads)
                result_img_path = path_uploads
            else:
                raise FileNotFoundError(f"FATAL: Gambar hasil stego '{filename}' gagal tersimpan.")

        forensic_data = calculate_forensic_metrics(img_path, result_img_path)
        final_psnr = forensic_data['psnr'] if forensic_data else (round(psnr_value, 2) if psnr_value else 0)
        final_ssim = forensic_data['ssim'] if forensic_data else (round(ssim_value, 4) if ssim_value else 0)
        final_mse = forensic_data['mse'] if forensic_data else 0
        hist_data = forensic_data['histogram_data'] if forensic_data else None

        new_entry = MedicalLedger(
            patient_name=request.form.get('patient_name', 'Unknown'),
            patient_id=request.form.get('patient_id', 'REG-001'),
            file_path=filename,
            psnr=final_psnr,
            ssim=final_ssim,
            status='sent',
            hospital_origin=session.get('hospital_name'),
            recipient_id=contact.id,
            hmac_signature=hmac_hash if hmac_hash else "Generated",
            integrity_status="Authentic",
            timestamp=datetime.now(),

            # --- TAMBAHAN BARU: SIMPAN KOORDINAT ROI ---
            roi_x=roi_data['x'] if roi_data else None,
            roi_y=roi_data['y'] if roi_data else None,
            roi_w=roi_data['w'] if roi_data else None,
            roi_h=roi_data['h'] if roi_data else None
            # -------------------------------------------
        )
        db.session.add(new_entry)
        db.session.commit()

        orig_base64 = f"data:image/png;base64,{get_base64(img_path)}"
        stego_base64 = f"data:image/png;base64,{get_base64(result_img_path)}"

        return jsonify({
            "status": "success", "message": "Enkripsi Berhasil",
            "download_url": url_for('download_file', filename=filename),
            "psnr": final_psnr, "ssim": final_ssim, "mse": final_mse, "hmac": hmac_hash,
            "histogram_data": hist_data, "original_url": orig_base64, "stego_url": stego_base64,
            "recipient_name": contact.contact_name, "recipient_public_key": public_key_text,
            "original_hist": hist_data["original"] if (hist_data and "original" in hist_data) else [],
            "stego_hist": hist_data["stego"] if (hist_data and "stego" in hist_data) else []
        })

    except Exception as e:
        import traceback
        traceback.print_exc() 
        return jsonify({"error": f"Gagal Enkripsi: {str(e)}"}), 500
        
    finally:
        try:
            if key_path and os.path.exists(key_path): os.remove(key_path)
            if img_path and os.path.exists(img_path): os.remove(img_path)
            if zip_path and os.path.exists(zip_path): os.remove(zip_path)
        except Exception:
            pass
            

            
@app.route('/api/decode', methods=['POST'])
def decode():
    if 'user_id' not in session:
        return jsonify({"error": "Akses ditolak. Harap login."}), 401

    image = request.files.get('image')
    key_file = request.files.get('key_file')  
    private_key_text_from_vault = request.form.get('private_key_text') 

    if not image or image.filename == '':
        return jsonify({"error": "File citra wajib diunggah"}), 400
    
    has_key_file = key_file is not None and key_file.filename != ''
    has_vault_key = bool(private_key_text_from_vault and private_key_text_from_vault.strip())

    if not has_key_file and not has_vault_key:
        return jsonify({"error": "Private Key tidak ditemukan. Gunakan file atau Brankas."}), 400

    unique_id = str(uuid.uuid4())
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], f'temp_img_{unique_id}.png')
    image.save(img_path)
    key_path = os.path.join(app.config['UPLOAD_FOLDER'], f'temp_key_{unique_id}.pem')

    try:
        raw_private_key = ""
        if has_vault_key:
            raw_private_key = private_key_text_from_vault.strip().replace('\\n', '\n') 
        elif has_key_file:
            raw_private_key = key_file.read().decode('utf-8').strip()

        # --- PERBAIKAN 3: PEM FIXER UNTUK PRIVATE KEY ---
        if "-----BEGIN RSA PRIVATE KEY-----" in raw_private_key:
            header = "-----BEGIN RSA PRIVATE KEY-----"
            footer = "-----END RSA PRIVATE KEY-----"
            body = raw_private_key.replace(header, "").replace(footer, "").strip()
            body = "".join(body.split()) 
            formatted_body = "\n".join([body[i:i+64] for i in range(0, len(body), 64)])
            final_key_content = f"{header}\n{formatted_body}\n{footer}"
        else:
            final_key_content = raw_private_key

        with open(key_path, 'w', encoding='utf-8') as f:
            f.write(final_key_content)

        original_filename = image.filename 
        ref_log = MedicalLedger.query.filter_by(file_path=original_filename, status='sent').first()
        
        origin_name = ref_log.hospital_origin if ref_log else "EKSTERNAL"
        patient_name = ref_log.patient_name if ref_log else "Terverifikasi (Eksternal)"
        patient_id = ref_log.patient_id if ref_log else "EXT-MEDICAL"
        origin_display = ref_log.hospital_origin if ref_log else "Pengirim Eksternal"

        roi_data = None
        
        # Cek apakah gambar ini dulu dikirim pakai ROI (Berdasarkan Database)
        if ref_log and ref_log.roi_w is not None and ref_log.roi_w > 0:
            roi_data = {
                'x': ref_log.roi_x,
                'y': ref_log.roi_y,
                'w': ref_log.roi_w,
                'h': ref_log.roi_h
            }
            print(f"----> [AUTO-ROI AKTIF] Ditemukan di Database: {roi_data}")
            
        else:
            # Fallback (Cadangan): Jika file eksternal/lama, baca dari input form
            roi_x = request.form.get('roi_x')
            roi_y = request.form.get('roi_y')
            roi_w = request.form.get('roi_w')
            roi_h = request.form.get('roi_h')
            
            if roi_x is not None and roi_y is not None and roi_w is not None and roi_h is not None:
                try:
                    roi_data = {
                        'x': int(float(roi_x)),
                        'y': int(float(roi_y)),
                        'w': int(float(roi_w)),
                        'h': int(float(roi_h))
                    }
                except ValueError:
                    roi_data = None
            print(f"----> [MANUAL-ROI AKTIF] Data dari Form: {roi_data}")

        # EKSEKUSI STEGANOGRAFI (stegAES)
        activity = Activity(img_path, "", None, key_path, 'decode', save=True, roi=roi_data, sender=origin_name)
        result = activity.execute()
        
        if isinstance(result, tuple) and len(result) == 2:
            zip_path_result, message_result = result 
        else:
            return jsonify({"error": "Gagal dekripsi. Format gambar tidak dikenal atau Key salah."}), 400
        
        audit_hmac = hashlib.sha256((message_result + app.secret_key).encode()).hexdigest()
        status_integritas = "AUTHENTIC" 

        # --- PENCATATAN LEDGER & RESPONSE ---
        try:
            nama_file_final = original_filename if original_filename else os.path.basename(img_path)

            new_ledger = MedicalLedger(
                patient_name=patient_name,
                patient_id=patient_id,
                file_path=nama_file_final,
                status='decoded', 
                hospital_origin=origin_display, 
                recipient_id=session.get('user_id'),
                hmac_signature=audit_hmac,
                integrity_status=status_integritas,
                timestamp=datetime.now()
            )
            db.session.add(new_ledger)
            db.session.commit()
            
            # Mendapatkan nama file untuk download
            decrypted_filename = os.path.basename(zip_path_result) if zip_path_result and os.path.exists(zip_path_result) else None
        
            return jsonify({
                "status": "success", 
                "patient_id": patient_id, 
                "patient_name": patient_name,
                "message": message_result, 
                "hmac": audit_hmac, 
                "integrity": status_integritas,
                "download_url": url_for('download_file', filename=decrypted_filename)
            })
            
        except Exception as db_e:
            db.session.rollback()
            print(f"DATABASE ERROR: {str(db_e)}")
            # Tetap return sukses dekripsi meskipun simpan ledger gagal
            return jsonify({"status": "success", "message": message_result, "note": "Ledger failed to save"})

    except Exception as e:
        error_msg = str(e)
        print(f"CRITICAL SECURITY AUDIT LOG: {error_msg}")
        
        status_integritas = None
        pesan_frontend = None

        # --- SKENARIO 2: GAMBAR VALID + KUNCI PRIVAT SALAH ---
        if "ERROR_RSA_KEY_IS_WRONG" in error_msg:
            status_integritas = "UNAUTHORIZED"
            pesan_frontend = "Akses Ditolak: Kunci Privat SALAH atau tidak cocok dengan citra pengirim!"

        # --- SKENARIO 3 & 4: CITRA JELAS DIMANIPULASI / RUSAK (TAMPERED) ---
        elif "ERROR_IMAGE_IS_TAMPERED" in error_msg or "INTEGRITY CHECK FAILED" in error_msg or "HMAC" in error_msg:
            status_integritas = "TAMPERED"
            pesan_frontend = "Peringatan Keamanan: Citra Medis Telah Dimanipulasi secara Ilegal (Tampered / Struktur Data Rusak)!"
            
        # --- SKENARIO FILE BUKAN MEDSTEGANO ---
        elif "bukan gambar steganografi" in error_msg.lower():
            status_integritas = "INVALID FORMAT"
            pesan_frontend = "File Ditolak: Citra ini tidak memiliki segel keamanan MedStegano."
        
        # --- SIMPAN LAPORAN AUDIT KE MEDICAL LEDGER (DATABASE) ---
        if status_integritas:
            try:
                original_filename = image.filename if image else "Unknown_File.png"
                tampered_ledger = MedicalLedger(
                    patient_name="Akses Ditolak / Terkorupsi",
                    patient_id="ERROR-SECURITY",
                    file_path=original_filename,
                    status='decoded', 
                    hospital_origin="Sistem Keamanan", 
                    recipient_id=session.get('user_id'),
                    hmac_signature="Mismatch / Invalid",
                    integrity_status=status_integritas, 
                    timestamp=datetime.now()
                )
                db.session.add(tampered_ledger)
                db.session.commit()
            except Exception as db_e:
                db.session.rollback()
                print(f"Gagal mencatat audit log ke DB: {str(db_e)}")
                
            return jsonify({"error": pesan_frontend}), 400

        return jsonify({"error": f"Gagal Sistem: {error_msg}"}), 500
        

    finally:
        if 'key_path' in locals() and os.path.exists(key_path): 
            os.remove(key_path)
        if 'img_path' in locals() and os.path.exists(img_path): 
            os.remove(img_path)
        
# --- 4. DOWNLOAD HANDLER ---
@app.route('/download/<filename>')
def download_file(filename):
    # Mencari file di folder uploads
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=True)

# ==========================================
# FITUR AUTHENTICATION & PROFILE (NEW)
# ==========================================
@app.route('/api/register', methods=['POST'])
def register_account():
    username = request.form.get('username')
    password = request.form.get('password')
    fullname = request.form.get('fullname')
    medical_id = request.form.get('medical_id')
    # TAMBAHKAN INI: Tangkap nama instansi/RS dari form
    hospital = request.form.get('hospital_name') 
    role = request.form.get('role', 'Medical Forensics')
    
    if Account.query.filter_by(username=username).first():
        return jsonify({"status": "error", "message": "Username sudah terdaftar!"}), 400
        
    hashed_password = generate_password_hash(password)
    new_acc = Account(
        username=username, 
        password_hash=hashed_password,
        fullname=fullname,
        medical_id=medical_id,
        hospital_name=hospital, # PASTIKAN INI DISIMPAN
        role=role,
        encrypted_keystore=None
    )
    
    db.session.add(new_acc)
    db.session.commit()
    
    return jsonify({"status": "success", "message": f"Akun {hospital} berhasil dibuat! Silakan Login."})
    
@app.route('/api/login', methods=['POST'])
def login_account():
    username = request.form.get('username')
    password = request.form.get('password')
    
    acc = Account.query.filter_by(username=username).first()
    
    if acc and check_password_hash(acc.password_hash, password):
        # 1. Simpan data identitas dasar
        session['user_id'] = acc.id
        session['username'] = acc.username
        session['role'] = acc.role
        
        # 2. Simpan Nama Lengkap Dokter (Gunakan full_name agar sinkron dengan JS)
        # Pastikan di database Anda kolomnya memang 'fullname'
        session['full_name'] = getattr(acc, 'fullname', acc.username)
        
        # 3. Simpan Nama Rumah Sakit
        session['hospital_name'] = getattr(acc, 'hospital_name', 'RSUD Pusat Informasi')
        
        return jsonify({
            "status": "success", 
            "message": f"Otentikasi Berhasil! Selamat datang, {session['full_name']}"
        })
    
    return jsonify({"status": "error", "message": "Kredensial tidak valid!"}), 401
    
@app.route('/api/auth/status', methods=['GET'])
def auth_status():
    if 'user_id' in session:
        # Panggil data dari tabel Account sesuai user yang sedang login
        user = Account.query.get(session['user_id']) 
        
        # Cek apakah user ditemukan di database
        if user:
            encrypted_data = getattr(user, 'encrypted_keystore', None)
            return jsonify({
                "status": "success", 
                "data": {
                    "username": user.username,
                    # Tetap menggunakan logika Anda: ambil fullname jika ada, jika tidak pakai username
                    "full_name": user.fullname if user.fullname else user.username,
                    "role": user.role,
                    "hospital_name": user.hospital_name if user.hospital_name else 'RS Belum Terdaftar',
                    # --- SINKRONISASI OPSI B ---
                    "has_keystore": bool(encrypted_data),
                    "keystore_data": encrypted_data
                }
            })
            
    return jsonify({"status": "error", "message": "Not logged in"}), 401
    
@app.route('/api/auth/logout', methods=['POST'])
def logout():
    session.clear() # Menghapus semua data session (username, role, hospital_name)
    return jsonify({"status": "success", "message": "Logged out"})


with app.app_context():
    db.create_all()
    print("Database & Tables created successfully!")


if __name__ == '__main__':
    # Berjalan di port 5000
    app.run(debug=True, host='0.0.0.0', port=5000)