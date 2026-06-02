print("LOADED STEGAES FROM:", __file__)
import argparse
import cv2
import numpy as np
import math
from skimage.metrics import structural_similarity as compare_ssim
from Crypto.Cipher import AES
import os
from tqdm import tqdm
import secrets
from Crypto.Random import get_random_bytes
import base64
from hmac_utils import generate_hmac, verify_hmac
import shutil
from Crypto.PublicKey import RSA
from Crypto.Cipher import PKCS1_OAEP
import hashlib  # Ditambahkan untuk audit integritas independen

MAGIC_HEADER = b'STEG_RS2'  # Penanda versi Hybrid


class AESCipher:
    def __init__(self, key):
        if len(key) != 64:
            raise ValueError("Key must be 64 hexadecimal characters (32 bytes).")
        self.key = bytes.fromhex(key)

    def encrypt(self, msg):
        msg = msg.encode('utf-8')
        padded_msg = self._pad(msg)
        iv = get_random_bytes(16)
        cipher = AES.new(self.key, AES.MODE_CBC, iv)
        return iv + cipher.encrypt(padded_msg)

    def decrypt(self, cipher_text):
        if len(cipher_text) < 16:
            raise ValueError("Ciphertext too short.")

        iv = cipher_text[:16]
        cipher = AES.new(self.key, AES.MODE_CBC, iv)
        decrypted_msg = cipher.decrypt(cipher_text[16:])
        try:
            unpadded_msg = self._unpad(decrypted_msg).decode('utf-8')
        except (UnicodeDecodeError, ValueError):
            raise ValueError("Incorrect decryption key or corrupted data.")
        return unpadded_msg

    def encrypt_bytes(self, data):
        padded_data = self._pad(data)
        iv = get_random_bytes(16)
        cipher = AES.new(self.key, AES.MODE_CBC, iv)
        return iv + cipher.encrypt(padded_data)

    def decrypt_bytes(self, cipher_text):
        if len(cipher_text) < 16:
            raise ValueError("Ciphertext too short.")

        iv = cipher_text[:16]
        cipher = AES.new(self.key, AES.MODE_CBC, iv)
        decrypted_data = cipher.decrypt(cipher_text[16:])
        try:
            return self._unpad(decrypted_data)
        except ValueError:
            raise ValueError("Incorrect decryption key or corrupted data.")

    def _pad(self, msg):
        padding_len = 16 - (len(msg) % 16)
        return msg + bytes([padding_len] * padding_len)

    def _unpad(self, msg):
        padding_len = msg[-1]
        if padding_len < 1 or padding_len > 16:
            raise ValueError("Incorrect padding.")
        if msg[-padding_len:] != bytes([padding_len]) * padding_len:
            raise ValueError("Invalid PKCS7 padding.")
        return msg[:-padding_len]


class LSB:
    MAX_BIT_LENGTH = 32

    def __init__(self, img, roi=None):
        self.image = img
        self.roi = roi
        self.cur_x, self.cur_y, self.cur_channel = 0, 0, 0
        self.size_x, self.size_y, self.size_channel = img.shape

        # =================================================================
        # TAMBAHKAN BLOK LOG UNTUK GAMBAR 4.2 DI SINI
        # =================================================================
        total_capacity_bytes = (self.size_x * self.size_y * self.size_channel) // 8
        print("\n" + "="*65)
        print("[SYSTEM LOG] MEMULAI INISIALISASI ALOKASI MEMORI LSB...")
        print(f"[SYSTEM LOG] Dimensi Citra Wadah        : {self.size_y} x {self.size_x} px ({self.size_channel} Channels)")
        print(f"[SYSTEM LOG] Kapasitas Teoretis Maksimum: {total_capacity_bytes:,} Bytes")

        if self.roi and self.roi.get('w', 0) > 0:
            rx, ry, rw, rh = self.roi['x'], self.roi['y'], self.roi['w'], self.roi['h']
            roi_bits = rw * rh * self.size_channel
            roi_bytes = roi_bits // 8
            effective_capacity = total_capacity_bytes - roi_bytes
            
            print(f"[SYSTEM LOG] Proteksi Region of Interest (ROI) AKTIF!")
            print(f"[SYSTEM LOG] Koordinat ROI Terpilih     : x={rx}, y={ry}, w={rw}, h={rh}")
            print(f"[SYSTEM LOG] Ukuran Array Terproteksi   : {rw} x {rh} px ({roi_bits:,} bits)")
            print(f"[SYSTEM LOG] Pengurangan Alokasi Payload: -{roi_bytes:,} Bytes")
            print(f"[SYSTEM LOG] Kapasitas Efektif Baru     : {effective_capacity:,} Bytes")
        else:
            print("[SYSTEM LOG] Proteksi Region of Interest (ROI) NON-AKTIF")
        print("="*65 + "\n")
        # =================================================================

        if self.roi and self.roi.get('w', 0) > 0:
            rx, ry, rw, rh = self.roi['x'], self.roi['y'], self.roi['w'], self.roi['h']
            if ry <= self.cur_x < (ry + rh) and rx <= self.cur_y < (rx + rw):
                self.cur_channel = -1
                self.next()

    def put_bit(self, bit):
        v = self.image[self.cur_x, self.cur_y][self.cur_channel]
        binaryV = bin(v)[2:].zfill(8)
        if binaryV[-1] != bit:
            binaryV = binaryV[:-1] + bit
        self.image[self.cur_x, self.cur_y][self.cur_channel] = int(binaryV, 2)
        self.next()

    def put_bits(self, bits):
        for bit in bits:
            self.put_bit(bit)

    def next(self):
        while True:
            if self.cur_channel < self.size_channel - 1:
                self.cur_channel += 1
            elif self.cur_y < self.size_y - 1:
                self.cur_channel = 0
                self.cur_y += 1
            elif self.cur_x < self.size_x - 1:
                self.cur_channel = 0
                self.cur_y = 0
                self.cur_x += 1
            else:
                raise Exception("Kapasitas gambar habis!")

            if self.roi and self.roi.get('w', 0) > 0:
                rx, ry, rw, rh = self.roi['x'], self.roi['y'], self.roi['w'], self.roi['h']
                if ry <= self.cur_x < (ry + rh) and rx <= self.cur_y < (rx + rw):
                    continue 
            break

    def read_bit(self):
        v = self.image[self.cur_x, self.cur_y][self.cur_channel]
        return bin(v)[-1]

    def read_bits(self, length):
        bits = ''
        for _ in range(length):
            bits += self.read_bit()
            self.next()
        return bits

    def embed(self, data):
        data_length = len(data).to_bytes(8, 'big')
        capacity_bits = self.size_x * self.size_y * self.size_channel
        capacity_bytes = capacity_bits // 8

        if len(data) + 8 > capacity_bytes:
            raise ValueError("Image too small to embed data.")

        for byte in data_length:
            self.put_bits(bin(byte)[2:].zfill(8))

        for chunk in tqdm(range(0, len(data), self.MAX_BIT_LENGTH), desc="Embedding", ncols=70):
            for b in data[chunk:chunk + self.MAX_BIT_LENGTH]:
                self.put_bits(bin(b)[2:].zfill(8))

    def extract(self):
        data_length_bits = self.read_bits(64)
        data_length = int(data_length_bits, 2)
        extracted_data = bytearray() 

        for _ in tqdm(range(data_length), desc="Extracting", ncols=70):
            byte_bits = self.read_bits(8)
            extracted_data.append(int(byte_bits, 2))

        return bytes(extracted_data)

    def save(self, dstPath):
        cv2.imwrite(dstPath, self.image, [cv2.IMWRITE_PNG_COMPRESSION, 0])


class Activity:
    def __init__(self, image_path, message, zip_file_path, rsa_key_path, action, save, roi=None, sender="SENDER", receiver="RECEIVER"):
        self.image_path = image_path
        self.message = message if message else ""
        self.zip_file_path = zip_file_path
        self.rsa_key_path = rsa_key_path
        self.action = action
        self.save = save
        self.roi = roi
        self.sender = sender
        self.receiver = receiver

    def encode(self):
        print("Memulai proses Encode Hybrid...")
        
        aes_key_bytes = get_random_bytes(32)
        cipher = AESCipher(aes_key_bytes.hex())

        cipher_text = cipher.encrypt(self.message) if self.message else b''
        
        encrypted_zip = b''
        if self.zip_file_path:
            with open(self.zip_file_path, 'rb') as f:
                encrypted_zip = cipher.encrypt_bytes(f.read())

        payload_data = (
            len(cipher_text).to_bytes(8, 'big') +
            cipher_text +
            len(encrypted_zip).to_bytes(8, 'big') +
            encrypted_zip
        )

        hmac_value = generate_hmac(payload_data, aes_key_bytes)

        if os.path.exists(self.rsa_key_path):
            key_data = open(self.rsa_key_path).read()
        else:
            key_data = self.rsa_key_path

        recipient_key = RSA.import_key(key_data)
        rsa_cipher = PKCS1_OAEP.new(recipient_key)
        encrypted_aes_key = rsa_cipher.encrypt(aes_key_bytes)

        # SUSUN DATA INTI YANG AKAN DI-HASH
        core_data = (
            len(encrypted_aes_key).to_bytes(4, 'big') +
            encrypted_aes_key +
            hmac_value +
            payload_data
        )

        # HITUNG CHECKSUM UNTUK DETEKSI TAMPERING MANDIRI
        checksum = hashlib.sha256(core_data).digest()  # 32 Bytes

        # GABUNGKAN SEMUANYA
        combined_data = (
            MAGIC_HEADER +
            checksum +
            core_data
        )

        image = cv2.imread(self.image_path)
        if image is None:
            raise ValueError("Gambar tidak ditemukan.")

        capacity_bytes = (image.shape[0] * image.shape[1] * image.shape[2]) // 8
        if len(combined_data) + 8 > capacity_bytes:
            raise ValueError("Kapasitas gambar tidak cukup untuk menampung data medis ini.")

        obj = LSB(image, roi=self.roi)
        obj.embed(combined_data)

        base_dir, original_filename = os.path.split(self.image_path)
        encoded_image_path = os.path.join(base_dir, self.get_unique_filename(original_filename))
        
        obj.save(encoded_image_path)
        print("Sukses! Citra berhasil disimpan di:", encoded_image_path)

        import time
        time.sleep(0.5)

        if not os.path.exists(encoded_image_path):
             return encoded_image_path, 0.0, 0.0, hmac_value.hex()

        original_img = cv2.imread(self.image_path)
        stego_img = cv2.imread(encoded_image_path)

        if original_img is None or stego_img is None:
            print("[WARNING] Metrik tidak bisa dihitung karena gambar gagal dibaca.")
            return encoded_image_path, 0.0, 0.0, hmac_value.hex()

        try:
            orig_f = original_img.astype(np.float64)
            steg_f = stego_img.astype(np.float64)
            mse = np.mean((orig_f - steg_f) ** 2)
            if mse == 0:
                psnr_val = 100.0
            else:
                psnr_val = 20 * math.log10(255.0 / math.sqrt(mse))
            ssim_val = compare_ssim(original_img, stego_img, channel_axis=2)
        except Exception as e:
            print(f"Gagal menghitung PSNR/SSIM: {e}")
            psnr_val, ssim_val = 0.0, 0.0

        hmac_hex = hmac_value.hex()
        return encoded_image_path, round(psnr_val, 2), round(ssim_val, 4), hmac_hex

    def decode(self):
        print("Memulai proses Decode Hybrid...")
        encoded_image = cv2.imread(self.image_path)
        if encoded_image is None:
            raise ValueError("Gambar tidak ditemukan.")

        obj = LSB(encoded_image, roi=self.roi)
        try:
            combined_data = obj.extract()
        except Exception:
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")

        # 1. VERIFIKASI HEADER SENDER
        if len(combined_data) < 8 or combined_data[:8] != MAGIC_HEADER:
            raise ValueError("Ini bukan gambar steganografi dari sistem ini.")

        # 2. AUDIT INTEGRITAS MANDIRI (CHECKSUM ANTI-TAMPERING)
        offset = 8
        if len(combined_data) < offset + 32:
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        checksum_stored = combined_data[offset:offset+32]
        offset += 32
        core_data = combined_data[offset:]

        # Hitung ulang SHA-256 dari core_data
        checksum_calculated = hashlib.sha256(core_data).digest()
        if checksum_stored != checksum_calculated:
            # Jika hash berubah walau hanya 1 bit piksel, dipastikan gambar hasil tampering!
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")

        # 3. EKSTRAK KUNCI AES TERENKRIPSI RSA
        c_offset = 0
        if len(core_data) < c_offset + 4:
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        enc_aes_key_len = int.from_bytes(core_data[c_offset:c_offset+4], 'big')
        c_offset += 4
        
        if enc_aes_key_len != 256 or (c_offset + enc_aes_key_len > len(core_data)):
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")

        encrypted_aes_key = core_data[c_offset:c_offset+enc_aes_key_len]
        c_offset += enc_aes_key_len

        # 4. DEKRIPSI KUNCI AES MENGGUNAKAN RSA PRIVATE KEY
        try:
            key_path = open(self.rsa_key_path).read() if os.path.exists(self.rsa_key_path) else self.rsa_key_path
            private_key = RSA.import_key(key_path)
            rsa_cipher = PKCS1_OAEP.new(private_key)
        except Exception:
            raise ValueError("ERROR_RSA_KEY_FILE_INVALID")

        try:
            aes_key_bytes = rsa_cipher.decrypt(encrypted_aes_key)
        except (ValueError, TypeError):
            # Karena Checksum SHA-256 di atas lolos, berarti gambar 100% UTUH.
            # Kegagalan di sini murni karena KUNCI PRIVAT USER SALAH!
            raise ValueError("ERROR_RSA_KEY_IS_WRONG")
            
        cipher = AESCipher(aes_key_bytes.hex())
        
        # 5. EKSTRAK HMAC DAN PAYLOAD UTAMA
        if c_offset + 32 > len(core_data):
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        hmac_stored = core_data[c_offset:c_offset+32]
        c_offset += 32
        payload_data = core_data[c_offset:]

        # 6. VERIFIKASI HMAC SECURITY
        if not verify_hmac(payload_data, aes_key_bytes, hmac_stored):
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")

        # 7. PEMISAHAN DAN DEKRIPSI DATA DATA MEDIS
        p_offset = 0
        if len(payload_data) < 8:
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        cipher_text_len = int.from_bytes(payload_data[p_offset:p_offset+8], 'big')
        p_offset += 8
        
        if p_offset + cipher_text_len > len(payload_data):
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        cipher_text = payload_data[p_offset:p_offset+cipher_text_len]
        p_offset += cipher_text_len

        if p_offset + 8 > len(payload_data):
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        zip_len = int.from_bytes(payload_data[p_offset:p_offset+8], 'big')
        p_offset += 8
        
        if p_offset + zip_len > len(payload_data):
            raise ValueError("ERROR_IMAGE_IS_TAMPERED")
            
        encrypted_zip = payload_data[p_offset:p_offset+zip_len]

        decrypted_message = cipher.decrypt(cipher_text) if cipher_text_len > 0 else "Tidak ada pesan teks."
        target_dir = os.path.dirname(self.image_path)
        txt_name = self.get_unique_filename("diagnosis.txt") 
        output_path = os.path.join(target_dir, txt_name)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(decrypted_message)

        if zip_len > 0:
            decrypted_zip = cipher.decrypt_bytes(encrypted_zip)
            zip_name = self.get_unique_filename("medical_records.zip")
            zip_full_path = os.path.join(target_dir, zip_name)
            with open(zip_full_path, 'wb') as f:
                f.write(decrypted_zip)
            output_path = zip_full_path
        
        return output_path, decrypted_message

    def execute(self):
        if self.action == "encode":
             return self.encode()
        elif self.action == "decode":
            return self.decode()

    def get_unique_filename(self, original_filename):
        import datetime
        import re 

        target_dir = os.path.dirname(self.image_path)
        name, ext_original = os.path.splitext(original_filename)
        
        if self.action == "encode":
            ext = ".png"
        else:
            ext = ext_original
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    
        safe_sender = re.sub(r'[\\/*?:"<>|]', "", self.sender)
        safe_receiver = re.sub(r'[\\/*?:"<>|]', "", self.receiver)
        
        s = safe_sender.replace(" ", "-")
        r = safe_receiver.replace(" ", "-")
        
        if self.action == "encode":
            new_filename = f"STEGO_FROM-{s}_TO-{r}_{timestamp}{ext}"
        else:
            new_filename = f"DECODED_FROM-{s}_{timestamp}{ext}"
        
        final_name = new_filename
        count = 1
        while os.path.exists(os.path.join(target_dir, final_name)):
            name_part, ext_part = os.path.splitext(new_filename)
            final_name = f"{name_part}_{count}{ext_part}"
            count += 1
            
        return final_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AES + Steganography")
    parser.add_argument("action", choices=["encode", "decode"])
    parser.add_argument("--zip", dest="zip_file_path")
    parser.add_argument("--message")
    parser.add_argument("--image")
    parser.add_argument("--key")
    parser.add_argument("--save", action="store_true")

    args = parser.parse_args()

    app = Activity(args.image, args.message,
                   args.zip_file_path, args.key,
                   args.action, args.save,
                   roi=None)
    
    try:
        app.execute()
    except Exception as e:
        print("An error occurred:", str(e))