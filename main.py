import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from tkinter import filedialog
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from skimage.metrics import structural_similarity as ssim
import datetime

class RDHProcessor:
    def __init__(self):
        self.private_key = ec.generate_private_key(ec.SECP256R1())
        self.public_key = self.private_key.public_key()

    def get_signature(self, image_array):
        digest = hashes.Hash(hashes.SHA256())
        digest.update(image_array.tobytes())
        return self.private_key.sign(digest.finalize(), ec.ECDSA(hashes.SHA256()))

    def find_peak_zero(self, img):
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        peak = int(np.argmax(hist))
        zero_candidates = np.where(hist == 0)[0]
        zero = zero_candidates[np.argmin(np.abs(zero_candidates - peak))] if len(zero_candidates) > 0 else int(np.argmin(hist))
        return peak, zero

    def embed(self, img, signature):
        bits = ''.join(format(byte, '08b') for byte in signature)
        peak, zero = self.find_peak_zero(img)
        stego_img = img.copy().astype(np.int16)
        
        if peak < zero:
            stego_img[(stego_img > peak) & (stego_img < zero)] += 1
        else:
            stego_img[(stego_img < peak) & (stego_img > zero)] -= 1
            
        peak_coords = np.argwhere(img == peak)
        for i, bit in enumerate(bits):
            if i >= len(peak_coords): break
            r, c = peak_coords[i]
            stego_img[r, c] = (peak + 1 if peak < zero else peak - 1) if bit == '1' else peak
        
        return stego_img.astype(np.uint8), peak, zero, len(bits)

    def extract_and_restore(self, stego_img, peak, zero, bit_len):
        restored_img = stego_img.copy().astype(np.int16)
        extracted_bits = ""
        count = 0
        for r in range(stego_img.shape[0]):
            for c in range(stego_img.shape[1]):
                if count < bit_len:
                    val = stego_img[r, c]
                    if val == peak:
                        extracted_bits += "0"; count += 1
                    elif (peak < zero and val == peak + 1) or (peak > zero and val == peak - 1):
                        extracted_bits += "1"; count += 1
        
        if peak < zero:
            restored_img[(restored_img > peak) & (restored_img <= zero)] -= 1
        else:
            restored_img[(restored_img < peak) & (restored_img >= zero)] += 1
            
        sig_bytes = bytes(int(extracted_bits[i:i+8], 2) for i in range(0, len(extracted_bits), 8))
        return restored_img.astype(np.uint8), sig_bytes

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("MediSign RDH - Medical Image Integrity System")
        self.geometry("1300x800")
        self.processor = RDHProcessor()
        self._setup_ui()

    def _setup_ui(self):
        self.grid_columnconfigure((0, 1, 2), weight=1, uniform="cols")
        self.grid_rowconfigure(0, weight=4)
        self.grid_rowconfigure(1, weight=1)

        # UI Styles
        h_font = ctk.CTkFont(size=16, weight="bold")
        m_font = ctk.CTkFont(size=12)

        # Panels
        self.frames = [ctk.CTkFrame(self) for _ in range(3)]
        titles = ["1. Citra Asli", "2. Citra Stego", "3. Citra Restorasi"]
        
        for i, frame in enumerate(self.frames):
            frame.grid(row=0, column=i, padx=10, pady=10, sticky="nsew")
            ctk.CTkLabel(frame, text=titles[i], font=h_font).pack(pady=10)

        # Image Labels
        self.lbl_orig = self._create_img_placeholder(self.frames[0])
        self.lbl_stego = self._create_img_placeholder(self.frames[1])
        self.lbl_resto = self._create_img_placeholder(self.frames[2])

        # Metrics Labels
        self.m_stego = self._create_metric_panel(self.frames[1], m_font)
        self.m_resto = self._create_metric_panel(self.frames[2], m_font)

        # Buttons
        self.btn_load = ctk.CTkButton(self.frames[0], text="Muat Citra", command=self.load_image).pack(pady=10)
        self.btn_embed = ctk.CTkButton(self.frames[1], text="Embed Data", command=self.do_embed, state="disabled")
        self.btn_embed.pack(pady=10)
        self.btn_verify = ctk.CTkButton(self.frames[2], text="Verifikasi", command=self.do_verify, state="disabled")
        self.btn_verify.pack(pady=10)

        # Log
        self.logbox = ctk.CTkTextbox(self, height=150)
        self.logbox.grid(row=1, column=0, columnspan=3, padx=10, pady=10, sticky="nsew")

    def _create_img_placeholder(self, parent):
        lbl = ctk.CTkLabel(parent, text="Kosong", fg_color="gray20", corner_radius=8)
        lbl.pack(expand=True, fill="both", padx=10, pady=5)
        return lbl

    def _create_metric_panel(self, parent, font):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="x", padx=20)
        labels = {
            'psnr': ctk.CTkLabel(f, text="PSNR: -", font=font, anchor="w"),
            'mse': ctk.CTkLabel(f, text="MSE: -", font=font, anchor="w"),
            'ssim': ctk.CTkLabel(f, text="SSIM: -", font=font, anchor="w")
        }
        for l in labels.values(): l.pack(fill="x")
        return labels

    def log(self, msg):
        self.logbox.insert("end", f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}\n")
        self.logbox.see("end")

    def calc_metrics(self, orig, comp):
        mse = np.mean((orig.astype(float) - comp.astype(float)) ** 2)
        psnr = 100.0 if mse == 0 else 20 * np.log10(255.0 / np.sqrt(mse))
        s_val = ssim(orig, comp, data_range=255)
        return mse, psnr, s_val

    def load_image(self):
        path = filedialog.askopenfilename()
        if path:
            self.orig_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            self._display(self.orig_img, self.lbl_orig)
            self.btn_embed.configure(state="normal")
            self.log("Citra dimuat.")

    def _display(self, img, lbl):
        img_pil = Image.fromarray(cv2.resize(img, (350, 350)))
        img_tk = ImageTk.PhotoImage(img_pil)
        lbl.configure(image=img_tk, text="")
        lbl.image = img_tk

    def do_embed(self):
        sig = self.processor.get_signature(self.orig_img)
        self.stego_img, p, z, blen = self.processor.embed(self.orig_img, sig)
        self.meta = {'p': p, 'z': z, 'blen': blen}
        
        mse, psnr, s_val = self.calc_metrics(self.orig_img, self.stego_img)
        self.m_stego['psnr'].configure(text=f"PSNR: {psnr:.2f} dB")
        self.m_stego['mse'].configure(text=f"MSE: {mse:.4f}")
        self.m_stego['ssim'].configure(text=f"SSIM: {s_val:.4f}")
        
        self._display(self.stego_img, self.lbl_stego)
        self.btn_verify.configure(state="normal")
        self.log("Embedding selesai.")

    def do_verify(self):
        restored, sig_ex = self.processor.extract_and_restore(self.stego_img, self.meta['p'], self.meta['z'], self.meta['blen'])
        
        mse, psnr, s_val = self.calc_metrics(self.orig_img, restored)
        self.m_resto['psnr'].configure(text=f"PSNR: {'INF' if psnr==100 else f'{psnr:.2f}'} dB")
        self.m_resto['mse'].configure(text=f"MSE: {mse:.4f}")
        self.m_resto['ssim'].configure(text=f"SSIM: {s_val:.4f}")
        
        try:
            digest = hashes.Hash(hashes.SHA256())
            digest.update(restored.tobytes())
            self.processor.public_key.verify(sig_ex, digest.finalize(), ec.ECDSA(hashes.SHA256()))
            self.log("VERIFIKASI SUKSES: Otentik & Sempurna.")
        except:
            self.log("VERIFIKASI GAGAL: Tanda tangan tidak valid!")
            
        self._display(restored, self.lbl_resto)

if __name__ == "__main__":
    App().mainloop()