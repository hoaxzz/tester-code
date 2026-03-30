import numpy as np
from sklearn.model_selection import train_test_split
import os

# ==============================
# KONFIGURASI
# ==============================
# Path ke file .npy (sesuaikan dengan struktur data Anda)
EEG_256_PATH = r"C:\Users\akip\Desktop\code tesis\data\dataset\EEG_256.npy"
EEG_512_PATH = r"C:\Users\akip\Desktop\code tesis\data\dataset\EEG_512.npy"
EOG_PATH = r"C:\Users\akip\Desktop\code tesis\data\dataset\EOG.npy"
EMG_PATH = r"C:\Users\akip\Desktop\code tesis\data\dataset\EMG.npy"

# Parameter (sesuai paper)
SAMPLING_RATE = {
    'eeg_256': 256,
    'eeg_512': 512,
    'eog': 256,
    'emg': 512
}
EPOCH_LEN = {
    256: 512,   # 2 detik * 256 Hz
    512: 1024   # 2 detik * 512 Hz
}
SNR_DB_LIST = list(range(-7, 3))          # -7 dB sampai +2 dB
N_SAMPLES_PER_SNR = 5000                  # jumlah sampel per SNR
TEST_SIZE = 0.2
RANDOM_SEED = 42

# ==============================
# FUNGSI BANTU
# ==============================
def load_npy_files():
    """Memuat clean EEG (dua frekuensi) dan artefak."""
    eeg_256 = np.load(EEG_256_PATH)
    eeg_512 = np.load(EEG_512_PATH)
    eog = np.load(EOG_PATH)
    emg = np.load(EMG_PATH)
    
    print(f"EEG 256 Hz shape: {eeg_256.shape}")
    print(f"EEG 512 Hz shape: {eeg_512.shape}")
    print(f"EOG shape: {eog.shape}")
    print(f"EMG shape: {emg.shape}")
    
    # Validasi panjang epoch
    assert eeg_256.shape[1] == EPOCH_LEN[256], f"EEG 256 Hz harus punya panjang {EPOCH_LEN[256]}"
    assert eeg_512.shape[1] == EPOCH_LEN[512], f"EEG 512 Hz harus punya panjang {EPOCH_LEN[512]}"
    assert eog.shape[1] == EPOCH_LEN[256], f"EOG harus punya panjang {EPOCH_LEN[256]}"
    assert emg.shape[1] == EPOCH_LEN[512], f"EMG harus punya panjang {EPOCH_LEN[512]}"
    
    return eeg_256, eeg_512, eog, emg

def compute_alpha(signal, artifact, snr_db):
    """Hitung alpha sehingga SNR = snr_db (dB)."""
    power_signal = np.var(signal)
    power_artifact = np.var(artifact)
    target_snr_linear = 10 ** (snr_db / 10)
    alpha = np.sqrt(power_signal / (power_artifact * target_snr_linear))
    return alpha

def generate_mixtures(clean_signals, artifact_signals, snr_list, n_per_snr, fs_clean, fs_artifact):
    """
    Membuat campuran sinyal.
    clean_signals: array (n_clean, time_clean)
    artifact_signals: array (n_artifact, time_artifact)
    fs_clean, fs_artifact: frekuensi sampling (Hz)
    Asumsi: panjang epoch clean dan artifact sudah sesuai dengan sampling masing-masing (2 detik).
    """
    n_clean = len(clean_signals)
    n_artifact = len(artifact_signals)
    time_len = clean_signals.shape[1]  # panjang clean (harus sama dengan panjang artifact setelah penyesuaian)
    
    X_list, y_list, snr_list_out = [], [], []
    
    for snr in snr_list:
        for _ in range(n_per_snr):
            idx_clean = np.random.randint(0, n_clean)
            idx_artifact = np.random.randint(0, n_artifact)
            
            clean = clean_signals[idx_clean]
            artifact = artifact_signals[idx_artifact]
            
            # Potong artifact jika lebih panjang (misal clean lebih pendek)
            if len(clean) != len(artifact):
                min_len = min(len(clean), len(artifact))
                clean = clean[:min_len]
                artifact = artifact[:min_len]
            
            alpha = compute_alpha(clean, artifact, snr)
            contaminated = clean + alpha * artifact
            
            X_list.append(contaminated)
            y_list.append(clean)
            snr_list_out.append(snr)
    
    X = np.array(X_list)
    y = np.array(y_list)
    snr_labels = np.array(snr_list_out)
    return X, y, snr_labels

def band_decomposition(signal, fs, bands=None):
    """
    Dekomposisi sinyal menjadi 6 pita frekuensi (sesuai paper).
    Mengembalikan array (6, time).
    """
    if bands is None:
        # Pita: Delta, Theta, Alpha, Beta, Gamma, High (50 - fs/2)
        bands = [(0, 4), (4, 8), (8, 13), (13, 30), (30, 50), (50, fs/2)]
    
    n = len(signal)
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1/fs)
    
    bands_time = []
    for (low, high) in bands:
        mask = (freqs >= low) & (freqs < high)
        fft_masked = fft_vals * mask
        band_signal = np.fft.irfft(fft_masked, n=n)
        bands_time.append(band_signal)
    
    return np.array(bands_time)  # shape (6, time)

def create_multiband_dataset(X, fs):
    """
    Mengubah dataset 1-channel menjadi multi-band (6 channel).
    X: array (n_samples, time)
    Mengembalikan X_bands: array (n_samples, 6, time)
    """
    X_bands = []
    for i in range(len(X)):
        bands = band_decomposition(X[i], fs)
        X_bands.append(bands)
    return np.array(X_bands)

def split_dataset(X, y, snr_labels, test_size, random_state):
    """Split dengan stratifikasi berdasarkan SNR."""
    X_train, X_test, y_train, y_test, snr_train, snr_test = train_test_split(
        X, y, snr_labels, test_size=test_size, stratify=snr_labels, random_state=random_state
    )
    return (X_train, y_train, snr_train), (X_test, y_test, snr_test)

def save_dataset(save_dir, name, X_train, y_train, snr_train, X_test, y_test, snr_test):
    """Simpan dataset train/test ke file .npz."""
    os.makedirs(save_dir, exist_ok=True)
    np.savez(os.path.join(save_dir, f"{name}_train.npz"),
             X=X_train, y=y_train, snr=snr_train)
    np.savez(os.path.join(save_dir, f"{name}_test.npz"),
             X=X_test, y=y_test, snr=snr_test)
    print(f"Dataset {name} disimpan di {save_dir}")

# ==============================
# MAIN
# ==============================
def main():
    np.random.seed(RANDOM_SEED)
    
    # 1. Muat data
    eeg_256, eeg_512, eog, emg = load_npy_files()
    
    # 2. Buat dataset campuran 1-channel untuk EOG dan EMG
    print("\nMembuat dataset EOG (1-channel)...")
    X_eog_1ch, y_eog_1ch, snr_eog = generate_mixtures(
        clean_signals=eeg_256,
        artifact_signals=eog,
        snr_list=SNR_DB_LIST,
        n_per_snr=N_SAMPLES_PER_SNR,
        fs_clean=SAMPLING_RATE['eeg_256'],
        fs_artifact=SAMPLING_RATE['eog']
    )
    print(f"EOG 1-channel shape: {X_eog_1ch.shape}")
    
    print("\nMembuat dataset EMG (1-channel)...")
    X_emg_1ch, y_emg_1ch, snr_emg = generate_mixtures(
        clean_signals=eeg_512,
        artifact_signals=emg,
        snr_list=SNR_DB_LIST,
        n_per_snr=N_SAMPLES_PER_SNR,
        fs_clean=SAMPLING_RATE['eeg_512'],
        fs_artifact=SAMPLING_RATE['emg']
    )
    print(f"EMG 1-channel shape: {X_emg_1ch.shape}")
    
    # 3. Split data 1-channel (untuk baseline full-signal)
    train_eog_1ch, test_eog_1ch = split_dataset(
        X_eog_1ch, y_eog_1ch, snr_eog, TEST_SIZE, RANDOM_SEED
    )
    train_emg_1ch, test_emg_1ch = split_dataset(
        X_emg_1ch, y_emg_1ch, snr_emg, TEST_SIZE, RANDOM_SEED
    )
    
    # 4. Simpan dataset 1-channel (opsional, untuk baseline)
    save_dir = "dataset_band2cleanformer"
    save_dataset(save_dir, "eog_1ch",
                 train_eog_1ch[0], train_eog_1ch[1], train_eog_1ch[2],
                 test_eog_1ch[0], test_eog_1ch[1], test_eog_1ch[2])
    save_dataset(save_dir, "emg_1ch",
                 train_emg_1ch[0], train_emg_1ch[1], train_emg_1ch[2],
                 test_emg_1ch[0], test_emg_1ch[1], test_emg_1ch[2])
    
    # 5. Buat dataset multi-band (6-channel) untuk Band2CleanFormer
    print("\nMembuat dataset multi-band untuk EOG...")
    X_eog_6ch = create_multiband_dataset(X_eog_1ch, SAMPLING_RATE['eog'])
    print(f"EOG multi-band shape: {X_eog_6ch.shape}")
    
    print("\nMembuat dataset multi-band untuk EMG...")
    X_emg_6ch = create_multiband_dataset(X_emg_1ch, SAMPLING_RATE['emg'])
    print(f"EMG multi-band shape: {X_emg_6ch.shape}")
    
    # 6. Split data multi-band (gunakan split yang sama seperti 1-channel)
    #    Untuk menjaga konsistensi, kita bisa menggunakan indeks split yang sama.
    #    Namun karena kita sudah memiliki split 1-channel, kita dapat memisahkan X_6ch berdasarkan indeks yang sama.
    #    Alternatif: lakukan split ulang dengan seed yang sama.
    #    Di sini kita lakukan split ulang dengan stratify SNR agar distribusi tetap.
    train_eog_6ch, test_eog_6ch = split_dataset(
        X_eog_6ch, y_eog_1ch, snr_eog, TEST_SIZE, RANDOM_SEED
    )
    train_emg_6ch, test_emg_6ch = split_dataset(
        X_emg_6ch, y_emg_1ch, snr_emg, TEST_SIZE, RANDOM_SEED
    )
    
    # 7. Simpan dataset multi-band
    save_dataset(save_dir, "eog_6ch",
                 train_eog_6ch[0], train_eog_6ch[1], train_eog_6ch[2],
                 test_eog_6ch[0], test_eog_6ch[1], test_eog_6ch[2])
    save_dataset(save_dir, "emg_6ch",
                 train_emg_6ch[0], train_emg_6ch[1], train_emg_6ch[2],
                 test_emg_6ch[0], test_emg_6ch[1], test_emg_6ch[2])
    
    print("\nProses selesai. Dataset tersimpan di folder:", save_dir)

if __name__ == "__main__":
    main()