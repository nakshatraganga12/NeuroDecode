from pathlib import Path
import urllib.request

BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
DATA_DIR = Path("data/raw")

for subject_num in range(1, 110):

    subject = f"S{subject_num:03d}"
    subject_dir = DATA_DIR / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    for run in ["R01", "R02"]:

        filename = f"{subject}{run}.edf"
        url = f"{BASE_URL}/{subject}/{filename}"
        output_path = subject_dir / filename

        if output_path.exists():
            print(f"[SKIP] {filename}")
            continue

        print(f"[DOWNLOAD] {filename}")

        try:
            urllib.request.urlretrieve(url, output_path)
            print(f"[DONE] {filename}")

        except Exception as e:
            print(f"[ERROR] {filename}: {e}")

print("\nDownload process complete.")
