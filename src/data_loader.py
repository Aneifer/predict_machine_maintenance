import io
import zipfile
from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
RAW_DATA = Path(__file__).resolve().parents[1] / "data/raw/predictive_maintenance_raw_data.csv"


def extract_csv(archive: bytes) -> bytes:
    """Return the only CSV file in a zip archive."""
    with zipfile.ZipFile(io.BytesIO(archive)) as zip_file:
        names = [name for name in zip_file.namelist() if name.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected one CSV file in the archive, found {len(names)}")
        return zip_file.read(names[0])


def download_data(url: str, save_path: Path) -> None:
    """Download the dataset and save it as a CSV file."""
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(extract_csv(response.content))
    print(f"Data saved in {save_path}")


if __name__ == "__main__":
    download_data(URL, RAW_DATA)
