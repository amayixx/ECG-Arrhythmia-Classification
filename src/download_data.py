import os
import requests

def download_project_data():
    base_url = "https://physionet.org/files/mitdb/1.0.0/"
    raw_dir = os.path.join('data', 'raw')
    os.makedirs(raw_dir, exist_ok=True)

    # 1. Obtain the list of records (RECORDS)
    print("Fetching records list...")
    r = requests.get(base_url + "RECORDS")
    records = r.text.strip().split('\n')

    # 2. Download files for each patient/record
    # Extensions necessary for ECG analysis
    extensions = ['.dat', '.hea', '.atr']

    for record in records:
        for ext in extensions:
            file_name = record + ext
            file_url = base_url + file_name
            target_path = os.path.join(raw_dir, file_name)

            if not os.path.exists(target_path):
                print(f"Downloading {file_name}...")
                try:
                    response = requests.get(file_url, timeout=10)
                    if response.status_code == 200:
                        with open(target_path, 'wb') as f:
                            f.write(response.content)
                    else:
                        print(f"Failed to download {file_name}")
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print(f"File {file_name} already exists.")

    print(f"✅ All data synced to {raw_dir}")

if __name__ == "__main__":
    download_project_data()