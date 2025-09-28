# test_api.py
import requests

# URL of your running API
url = "http://127.0.0.1:8000/analyze"

# Path to your audio file
file_path = r"D:\vs code coding\projects\sih 2\clean_speech.mp3"

# Open the file in binary mode and send POST request
with open(file_path, "rb") as f:
    files = {"file": f}
    try:
        response = requests.post(url, files=files)
        print(response.status_code)
        print(response.json())  # This will print the analysis output
    except requests.exceptions.RequestException as e:
        print("Error connecting to API:", e)
