import requests
import json

# Replace with your actual API token from Plate Recognizer
API_TOKEN = ""

# Path to the image file to analyze
IMAGE_PATH = "test4.jpeg"

def recognize_plate(image_path):
    with open(image_path, "rb") as image_file:
        response = requests.post(
            "https://api.platerecognizer.com/v1/plate-reader/",
            files={"upload": image_file},
            headers={"Authorization": f"Token {API_TOKEN}"}
        )
    return response.json()

if __name__ == "__main__":
    result = recognize_plate(IMAGE_PATH)
    print(json.dumps(result, indent=4))
