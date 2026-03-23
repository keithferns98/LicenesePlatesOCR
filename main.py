import json, cv2
from ultralytics import YOLO
import numpy as np
import math, re, os, sqlite3
from datetime import datetime
from paddleocr import PaddleOCR

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

VIDEO_PATH = "data/carLicence2.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)
model = YOLO("notebook/runs/detect/experiments/license_plate/yolov26_run2/weights/best.pt")

count = 0

className = ["License"]

ocr = PaddleOCR(
    use_doc_orientation_classify = False,
    use_doc_unwarping = False,
    use_textline_orientation = False,
    enable_mkldnn=False,
)

def paddle_ocr(frame, x1, y1, x2, y2):
    frame = frame[y1:y2, x1:x2]
    result = ocr.predict(frame)
    output = set()
    for res in result:
        val = res.get("rec_texts", [])
        txt= " ".join(val) if val else ""
        output.add(txt)
    return output



def save_json(license_plates, startTime, endTime):
    print(startTime, endTime , license_plates)
    interval_data = {
        "Start Time": startTime.isoformat(),
        "End Time": endTime.isoformat(),
        "License Plate": list(license_plates)    
    }

    os.makedirs("json", exist_ok=True)
    interval_file_path = "json/output_"+ datetime.now().strftime("%Y%m%d%H%M%S") + ".json"
    with open(interval_file_path, "w") as f:
        json.dump(interval_data, f, indent =2)
    
    #Cummulative JSON file
    cummulative_file_path = "json/LicensePlateData.json"

    if os.path.exists(cummulative_file_path):
        try:
            with open(cummulative_file_path, 'r') as f:
                existing_data = json.load(f)
        except json.JSONDecodeError:
            existing_data = []  
    else:
        existing_data = []

    
    #Add new interval data to cummulative data
    existing_data.append(interval_data)

    with open(cummulative_file_path, 'w') as f:
        json.dump(existing_data, f, indent = 2)

    #Save data to SQL database
    save_to_database(license_plates, startTime, endTime)


def save_to_database(license_plates, start_time, end_time):
    conn = sqlite3.connect('licensePlatesDatabase.db')
    cursor = conn.cursor()
    for plate in license_plates:
        cursor.execute('''
            INSERT INTO LicensePlates(start_time, end_time, license_plate)
            VALUES (?, ?, ?)
        ''', (start_time.isoformat(), end_time.isoformat(), plate))
    conn.commit()
    conn.close()

startTime = datetime.now()
license_plates = set()

while True:
    ret, frame = cap.read()
    if ret:
        currentTime = datetime.now()
        count+=1
        print(f"Frame Number: {count}")
        results = model.predict(frame, conf =0.1)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = boxes.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                classNameInt = int(box.cls[0])
                clsName =className[classNameInt]
                conf = math.ceil(box.conf[0]*100)/100
                label = paddle_ocr(frame, x1, y1, x2, y2)
                if label:
                    license_plates.update(label)
                val = list(label)[0]
                print(license_plates)
                textSize = cv2.getTextSize(val, 0, fontScale= 0.5, thickness =2)[0]
                c2 = x1 + textSize[0], y1 - textSize[1] - 3
                cv2.rectangle(frame, (x1, y1), c2, (255, 0, 0), -1)
                cv2.putText(frame, val, (x1, y1 - 2), 0, 0.5, [255,255,255], thickness=1, lineType=cv2.LINE_AA)
        print(currentTime, startTime, (currentTime - startTime))
        if (currentTime - startTime).total_seconds() >= 10:
            endTime = currentTime
            save_json(license_plates, startTime, endTime)
            startTime = currentTime
            license_plates.clear()
        cv2.imshow("Video", frame)
        if cv2.waitKey(1) == 27:  # ESC key
            break

cap.release()
cv2.destroyAllWindows()