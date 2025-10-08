import requests
import json
import cv2
import time
import os
import numpy as np
import subprocess
import threading
from queue import Queue
from collections import deque

# --- Constants ---
API_TOKEN = ""
RTSP_URL = ""
COOLDOWN_PERIOD = 10  # seconds

# --- Tweakable Settings ---
MIN_VEHICLE_AREA = 15000
MIN_PLATE_CONFIDENCE = 0.7  # Minimum confidence for acceptable plate reading
MAX_CAPTURE_ATTEMPTS = 3     # Max images to capture per vehicle
STATIONARY_THRESHOLD = 2.0   # Seconds vehicle must be stationary
CAPTURE_INTERVAL = 1.0       # Seconds between captures for stationary vehicles

# YOLO model files
YOLO_WEIGHTS = "yolov3.weights"
YOLO_CONFIG = "yolov3.cfg"
COCO_NAMES = "coco.names"

# The classes we want to detect
VEHICLE_CLASSES = ["car", "truck", "bus", "motorbike"]

# --- REGION OF INTEREST (ROI) ---
# Entry zone - only the LEFT side where vehicles first enter
ROI_ZONE = {
    'x_start': 0.05,   # Start at 5% from left
    'x_end': 0.60,     # End at 35% (narrow entry strip on left)
    'y_start': 0.40,   # Start at 40% from top
    'y_end': 0.90      # End at 90% (not full bottom to avoid ground)
}

# --- Globals ---
last_detection_time = 0
frame_queue = Queue(maxsize=2)
ffmpeg_process = None
vehicle_positions = deque(maxlen=30)  # Store recent vehicle positions to detect NEW entries
processed_vehicles = {}  # Store processed vehicles with timestamp to avoid re-detection

def is_in_detection_zone(box, frame_width, frame_height):
    """Check if the vehicle's center point is within the detection zone."""
    x, y, w, h = box
    center_x = x + w / 2
    center_y = y + h / 2
    center_x_pct = center_x / frame_width
    center_y_pct = center_y / frame_height
    
    in_zone = (ROI_ZONE['x_start'] <= center_x_pct <= ROI_ZONE['x_end'] and
               ROI_ZONE['y_start'] <= center_y_pct <= ROI_ZONE['y_end'])
    return in_zone

def draw_detection_zone(frame):
    """Draw the detection zone on the frame for visualization."""
    height, width = frame.shape[:2]
    
    x1 = int(width * ROI_ZONE['x_start'])
    y1 = int(height * ROI_ZONE['y_start'])
    x2 = int(width * ROI_ZONE['x_end'])
    y2 = int(height * ROI_ZONE['y_end'])
    
    # Draw semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)
    blended = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)
    frame[:] = blended
    
    # Draw border
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(frame, "DETECTION ZONE", (x1 + 10, y1 + 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

def recognize_plate(image_path):
    """Sends an image to the Plate Recognizer API and returns the result."""
    try:
        with open(image_path, "rb") as image_file:
            response = requests.post(
                "https://api.platerecognizer.com/v1/plate-reader/",
                files={"upload": image_file},
                headers={"Authorization": f"Token {API_TOKEN}"}
            )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        return None
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return None

def extract_best_plate(api_results):
    """Extract the best plate number and confidence from API results."""
    if not api_results or 'results' not in api_results or len(api_results['results']) == 0:
        return None, 0.0
    
    # Get the first result (highest confidence)
    best_result = api_results['results'][0]
    plate = best_result.get('plate', '')
    confidence = best_result.get('score', 0.0)
    
    return plate, confidence

def is_new_vehicle_entry(box, current_time):
    """
    Detect if this is a NEW vehicle entering the zone (not already present).
    Uses position history to determine if this is a fresh entry.
    """
    x, y, w, h = box
    center_x = x + w / 2
    center_y = y + h / 2
    
    # Check if similar vehicle was detected recently (within 5 seconds, similar position)
    for prev_time, prev_x, prev_y in vehicle_positions:
        if current_time - prev_time < 5.0:  # Within 5 seconds
            distance = np.sqrt((center_x - prev_x)**2 + (center_y - prev_y)**2)
            if distance < 150:  # Same vehicle (within 150 pixels)
                return False
    
    # This is a new vehicle - add to position history
    vehicle_positions.append((current_time, center_x, center_y))
    return True

def cleanup_old_detections(current_time):
    """Remove old processed vehicles from memory (older than cooldown period)."""
    global processed_vehicles
    to_remove = [vid for vid, data in processed_vehicles.items() 
                 if current_time - data['timestamp'] > COOLDOWN_PERIOD]
    for vid in to_remove:
        del processed_vehicles[vid]

def get_stream_resolution():
    """Detect the actual resolution of the RTSP stream."""
    print("Detecting stream resolution...")
    command = [
        'ffprobe',
        '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height',
        '-of', 'csv=s=x:p=0',
        '-rtsp_transport', 'tcp',
        RTSP_URL
    ]
    
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            resolution = result.stdout.strip()
            width, height = map(int, resolution.split('x'))
            print(f"✓ Detected resolution: {width}x{height}")
            return width, height
        else:
            print("✗ Could not detect resolution, using default 2560x1440")
            return 2560, 1440
    except Exception as e:
        print(f"✗ Error detecting resolution: {e}, using default 2560x1440")
        return 2560, 1440

def start_ffmpeg_stream():
    """Start FFmpeg process to read RTSP stream."""
    global ffmpeg_process
    
    command = [
        'ffmpeg',
        '-rtsp_transport', 'tcp',
        '-i', RTSP_URL,
        '-f', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-an',
        '-sn',
        '-vcodec', 'rawvideo',
        '-loglevel', 'warning',
        '-'
    ]
    
    print("Starting FFmpeg stream...")
    ffmpeg_process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10**8
    )
    
    return ffmpeg_process

def read_frames_thread(process, width, height):
    """Thread to continuously read frames from FFmpeg."""
    frame_size = width * height * 3
    
    while True:
        try:
            raw_frame = process.stdout.read(frame_size)
            
            if len(raw_frame) != frame_size:
                print("✗ Incomplete frame received, stream may have disconnected")
                break
            
            frame = np.frombuffer(raw_frame, dtype=np.uint8).copy().reshape((height, width, 3))
            
            if not frame_queue.full():
                frame_queue.put(frame)
            else:
                try:
                    frame_queue.get_nowait()
                except:
                    pass
                frame_queue.put(frame)
                
        except Exception as e:
            print(f"✗ Error reading frame: {e}")
            break
    
    print("Frame reading thread stopped")

def connect_to_stream():
    """Establish FFmpeg connection to RTSP stream with infinite retry."""
    attempt = 0
    stream_width, stream_height = get_stream_resolution()
    
    while True:
        attempt += 1
        print(f"Connecting to RTSP stream via FFmpeg (Attempt {attempt})...")
        
        try:
            process = start_ffmpeg_stream()
            time.sleep(1)
            
            if process.poll() is None:
                print("✓ Successfully started FFmpeg stream!")
                
                reader_thread = threading.Thread(
                    target=read_frames_thread, 
                    args=(process, stream_width, stream_height),
                    daemon=True
                )
                reader_thread.start()
                
                timeout = 10
                start_time = time.time()
                while frame_queue.empty():
                    if time.time() - start_time > timeout:
                        print("✗ Timeout waiting for first frame")
                        process.kill()
                        raise Exception("No frames received")
                    time.sleep(0.1)
                
                print("✓ Receiving frames successfully!")
                return process
            else:
                print("✗ FFmpeg process terminated immediately")
                stderr = process.stderr.read().decode()
                print(f"FFmpeg error: {stderr}")
                
        except Exception as e:
            print(f"✗ Connection failed: {e}")
        
        delay = min(attempt * 0.5, 5)
        print(f"Retrying in {delay} seconds...")
        time.sleep(delay)
def process_new_vehicle(frame, box, current_time):
    """
    Process a newly detected vehicle at entry point.
    Captures 1-3 images immediately to get clear plate reading.
    """
    vehicle_id = f"V{int(current_time)}"
    
    print(f"\n{'='*60}")
    print(f"🚗 NEW VEHICLE ENTERING ZONE: {vehicle_id}")
    print(f"   Time: {time.ctime(current_time)}")
    print(f"{'='*60}")
    
    all_plates = []
    best_plate = None
    best_confidence = 0.0
    
    # Capture multiple frames immediately (vehicle is at entry point)
    for attempt in range(1, MAX_CAPTURE_ATTEMPTS + 1):
        image_path = f"vehicle_{vehicle_id}_capture{attempt}.jpeg"
        cv2.imwrite(image_path, frame)
        print(f"📸 Capture {attempt}/{MAX_CAPTURE_ATTEMPTS}: {image_path}")
        
        # Send to API
        result = recognize_plate(image_path)
        if result:
            plate, confidence = extract_best_plate(result)
            
            if plate:
                all_plates.append({
                    'plate': plate,
                    'confidence': confidence,
                    'attempt': attempt
                })
                
                if confidence > best_confidence:
                    best_plate = plate
                    best_confidence = confidence
                
                print(f"   ✓ Plate: {plate} (confidence: {confidence:.2f})")
                
                # If we got a clear reading, we can stop
                if confidence >= MIN_PLATE_CONFIDENCE:
                    print(f"   ✓ Clear plate detected, stopping captures")
                    break
            else:
                print(f"   ✗ No plate detected")
        
        # Small delay between captures (0.3 seconds)
        if attempt < MAX_CAPTURE_ATTEMPTS:
            time.sleep(0.3)
    
    # Print final result
    print(f"\n{'─'*60}")
    print(f"FINAL RESULT:")
    if best_plate:
        print(f"✓ PLATE NUMBER: {best_plate}")
        print(f"  Confidence: {best_confidence:.2f}")
        print(f"  Total attempts: {len(all_plates)}")
        
        if len(all_plates) > 1:
            print(f"\n  All readings:")
            for p in all_plates:
                marker = "★" if p['plate'] == best_plate else " "
                print(f"  {marker} {p['attempt']}. {p['plate']} (confidence: {p['confidence']:.2f})")
    else:
        print(f"✗ NO PLATE DETECTED")
        print(f"  Total attempts: {len(all_plates)}")
    print(f"{'='*60}\n")
    
    # Store this vehicle to avoid re-detection
    processed_vehicles[vehicle_id] = {
        'timestamp': current_time,
        'plate': best_plate,
        'confidence': best_confidence
    }
    
def main():
    """Main function to process the video stream."""
    global last_detection_time, ffmpeg_process, processed_vehicles

    os.environ["QT_QPA_PLATFORM"] = "xcb"

    print("Loading YOLO model...")
    net = cv2.dnn.readNet(YOLO_WEIGHTS, YOLO_CONFIG)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    
    with open(COCO_NAMES, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    print("YOLO model loaded successfully.\n")

    process = connect_to_stream()

    window_name = "RTSP Stream - Vehicle Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    consecutive_failures = 0
    max_consecutive_failures = 5

    print("Starting detection loop...")
    print("System will detect NEW vehicles entering the zone\n")

    while True:
        try:
            frame = frame_queue.get(timeout=2)
            consecutive_failures = 0
            
        except:
            consecutive_failures += 1
            print(f"✗ No frame received ({consecutive_failures}/{max_consecutive_failures})")
            
            if consecutive_failures >= max_consecutive_failures:
                print("Too many consecutive failures. Reconnecting...")
                
                if process and process.poll() is None:
                    process.kill()
                    process.wait()
                
                while not frame_queue.empty():
                    try:
                        frame_queue.get_nowait()
                    except:
                        break
                
                process = connect_to_stream()
                consecutive_failures = 0
            
            time.sleep(0.1)
            continue

        height, width, _ = frame.shape
        current_time = time.time()
        
        # Cleanup old detections
        cleanup_old_detections(current_time)
        
        draw_detection_zone(frame)
        
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        class_ids = []
        confidences = []
        boxes = []
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > 0.5 and classes[class_id] in VEHICLE_CLASSES:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    if (w * h) > MIN_VEHICLE_AREA:
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        box = [x, y, w, h]
                        
                        if is_in_detection_zone(box, width, height):
                            boxes.append(box)
                            confidences.append(float(confidence))
                            class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

        # Process NEW vehicle entries only
        if len(indexes) > 0:
            for i in indexes.flatten():
                box = boxes[i]
                
                # Check if this is a NEW vehicle entering
                if is_new_vehicle_entry(box, current_time):
                    # Process this new vehicle immediately
                    process_new_vehicle(frame.copy(), box, current_time)
                
                # Draw bounding box
                x, y, w, h = box
                label = str(classes[class_ids[i]])
                confidence_text = str(round(confidences[i], 2))
                color = (0, 255, 0)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                cv2.putText(frame, f"{label} {confidence_text}", 
                           (x, y - 10), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        status_text = f"Status: Connected | Processed: {len(processed_vehicles)}"
        cv2.putText(frame, status_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        try:
            cv2.imshow(window_name, frame)
        except cv2.error as e:
            print(f"Display error: {e}")
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 1280, 720)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nExiting...")
            break

    if process and process.poll() is None:
        process.kill()
        process.wait()
    cv2.destroyAllWindows()
    print("Cleanup complete. Goodbye!")

if __name__ == "__main__":
    main()