import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from sklearn.cluster import KMeans
import easyocr
import os
import csv
import time

# Path to input video
VIDEO_PATH = r'C:\Users\Empiric\OneDrive - Empiric Infotech LLP\Desktop\Learn\clipmin1.mp4'
OUTPUT_PATH = 'output_tracked.mp4'
CSV_OUTPUT = 'player_tracking_data.csv'

# Performance settings
FRAME_SKIP = 1  # Process every Nth frame (1 = all frames, 2 = every 2nd frame, etc.)
OCR_FREQUENCY = 10  # Run OCR every Nth frame (higher = faster)
ENABLE_OCR = True  # Set to False to disable OCR completely

# Load YOLOv8 model (COCO pretrained)
model = YOLO('yolov8n.pt')  # You can use yolov8s.pt or yolov8m.pt for better accuracy

# Initialize DeepSORT
tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0, embedder="mobilenet", half=True)

# OCR reader (only initialize if enabled)
reader = None
if ENABLE_OCR:
    reader = easyocr.Reader(['en'])

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {total_frames} frames, {fps} FPS, {total_frames/fps/60:.1f} minutes")
print(f"Processing every {FRAME_SKIP} frame(s), OCR every {OCR_FREQUENCY} frame(s)")

# Output video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

# COCO class IDs for person and sports ball
target_classes = {0: 'person', 32: 'sports ball'}

# Helper: Estimate camera motion using ORB features
def estimate_camera_motion(prev_frame, curr_frame):
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(prev_frame, None)
    kp2, des2 = orb.detectAndCompute(curr_frame, None)
    if des1 is None or des2 is None:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    if len(matches) > 10:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        inliers = np.sum(mask) if mask is not None else 0
        return M, inliers
    return None, 0

# Helper: Scene change detection using histogram comparison
def is_scene_change(prev_frame, curr_frame, threshold=0.5):
    prev_hist = cv2.calcHist([cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)], [0], None, [256], [0,256])
    curr_hist = cv2.calcHist([cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)], [0], None, [256], [0,256])
    score = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL)
    return score < threshold

# Helper: Get dominant color in player's bbox (for team ID)
def get_dominant_color(image, bbox):
    x1, y1, w, h = map(int, bbox)
    crop = image[y1:y1+h, x1:x1+w]
    if crop.size == 0:
        return (0,0,0)
    crop = cv2.resize(crop, (20, 20))
    data = crop.reshape(-1, 3)
    color = np.median(data, axis=0)
    return tuple(map(int, color))  # (B, G, R)

# Helper: Run OCR on cropped player image
def get_jersey_number(crop):
    if reader is None:
        return ''
    result = reader.readtext(crop)
    if result:
        # Return the text with the highest confidence
        result = sorted(result, key=lambda x: x[2], reverse=True)
        text = result[0][1]
        # Filter to digits only (common for jersey numbers)
        digits = ''.join([c for c in text if c.isdigit()])
        return digits if digits else text
    return ''

try:
    prev_frame = None
    frame_idx = 0
    processed_frames = 0
    start_time = time.time()
    
    # Prepare CSV file
    csv_file = open(CSV_OUTPUT, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['frame', 'timestamp', 'player_id', 'team_id', 'jersey_number', 'color_b', 'color_g', 'color_r', 'x1', 'y1', 'w', 'h'])

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        
        # Frame skipping for speed
        if frame_idx % FRAME_SKIP != 0:
            continue
            
        processed_frames += 1
        timestamp = frame_idx / fps
        
        # Progress indicator
        if processed_frames % 30 == 0:  # Every 30 processed frames
            elapsed = time.time() - start_time
            fps_processed = processed_frames / elapsed
            remaining_frames = (total_frames - frame_idx) / FRAME_SKIP
            eta = remaining_frames / fps_processed if fps_processed > 0 else 0
            print(f"Processed {processed_frames}/{total_frames//FRAME_SKIP} frames ({fps_processed:.1f} fps), ETA: {eta/60:.1f} min")

        # Camera motion and scene change detection
        if prev_frame is not None:
            # Camera motion
            _, inliers = estimate_camera_motion(prev_frame, frame)
            if inliers < 10:  # Large camera motion or scene change
                print("Camera motion detected, resetting tracker.")
                tracker.reset()

            # Scene change
            if is_scene_change(prev_frame, frame):
                print("Scene change detected, resetting tracker.")
                tracker.reset()
        prev_frame = frame.copy()

        # YOLOv8 detection
        results = model(frame)[0]
        detections = []
        player_colors = []  # For clustering
        player_boxes = []   # To keep track of player bboxes
        for box, conf, cls in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.conf.cpu().numpy(), results.boxes.cls.cpu().numpy()):
            cls = int(cls)
            if cls in target_classes and conf > 0.3:
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                detections.append(([x1, y1, w, h], float(conf), cls))
                if cls == 0:  # person
                    dom_color = get_dominant_color(frame, [x1, y1, w, h])
                    player_colors.append(dom_color)
                    player_boxes.append([x1, y1, w, h])

        # Cluster player colors to assign team IDs
        team_ids = {}
        if len(player_colors) >= 2:
            kmeans = KMeans(n_clusters=2, random_state=0).fit(player_colors)
            for idx, box in enumerate(player_boxes):
                team_ids[tuple(map(int, box))] = int(kmeans.labels_[idx])

        # Pass detections directly to DeepSORT
        tracks = tracker.update_tracks(detections, frame=frame)

        # Draw results
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            ltrb = track.to_ltrb()
            class_id = getattr(track, 'det_class', None)
            label = f"ID {track_id}"
            if class_id in target_classes:
                label += f" {target_classes[class_id]}"
            x1, y1, x2, y2 = map(int, ltrb)
            color = (0, 255, 0) if class_id == 0 else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Team color extraction, team ID, OCR, and CSV export for players
            if class_id == 0:  # person
                for det in detections:
                    det_box, _, det_cls = det
                    if det_cls == 0:
                        dx, dy, dw, dh = map(int, det_box)
                        if abs(dx - x1) < 10 and abs(dy - y1) < 10:
                            dom_color = get_dominant_color(frame, det_box)
                            team_id = team_ids.get((dx, dy, dw, dh), -1)
                            
                            # OCR for jersey number (only every few frames for speed)
                            jersey_number = ''
                            if ENABLE_OCR and processed_frames % OCR_FREQUENCY == 0:
                                crop = frame[dy:dy+dh, dx:dx+dw]
                                jersey_number = get_jersey_number(crop)
                            
                            cv2.putText(frame, f"Team: {team_id}", (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                            cv2.putText(frame, f"Color: {dom_color}", (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                            if jersey_number:
                                cv2.putText(frame, f"Num: {jersey_number}", (x1, y2 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                            
                            # Write to CSV
                            csv_writer.writerow([
                                frame_idx, f"{timestamp:.2f}", track_id, team_id, jersey_number,
                                dom_color[0], dom_color[1], dom_color[2], dx, dy, dw, dh
                            ])
                            break

        out.write(frame)
except Exception as e:
    print(f"Error during processing: {e}")
finally:
    cap.release()
    out.release()
    csv_file.close()
    total_time = time.time() - start_time
    print(f"Done! Output saved to {OUTPUT_PATH} and {CSV_OUTPUT}")
    print(f"Total processing time: {total_time/60:.1f} minutes")
    print(f"Average processing speed: {processed_frames/total_time:.1f} fps") 