import cv2
import numpy as np
import pickle
import os
import time
from insightface.app import FaceAnalysis

# ==========================================
# UPGRADED CONFIGURATION
# ==========================================
# Using the Large model for better accuracy
MODEL_NAME = 'buffalo_l'
# Higher threshold because the large model is more confident
SIMILARITY_THRESHOLD = 0.60
DB_FILE = "faces_v2.pkl"


class RobustFaceSystem:
    def __init__(self):
        print(f"Loading InsightFace model ({MODEL_NAME})...")
        self.app = FaceAnalysis(name=MODEL_NAME, providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self.known_faces = self.load_database()
        print(f"System Ready. Users: {list(self.known_faces.keys())}")

    def load_database(self):
        if os.path.exists(DB_FILE):
            with open(DB_FILE, 'rb') as f:
                return pickle.load(f)
        return {}

    def save_database(self):
        with open(DB_FILE, 'wb') as f:
            pickle.dump(self.known_faces, f)
        print("Database updated.")

    def register_user_robust(self, cap, name):
        """
        Captures 5 different frames to create a high-quality average embedding.
        """
        print(f"Starting registration for {name}. Please look at the camera.")
        print("Move your head slightly (left, right, center) for better accuracy.")

        embeddings = []
        samples_needed = 5

        while len(embeddings) < samples_needed:
            ret, frame = cap.read()
            if not ret: continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.app.get(rgb_frame)

            # visual feedback
            cv2.putText(frame, f"Capturing: {len(embeddings)}/{samples_needed}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('Registration', frame)
            cv2.waitKey(100)  # Small delay to allow movement

            if len(results) == 1:
                # Valid face found
                embeddings.append(results[0].normed_embedding)
                print(f"Sample {len(embeddings)} captured.")

        cv2.destroyWindow('Registration')

        # UPGRADE: Average the embeddings to create a 'Master' embedding
        avg_embedding = np.mean(embeddings, axis=0)
        # Re-normalize the averaged vector (Crucial step!)
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

        self.known_faces[name] = avg_embedding
        self.save_database()
        print(f"Successfully registered {name} with robust average embedding.")

    def recognize_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.app.get(rgb_frame)
        detections = []

        for face in results:
            bbox = face.bbox.astype(int)
            embedding = face.normed_embedding

            max_score = 0
            best_match = "Unknown"

            for name, known_embedding in self.known_faces.items():
                score = np.dot(embedding, known_embedding)
                if score > max_score:
                    max_score = score
                    best_match = name

            if max_score < SIMILARITY_THRESHOLD:
                best_match = "Unknown"

            detections.append((bbox, best_match, max_score))

        return detections


def main():
    system = RobustFaceSystem()
    cap = cv2.VideoCapture(0)

    print("\n--- CONTROLS ---")
    print("Press 'r' to Register (Multi-Shot Mode)")
    print("Press 'q' to Quit")

    while True:
        ret, frame = cap.read()
        if not ret: break

        detections = system.recognize_frame(frame)

        for bbox, name, score in detections:
            x1, y1, x2, y2 = bbox
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            # Fancy visual styling
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{name} ({score:.0%})"  # Show score as percentage

            # Background for text
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.imshow('Robust Face Rec (Buffalo-L)', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            name = input("Enter new user name: ")
            if name:
                system.register_user_robust(cap, name)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()