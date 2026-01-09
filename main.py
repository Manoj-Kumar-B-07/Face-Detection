import cv2
from deepface import DeepFace
import numpy as np

class FaceDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            
            try:
              
                analysis = DeepFace.analyze(face_roi, actions=['age','gender','emotion'], enforce_detection=False)
                
              
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
            
                text_color = (255, 255, 255)
                font = cv2.FONT_HERSHEY_SIMPLEX
                
                cv2.putText(frame, f"Gender: {analysis[0]['dominant_gender']}", (x, y-60), font, 0.7, text_color, 2)
                cv2.putText(frame, f"Age: {analysis[0]['age']}", (x, y-40), font, 0.7, text_color, 2)
                cv2.putText(frame, f"Emotion: {analysis[0]['dominant_emotion']}", (x, y-20), font, 0.7, text_color, 2)

            except:
                continue
            
        return frame

def main():
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        processed_frame = detector.process_frame(frame)
        cv2.imshow('Face Detection System', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
