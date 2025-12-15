import mediapipe as mp
import cv2

class Util:
    def __init__(self):
        self.landmarks_detector = mp.solutions.hands
        self.landmarks_drawing = mp.solutions.drawing_utils
        self.landmarks_drawing_styles = mp.solutions.drawing_styles

    def get_results(self, image):
        with self.landmarks_detector.Hands(
            max_num_hands=2,) as landmarks_detector:
            return landmarks_detector.process(image).multi_hand_landmarks
            
    
    def get_landmarks_list(self, results):
        if results:
            return [x.landmark if x else None for x in results]
            
        return [None, None]
            
    def draw_test(self, image, landmarks):
        h, w, d = image.shape
        for landmark in landmarks[5:]:
            y_pixels = int(landmark.y * h)
            x_pixels = int(landmark.x * w)
            cv2.circle(image, center=(x_pixels, y_pixels), radius=int(30), color=(255,0,0), thickness=-1)
        

    def draw_landmarks(self, image, landmarks):
        self.landmarks_drawing.draw_landmarks(
            image,
            landmarks,
            self.landmarks_detector.HAND_CONNECTIONS,
            self.landmarks_drawing_styles.get_default_hand_landmarks_style(),
            self.landmarks_drawing_styles.get_default_hand_connections_style()
        )
        
        
            
            

