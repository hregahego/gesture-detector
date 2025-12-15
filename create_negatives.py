import cv2
import util
import csv
import numpy as np
import pandas as pd

def main():
    cap = cv2.VideoCapture(0)
    hands = util.Util()
    data_array = np.zeros((500, 16, 3))
    count = 0 
    while cap.isOpened():
        # get frame
        success, image = cap.read()
        if not success:
            print("frame failed ")
        
        # detect landmarks 
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.get_results(image)
        landmarks_list = hands.get_landmarks_list(results)
        
        # draw the landmarks on the frame
        # lefthand is idx 0
        if results:
            for result in results:
                hands.draw_landmarks(image, result)

        # TODO: save landmark data to csv - landmark[5:] is all the landmarks EXCEPT thumb and wrist
        
        for landmarks in landmarks_list:
            if landmarks is not None:
                if count < 500:
                    raw = landmarks[5:]
                    raw_list = [[x.x, x.y, x.z] for x in raw]
                    data_array[count] = raw_list
                    count+=1

        if count >= 500:
            df = pd.DataFrame(np.reshape(data_array, (500, -1)))
            df.to_csv('negative.csv')
            cap.release()
     
        # show images
        cv2.imshow('testing ', cv2.flip(image, 1))
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()

if __name__ == "__main__":
    main()

                    

        
