import cv2
import util
import numpy as np
from Classifier import Classifier 
import torch

def main():
    cap = cv2.VideoCapture(0)
    hands = util.Util()
    model = Classifier()
    model.load_state_dict(torch.load('Classifier.pt', weights_only=True))
    device = torch.device('mps')
    model.to(device)
    model.eval()
    while cap.isOpened():

        # get frame
        success, image = cap.read()
        if not success:
            print("failed to get frame")
        
        # detect landmarks
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.get_results(image)
        
        landmarks_list = hands.get_landmarks_list(results)
        num_peace = 0
        if results:
            # draw landmarks on the frame
            for result in results:
                hands.draw_landmarks(image, result)

            tensors_list = []
            for landmarks in landmarks_list:
                landmark_arr = [[lm.x, lm.y, lm.z] for lm in landmarks[5:]]
                landmark_tensor = torch.tensor(landmark_arr)
                tensors_list.append(landmark_tensor)
            
            input_tensor = torch.stack(tensors_list).to(device)
            with torch.no_grad():
                pred = model(input_tensor)
            
            pred = pred.detach().cpu().numpy()
            pred = np.reshape(pred, (len(pred)))
            
            num_peace = 0
            for p in pred:
                if p > 0.90:
                    num_peace += 1
        
        image = cv2.flip(image, 1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        cv2.putText(image, 'peace signs?: ' + str(num_peace), (0, 80), cv2.FONT_HERSHEY_COMPLEX, 3, (255, 0, 0), 3)

        # show ts images

        cv2.imshow('detection', image)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()

if __name__ == "__main__":
    main()

                    

        
