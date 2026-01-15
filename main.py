import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))






import os
import sys
import urllib.request
import bz2
import shutil
import dlib

# --- CONFIG ---
MODEL_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
MODEL_BZ2 = "shape_predictor_68_face_landmarks.dat.bz2"
MODEL_DAT = "shape_predictor_68_face_landmarks.dat"

BASE_DIR = os.path.dirname(__file__) or "."
MODEL_PATH = os.path.join(BASE_DIR, MODEL_DAT)


def download_predictor():
    """Download and extract shape_predictor_68_face_landmarks.dat if missing."""
    print("[INFO] Model file not found. Downloading (~100MB)...")

    bz2_path = os.path.join(BASE_DIR, MODEL_BZ2)

    # --- Download with progress bar ---
    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = downloaded * 100 / total_size if total_size else 0
        sys.stdout.write(f"\rDownloading: {pct:.1f}%")
        sys.stdout.flush()

    urllib.request.urlretrieve(MODEL_URL, bz2_path, reporthook=_progress)
    print("\n[INFO] Download finished. Extracting...")

    # --- Extract .bz2 to .dat ---
    with bz2.open(bz2_path, "rb") as f_in, open(MODEL_PATH, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    os.remove(bz2_path)  # cleanup
    print(f"[INFO] Model ready at {MODEL_PATH}")


# --- Ensure model exists ---
if not os.path.exists(MODEL_PATH):
    download_predictor()

# --- Load predictor ---
Predictor = dlib.shape_predictor(MODEL_PATH)
print("[INFO] Dlib shape predictor loaded successfully!")

# --- Beep Sound setup ---

import pygame
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

pygame.mixer.init()
BEEP_PATH = os.path.join(BASE_DIR, "beep.mp3")

if os.path.exists(BEEP_PATH):
    beep_sound = pygame.mixer.Sound(BEEP_PATH)
else:
    print("[WARNING] beep.mp3 not found! No beep sound will play.")
    beep_sound = None






import time
import cv2
import dlib
import numpy as np
import pygame  
from Utils import get_face_area 
from Eye_Dector_Module import EyeDetector as EyeDet
from Pose_Estimation_Module import HeadPoseEstimator as HeadPoseEst
from Attention_Scorer_Module import AttentionScorer as AttScorer

# capture source number select the webcam to use (default is zero -> built in camera)c
CAPTURE_SOURCE = 0


# camera matrix obtained from the camera calibration script, using a 9x6 chessboard
camera_matrix = np.array(
    [[899.12150372, 0., 644.26261492],
     [0., 899.45280671, 372.28009436],
     [0, 0,  1]], dtype="double")

# distortion coefficients obtained from the camera calibration script, using a 9x6 chessboard
dist_coeffs = np.array(
    [[-0.03792548, 0.09233237, 0.00419088, 0.00317323, -0.15804257]], dtype="double")



def main():

    global Predictor
    ctime = 0  # current time (used to compute FPS)
    ptime = 0  # past time (used to compute FPS)
    prev_time = 0  # previous time variable, used to set the FPS limit
    fps_lim = 11  # FPS upper limit value, needed for estimating the time for each frame and increasing performances
    time_lim = 1. / fps_lim  # time window for each frame taken by the webcam
    active=0
    drowsy=0
    sleepy=0
    pygame.mixer.init()
    

    cv2.setUseOptimized(True)  # set OpenCV optimization to True

    # instantiation of the dlib face detector object
    Detector = dlib.get_frontal_face_detector()
     # instantiation of the dlib keypoint detector model
    '''
    the keypoint predictor is compiled in C++ and saved as a .dat inside the "predictor" folder in the project
    inside the folder there is also a useful face keypoint image map to understand the position and numnber of the
    various predicted face keypoints
    '''

    # instantiation of the eye detector and pose estimator objects
    Eye_det = EyeDet(show_processing=True)

    Head_pose = HeadPoseEst(show_axis=True)

    # instantiation of the attention scorer object, with the various thresholds
    # NOTE: set verbose to True for additional printed information about the scores
    Scorer = AttScorer(fps_lim, ear_tresh=0.15, ear_time_tresh=2, gaze_tresh=0.2,
                       gaze_time_tresh=2, pitch_tresh=35, yaw_tresh=28, pose_time_tresh=2.5, verbose=False)
    
    # capture the input from the default system camera (camera number 0)
    cap = cv2.VideoCapture(CAPTURE_SOURCE)
    if not cap.isOpened():  # if the camera can't be opened exit the program
        print("Cannot open camera")
        exit()

    while True:  # infinite loop for webcam video capture

        delta_time = time.perf_counter() - prev_time  # delta time for FPS capping
        ret, frame = cap.read()  # read a frame from the webcam

        if not ret:  # if a frame can't be read, exit the program
            print("Can't receive frame from camera/stream end")
            break

         # if the frame comes from webcam, flip it so it looks like a mirror.
        if CAPTURE_SOURCE == 0:
            frame = cv2.flip(frame, 2)

        if delta_time >= time_lim:  # if the time passed is bigger or equal than the frame time, process the frame
            prev_time = time.perf_counter()

            # compute the actual frame rate per second (FPS) of the webcam video capture stream, and show it
            ctime = time.perf_counter()
            fps = 1.0 / float(ctime - ptime)
            ptime = ctime
            cv2.putText(frame, "FPS:" + str(round(fps, 0)), (10, 400), cv2.FONT_HERSHEY_PLAIN, 2,
                        (255, 0, 255), 1)

            # transform the BGR frame in grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # apply a bilateral filter to lower noise but keep frame details
            gray = cv2.bilateralFilter(gray, 5, 10, 10)

            # find the faces using the dlib face detector
            faces = Detector(gray)

            if len(faces) > 0:  # process the frame only if at least a face is found

                # take only the bounding box of the biggest face
                faces = sorted(faces, key=get_face_area, reverse=True)
                driver_face = faces[0]

                # predict the 68 facial keypoints position
                landmarks = Predictor(gray, driver_face)

                # shows the eye keypoints (can be commented)
                Eye_det.show_eye_keypoints(
                    color_frame=frame, landmarks=landmarks)

                # compute the EAR score of the eyes
                ear = Eye_det.get_EAR(frame=gray, landmarks=landmarks)

                # compute the PERCLOS score and state of tiredness
                tired, perclos_score = Scorer.get_PERCLOS(ear)

                # compute the Gaze Score
                gaze = Eye_det.get_Gaze_Score(
                    frame=gray, landmarks=landmarks)

                # compute the head pose
                frame_det, roll, pitch, yaw = Head_pose.get_pose(
                    frame=frame, landmarks=landmarks)

                # if the head pose estimation is successful, show the results
                if frame_det is not None:
                    frame = frame_det


                # show the real-time EAR score
                if ear is not None:
                    cv2.putText(frame, "EAR:" + str(round(ear, 3)), (10, 50),
                                cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 1, cv2.LINE_AA)

                # show the real-time Gaze Score
                if gaze is not None:
                    cv2.putText(frame, "Gaze Score:" + str(round(gaze, 3)), (10, 80),
                                cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 1, cv2.LINE_AA)

                # show the real-time PERCLOS score
                cv2.putText(frame, "PERCLOS:" + str(round(perclos_score, 3)), (10, 110),
                            cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 1, cv2.LINE_AA)
                
                # if the driver is tired, show and alert on screen
                if tired:  
                    cv2.putText(frame, "TIRED!", (10, 280),
                                cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1, cv2.LINE_AA)

                # evaluate the scores for EAR, GAZE and HEAD POSE
                asleep, looking_away, distracted = Scorer.eval_scores(
                    ear, gaze, roll, pitch, yaw)  

                # if the state of attention of the driver is not normal, show an alert on screen
                if asleep:
                    cv2.putText(frame, "ASLEEP!", (10, 310),
                                cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1, cv2.LINE_AA)
                if looking_away:
                    cv2.putText(frame, "LOOKING AWAY!", (10, 320),
                                cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1, cv2.LINE_AA)
                if distracted:
                    cv2.putText(frame, "DISTRACTED!", (10, 340),
                                cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1, cv2.LINE_AA)



                # --- FAKE SLEEP DETECTION LOGIC ---
                fake_alert = False

                # 1. Sudden eye closure after being active (possible fake)
                if ear < 0.2 and active > 15 and drowsy < 3 and sleepy < 3:
                    fake_alert = True

                # 2. Head very stable while eyes closed (not realistic for real drowsiness)
                pitch_variation = abs(pitch) + abs(yaw)
                if ear < 0.2 and pitch_variation < 3:
                    fake_alert = True

                # 3. (Optional) Short fake yawn detection using MAR
                if 'MAR' in locals() and MAR > 0.6 and MAR_duration < 0.5:
                    fake_alert = True

                # If any fake condition detected
                if fake_alert:
                    cv2.putText(frame, "FAKE SLEEP DETECTED!", (10, 380),
                                cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
                    if beep_sound:
                        beep_sound.play()









                if(ear>0.27):
                    active+=1
                    drowsy=0
                    sleepy=0
                    if(active>10):
                        cv2.putText(frame, "active", (100,340),cv2.FONT_HERSHEY_COMPLEX,2,(255,0,0),2,cv2.LINE_AA)
                     

                elif(ear<0.27 and ear>0.21):
                    drowsy+=1
                    active=0
                    sleepy=0
                    if(drowsy>10):
                        cv2.putText(frame, "Drowsy", (100,340),cv2.FONT_HERSHEY_COMPLEX,2,(255,0,0),2,cv2.LINE_AA)
                        if beep_sound:
                            beep_sound.play()
                else:
                    sleepy+=1
                    drowsy=0
                    active=0
                    if(sleepy>10):
                        cv2.putText(frame, "sleepy", (100,340),cv2.FONT_HERSHEY_COMPLEX,2,(255,0,0),2,cv2.LINE_AA)
                        if beep_sound:
                            beep_sound.play()




            cv2.imshow("Frame", frame)  # show the frame on screen

        # if the key "q" is pressed on the keyboard, the program is terminated
        if cv2.waitKey(20) & 0xFF == ord('q'):
            break
        

    cap.release()
    cv2.destroyAllWindows()

    return


if __name__ == "__main__":
    main()
