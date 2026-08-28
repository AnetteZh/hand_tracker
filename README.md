# hand_tracker
Tracker that detects and counts fingers on 2 hands max)

## Technology stack:
* MediaPipe Hands - detects and extracts hands' key points
* XGBoostClassifier -  determines the number of fingers on the video with the help of key points
* Streamlit + WebRTC - video stream transmission with minimal delay
* Docker - builds a container with everything essential to run the app locally


### Dataset
Dataset was collected manually (the script is in the repo) with the help of mediapipe hands for 1 hand max. The algorithm extracted key points when pressing a  number on the keyboard corresponding to the number of the fingers on the hand at the moment.

The key points were normalized relative to the base of the hand.

It contains 1677 samples with 63 key points.

Here's the distribution of classes in the dataset
<img width="1292" height="525" alt="newplot (30)" src="https://github.com/user-attachments/assets/a9e12439-7a38-466b-9088-b912e64a90b5" />

The classifier confused classes 1, 2, 3, so it was decided to add more samples of them.

###  Feature engineering
To improve classification quality additional features were added. The Euclidian distance from the fingertips to the base of the hand and the angles between the phalanges of the fingers were calculated.

### Classifier training 
Here's a path of improvement of the classifier's quality:
* Raw dataset (w/o feature engineering) with Random forest - accuracy 70%
* Raw dataset (w/o feature engineering) with Random forest + grid search - accuracy 75%
* The Euclidian distance from the fingertips to the base of the hand + Random Forest + grid search + additional samples of classes 1, 2, 3 - accuracy 87%
* The Euclidian distance + the angles + XGBoost - accuracy 93%

The confusion matrix of the final model is presented below:
<img width="558" height="490" alt="image" src="https://github.com/user-attachments/assets/9ad7605f-c39b-468b-b947-21417412b812" />

As you can see, the model still confuses classes 1, 2, 3 but not that often as it used to. 

The classifier was then saved and converted into onnx to speed up the inference.

## How to run the app locally
1. Install the 'app' directory on your computer
2. Run the command below in the terminal

```
docker build -t finger-counter-app .
```
3. Wait till it's done and run the following
```
docker run -d -p 8501:8501 --name finger_counter finger-counter-app
```
4. open 'http://localhost:8501/' in your browser and have fun!

<img width="1686" height="691" alt="image" src="https://github.com/user-attachments/assets/d02f824c-371b-46bf-bec0-cf701cb68d31" />



