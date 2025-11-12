## OVERVIEW

DeepGuard AI leverages an ensemble of EfficientNetB0, Xception, and ResNet50 models to classify input images as real or fake with high accuracy.
When a fake image is detected, the system automatically embeds a tamper-proof “DEEPFAKE” watermark using a DWT-SVD watermarking method.
The entire pipeline is exposed through a FastAPI/Flask REST interface, supporting both image URLs and base64-encoded images for seamless integration.

## FEATURES

1) Real-Time Deepfake Detection:
Ensemble architecture combining EfficientNetB0, Xception, and ResNet50 for robust and accurate image forensics.

2) Tamper-Proof Watermarking:
Integrates DWT-SVD watermarking to visually and securely label manipulated content.

3) High-Accuracy Ensemble:
Achieved 93–95 % classification accuracy across FaceForensics++, DFDC, and Kaggle datasets.

4) Secure & Scalable API:
Flask/FastAPI-based endpoint supporting URL and base64 image uploads for real-world applications.

5) Error-Resilient Input Handling:
Gracefully manages corrupted or unsupported files during real-time analysis.



## Model Training 

- Datasets: FaceForensics++, Kaggle Deepfake Dataset, DFDC Preview

- Input size: 96×96

- Optimizer: Adam

- Loss: Binary Cross-Entropy

- Epochs: 25–30 with early stopping

- Split: 80 % train / 10 % validation / 10 % test

- Techniques: Data augmentation (flip, rotation, zoom, brightness)

- Output: Ensemble-averaged confidence score and prediction label

## RESULTS 

| Model                       | Accuracy    | Inference Time/Image |
| :-------------------------- | :---------- | :------------------- |
| Xception                    | 88 %        | 1.6 s                |
| EfficientNetB0              | 91 %        | 1.5 s                |
| ResNet50                    | 90 %        | 1.4 s                |
| *DeepGuard AI (Ensemble)* | *93–95 %* | *1.4 s*            |


## LIMITATIONS

- Limitations & Future Work

- Currently optimized for facial image detection; video and non-face content support under development.

- High-quality, adversarial deepfakes may reduce accuracy slightly.

- Future plans include real-time video stream analysis and multi-modal fake detection.

## TECH STACK

- Languages: Python

- Frameworks: TensorFlow, Keras, Flask / FastAPI

- Models: EfficientNetB0, Xception, ResNet50 (Ensemble)

- Libraries: OpenCV, NumPy, Pillow, scikit-learn

- Other: DWT-SVD Watermarking, FaceForensics++ Dataset, Matplotlib

  ## CITATION

  Gowroju S., Kaushik G., Harshith Reddy, Vishnupriya M. & Krishna Teja V. (2024).
DeepGuard AI: Real-Time Deepfake Detection and Tamper-Proof Watermarking System.


## SETUP INSTRUCTIONS
git clone https://github.com/<yourusername>/DeepGuard-AI.git
cd DeepGuard-AI
pip install -r requirements.txt
python app.py


## FUTURE SCOPE 
Future Scope

- Integration with real-time video stream deepfake analysis

- Explainable AI layer for transparency of model decisions

- Blockchain-based watermark verification for decentralized authenticity proofs
