# Stage 3: CNN Improvement Using Data Augmentation

## 1. Objective

The objective of this stage was to improve the generalization capability of the baseline Convolutional Neural Network (CNN) by implementing data augmentation techniques and evaluating their impact on CIFAR-10 image classification.

## 2. Dataset Information

- Dataset: CIFAR-10
- Training images: 50,000
- Testing images: 10,000
- Number of classes: 10
- Image dimensions: 32 × 32 pixels
- Image channels: RGB (3 channels)

## 3. Problem Identification

The baseline CNN achieved 89.48% training accuracy and 77.48% testing accuracy.

The difference between training and testing accuracy indicated overfitting. The model performed better on training images than on previously unseen images.

To address this issue, data augmentation was introduced.

## 4. Data Augmentation Techniques

Two augmentation techniques were implemented using PyTorch torchvision transforms.

### 4.1 Random Crop

- Applied padding of 4 pixels.
- Randomly cropped the image back to 32 × 32 pixels.
- Helped the model learn from objects appearing at slightly different positions.

### 4.2 Random Horizontal Flip

- Randomly flipped training images horizontally.
- Introduced additional variations into the training dataset.
- Improved exposure to different object orientations.

### 4.3 Testing Preprocessing

Data augmentation was applied only to training images. Testing images received tensor conversion and normalization without random transformations.

## 5. Model Training Configuration

| Parameter | Configuration |
|---|---|
| Architecture | Custom EdgeVisionCNN |
| Framework | PyTorch |
| Hardware | NVIDIA GeForce GTX 1650 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Cross Entropy Loss |
| Batch size | 64 |
| Epochs | 10 |
| Input shape | 3 × 32 × 32 |
| Output classes | 10 |

## 6. Experimental Results

The baseline and augmented CNN models were evaluated using the same CIFAR-10 test dataset.

| Metric | Baseline CNN | Augmented CNN |
|---|---:|---:|
| Training accuracy | 89.48% | 75.90% |
| Test accuracy | 77.48% | 77.50% |
| Generalization gap | 12.00 percentage points | 1.60 percentage points |
| Model parameters | 620,362 | 620,362 |

## 7. Per-Class Accuracy

The augmented CNN achieved the following classification accuracy:

| CIFAR-10 Class | Accuracy |
|---|---:|
| Airplane | 85.10% |
| Automobile | 85.80% |
| Bird | 66.30% |
| Cat | 47.20% |
| Deer | 80.80% |
| Dog | 73.60% |
| Frog | 82.70% |
| Horse | 84.20% |
| Ship | 80.60% |
| Truck | 88.70% |

The strongest classification performance was observed for truck, automobile and airplane.

Cat classification had the lowest accuracy, indicating difficulty distinguishing visually similar animal categories.

## 8. Confusion Matrix Analysis

The confusion matrix was generated to examine classification errors.

A notable observation was the confusion between cat and dog images. Out of 1,000 actual cat images, 220 were classified as dogs.

This indicates that the current CNN has difficulty distinguishing certain visually similar categories.

## 9. Inference Performance

Preliminary single-image inference measurements were collected on the development laptop.

| Measurement | Augmented CNN |
|---|---:|
| CPU latency | 0.438 ms |
| GPU latency | 0.589 ms |
| Model parameters | 620,362 |
| Checkpoint size | 2,485,925 bytes |

These measurements represent laptop performance and must not be interpreted as Android inference performance.

The checkpoint size is approximately 2.37 MiB (2.49 MB in decimal units).

## 10. Result Analysis

Data augmentation reduced the generalization gap from 12.00 to 1.60 percentage points.

Training accuracy decreased from 89.48% to 75.90%, while test accuracy remained nearly unchanged, increasing slightly from 77.48% to 77.50%.

These observations suggest that data augmentation reduced overfitting without producing a meaningful improvement in overall test accuracy.

## 11. Conclusion

Stage 3 successfully implemented data augmentation and evaluated its impact on the EdgeVision CNN model.

Random cropping and horizontal flipping reduced the difference between training and testing accuracy while maintaining approximately the same overall test accuracy.

The experiment provided practical experience with CNN generalization, overfitting analysis, confusion matrices and model evaluation.

## 12. Limitations and Future Improvements

- Only one augmented training run was conducted.
- A separate validation dataset was not used.
- Multiple random seeds and repeated experiments are needed for stronger conclusions.
- Cat and dog classification requires further improvement.
- Latency measurements need repeated benchmarking.
- Android performance has not yet been measured.

Future work will explore MobileNetV3-Small, model quantization, model export and offline Android inference.

