# Face Mask Detection (CNN)

Convolutional neural network that classifies faces into three classes: **with mask**, **without mask** and **mask worn incorrectly**.
Faces are cropped from annotated images using their bounding boxes and classified by a CNN trained from scratch with TensorFlow/Keras.
Developed for the Special Topics course.

## Approach
1. **Preprocessing:** parse the Pascal VOC XML annotations, crop every labelled face, resize it to 224×224 and scale pixels to [0, 1]
2. **Split:** 70% train / 15% validation / 15% test (2,850 / 611 / 611 faces)
3. **Model:** 3 × (Conv2D + MaxPooling) blocks (32, 64, 128 filters), then Dense(128), Dropout(0.5) and a softmax output
4. **Training:** Adam, categorical cross-entropy, 20 epochs, batch size 32
5. **Evaluation:** accuracy and loss curves, classification report, confusion matrix, sample predictions

## Results
Recorded in the notebook on the 611-face test set:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| with_mask | 0.95 | 0.97 | 0.96 | 480 |
| without_mask | 0.83 | 0.87 | 0.85 | 111 |
| mask_weared_incorrect | 0.43 | 0.15 | 0.22 | 20 |
| **Overall accuracy** | | | **0.92** | 611 |

The incorrectly-worn class has very few samples (about 3% of the faces), so it is the weakest class. Class weighting or oversampling would be the next step.

## Dataset
[Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) (Kaggle), 853 images with Pascal VOC annotations.
It is not included in this repository. Download it and place it as:

```
data/
├── annotations/   *.xml
└── images/        *.png
```

## Getting started
```bash
pip install -r requirements.txt
jupyter notebook notebooks/face_mask_classification_cnn.ipynb
```

---

# Yüz Maskesi Tespiti (CNN)

Yüzleri üç sınıfa ayıran bir evrişimli sinir ağı: **maskeli**, **maskesiz** ve **maskeyi yanlış takmış**.
Yüzler, etiketli görüntülerden sınırlayıcı kutularına göre kırpılıyor ve TensorFlow/Keras ile sıfırdan eğitilen bir CNN ile sınıflandırılıyor.
Special Topics dersi için geliştirildi.

## Yöntem
1. **Ön işleme:** Pascal VOC XML etiketleri okunuyor. Etiketli her yüz kırpılıyor, 224×224 boyutuna getiriliyor ve pikseller [0, 1] aralığına ölçekleniyor
2. **Bölme:** %70 eğitim / %15 doğrulama / %15 test (2.850 / 611 / 611 yüz)
3. **Model:** 3 adet (Conv2D + MaxPooling) bloğu (32, 64, 128 filtre), ardından Dense(128), Dropout(0.5) ve softmax çıkış katmanı
4. **Eğitim:** Adam, categorical cross-entropy, 20 epoch, batch boyutu 32
5. **Değerlendirme:** doğruluk ve kayıp grafikleri, sınıflandırma raporu, karmaşıklık matrisi, örnek tahminler

## Sonuçlar
Notebook'ta kayıtlı, 611 yüzlük test seti üzerinde **genel doğruluk %92**.
Maskeli (F1 0,96) ve maskesiz (F1 0,85) sınıfları iyi ayırt ediliyor. Maskeyi yanlış takma sınıfında çok az örnek olduğu (%3) için bu sınıfın başarısı düşük (F1 0,22). Bir sonraki adım olarak sınıf ağırlıklandırma veya örnek çoğaltma uygulanabilir.

## Veri seti
[Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) (Kaggle), Pascal VOC etiketli 853 görsel.
Veri seti repoya dahil değil. İndirip yukarıdaki `data/` yapısına yerleştirin.

## Çalıştırma
```bash
pip install -r requirements.txt
jupyter notebook notebooks/face_mask_classification_cnn.ipynb
```
