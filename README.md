# Fridge Ingredient Detection and Recipe Recommendation

Detects food ingredients in a fridge photo with YOLO26 and recommends recipes that use them.

**Team:** Ceylin Akgül, Nihal Metin 

**Course:** MTH 416 (Introduction to Visual Data Analysis), Istanbul Technical University, Fall 2026–27

[Türkçe özet](#türkçe-özet)

## How it works

1. **Preprocessing:** bilateral filter, gamma correction for dark images, and CLAHE on the HSV value channel (OpenCV).
2. **Detection:** a fine-tuned YOLO26s model finds 49 food classes.
3. **Recommendation:** recipes are ranked by the Jaccard similarity between detected and required ingredients, minus a penalty of 0.03 per missing ingredient. The recipe database has about 13,000 Epicurious recipes plus manually added Turkish dishes.
4. **Interface:** a Gradio app where the user uploads a photo, corrects the ingredient list and gets recipes.

## Results

Test set: 1,038 in-fridge images. Augmented copies of the same source photo were kept in the same split to prevent leakage.

| Model | Architecture | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|---|
| D (earlier model) | YOLO26n | 0.352 | 0.264 | 0.758 | 0.320 |
| **F (final model)** | YOLO26s | **0.713** | 0.556 | 0.747 | 0.665 |
| F with test-time augmentation | YOLO26s | 0.730 | 0.559 | 0.758 | 0.693 |

On the Fridge Object test set (1,331 images), model F reached mAP@50 = 0.833.

### What we learned

- **Domain shift matters most.** Model D scored 0.800 on the dataset it was trained on, but 0.445 on an initial 47-image in-fridge test. Adding in-fridge images to the training data was the most effective fix.
- **Classical preprocessing barely changed overall accuracy** (mAP@50 0.788 without it, 0.789 with it). It helped some classes and hurt others.

### Limitations

- On 100 photos of real home fridges, the intermediate model E scored only mAP@50 = 0.224. The final model F has not been measured on this set yet.
- Packaged products, small overlapping items and similar round fruits are often missed or confused.
- Pea and grape were never detected correctly in the in-fridge test set.

## Notebooks

| File | Content |
|---|---|
| `1_tarif_oneri_sistemi.ipynb` | Data cleaning, preprocessing, models A, B and D, comparison with model E, recipe recommendation, Gradio interface |
| `2_domain_shift_E_F_modelleri.ipynb` | Class mapping, leakage check with dHash, models E and F |
| `3_nyt_gercek_ev_testi.ipynb` | Labeling and evaluation on real home fridge photos |

## Running the notebooks

The notebooks were written for Kaggle with a Tesla T4 GPU, so file paths point to Kaggle inputs.

1. Import a notebook into Kaggle and select a GPU accelerator.
2. Add the datasets below as inputs where needed.
3. Add your own Roboflow API key as a Kaggle secret named `ROBOFLOW_API_KEY`.

Main libraries: Python, Ultralytics 8.4, PyTorch, OpenCV, NumPy, pandas, Matplotlib, Roboflow, Gradio.

## Data

The datasets are not included in this repository.

| Dataset | Use |
|---|---|
| Fridge Object (Roboflow, `fridgeingredients`, v3) | Main training and test data, 9,873 images |
| object-fridge-items (Roboflow, `fridgeitems`, v1, CC BY 4.0) | In-fridge training and test data |
| COCO 2017 | 500 background images to reduce false alarms |
| NYTimes 2020 Biden/Trump Refrigerator Images (Kaggle) | 100 photos labeled by us for the real home test |
| Food Ingredients and Recipes Dataset with Images (Kaggle) | Recipe database |

## Türkçe özet

Bu proje, buzdolabı fotoğrafındaki 49 gıda sınıfını YOLO26 ile tespit eder ve bulunan malzemelere göre tarif önerir. İTÜ MTH 416 (Görsel Veri Analizine Giriş) dersi kapsamında Ceylin Akgül ve Nihal Metin tarafından geliştirildi.

Son model (F), 1.038 görüntülük buzdolabı içi test setinde mAP@50 = 0,713 aldı. Önceki model D aynı testte 0,352 almıştı. Gerçek ev buzdolabı fotoğraflarında ara model E'nin başarısı 0,224'te kaldı; F bu sette henüz ölçülmedi.
