# Applied Machine Learning & Deep Learning — Traffic & Road-Safety Portfolio

Projects from the **SDAIA × Tuwaiq Academy T5 Data Science & AI Bootcamp** (Riyadh, Jul–Oct 2024, 12 weeks full-time). The portfolio covers the full modern ML stack — data analysis, classical machine learning, deep learning, computer vision, NLP and Transformers — applied mostly to **traffic and road-safety problems**.

> Notebooks were built during the bootcamp and **revised and completed in December 2026**: bugs fixed, missing parts finished and every exam question answered. All outputs shown come from real runs on the actual data. Classical-ML notebooks ran locally, and deep-learning notebooks ran on Google Colab with a GPU.

## 📂 Projects

| # | Project | Week | Techniques | Key result |
|---|---|---|---|---|
| 01 | [Road-accident EDA](01_road_accidents_eda/road_accidents_eda.ipynb) 📊 | 1 | Cleaning, EDA, visualisation | Night accidents are 21% serious/fatal vs 15% by day |
| 02 | [Traffic index across 11 Middle-East cities](02_traffic_index_eda/traffic_index_eda.ipynb) 📊 | 1 | Time-based EDA, heatmaps | Riyadh and Dubai most congested; evening peak 17:00–19:00 |
| 03 | [Accident-severity classification](03_accident_severity_classification/accident_severity_classification.ipynb) 📊 | 2 | LogReg, Decision Tree, SVM, KNN, imbalance handling | Decision Tree catches 48% of fatal accidents; macro-F1 up to 0.39 |
| 04 | [Geographic clustering of UK accidents](04_accident_clustering_pca/accident_clustering_pca.ipynb) 📊 | 3 | K-Means, elbow + silhouette, PCA | 4 regions, silhouette 0.545 |
| 05 | [Traffic-situation prediction with ensembles](05_traffic_jam_ensembles/traffic_jam_ensembles.ipynb) 📊 | 3 | Bagging, Gradient Boosting, Stacking | 89.4% accuracy; time-based validation check |
| 06 | [Bus breakdown vs delay — ANN](06_bus_delay_ann/bus_breakdown_ann.ipynb) 📊 | 4 | Keras MLP, class weights, leakage detection, threshold tuning | ROC-AUC 0.979; 95.3% accuracy, breakdown F1 0.80 |
| 07 | [Traffic-sign recognition (43 classes) — CNN](07_traffic_sign_cnn/traffic_sign_cnn.ipynb) 📊 | 4 | CNN, augmentation, BatchNorm | **98.2%** on a separate unseen image set (99.9% on the held-out split) |
| 08 | [Traffic jam vs empty street — CNN](08_traffic_jam_image_cnn/traffic_jam_image_cnn.ipynb) 👥 | 4 | CNN, augmentation, Grad-CAM *(team mini-project)* | 86.4% validation accuracy |
| 09 | [Hourly traffic-volume forecasting](09_traffic_volume_forecasting/traffic_volume_forecasting.ipynb) 📊 | 5 | LSTM vs GRU vs seasonal-naive baseline | GRU: MAE −17%, RMSE −41% vs baseline |
| 10 | [Vehicle counting at a roundabout — YOLO](10_yolo_vehicle_counting/yolo_vehicle_counting.ipynb) 📊 | 6 | YOLO + ByteTrack, OpenCV, exit ROIs | 32 exits counted per street in an aerial video |
| 11 | [Arabic CBOW word embeddings](11_arabic_cbow_embeddings/arabic_cbow_embeddings.ipynb) 👥 | 7 | word2vec (CBOW) from scratch *(team exercise)* | — |
| 12 | [Arabic sentiment analysis (100k reviews)](12_arabic_sentiment_birnn/arabic_sentiment_birnn.ipynb) | 7 | Arabic preprocessing, Bidirectional RNN | **93.6%** test accuracy |
| 13 | [SMS spam detection](13_spam_detection_bilstm/spam_detection_bilstm.ipynb) 📊 | 7 | Text cleaning, Embedding + BiLSTM | **98.8%** accuracy, spam recall 97.7%, F1 0.955 |
| 14 | [Masked-language-model fine-tuning](14_mlm_finetuning/mlm_finetuning.ipynb) | 8 | 🤗 Transformers, DistilRoBERTa | Training loss 1.34 |

👥 = team project · 📊 = re-run end-to-end in December 2026

🏁 **Capstone:** [Riyadh City Trip Planner — traffic prediction & route optimisation](https://github.com/Taher-Y/Riyadh-Traffic-Route-Optimizer) · [live demo](https://riyadh-traffic-route-optimizer-yhaqd85gsvbks9bqqjksi6.streamlit.app/)

## 🛠️ Tech stack
`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` · `TensorFlow / Keras` · `Ultralytics YOLO` · `OpenCV` · `Hugging Face Transformers` · `NLTK` · `PyArabic` · `statsmodels`

## ▶️ Running the notebooks
```bash
pip install -r requirements.txt
jupyter lab
```
Projects 01–06 include their datasets in `data/`. The others download their data from Kaggle or Google Drive in the first cell (a Kaggle API token is needed for Kaggle downloads).
