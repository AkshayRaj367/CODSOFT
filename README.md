# CodSoft AI Internship — All 5 Tasks
**Author:** Akshay Raj  
**GitHub:** https://github.com/AkshayRaj367/CODSOFT

---

## 📁 File Structure

```
CODSOFT/
│
├── task1_chatbot.py                  # Rule-Based Chatbot
├── task2_tictactoe.py                # Tic-Tac-Toe AI (Minimax + Alpha-Beta)
├── task3_image_captioning.py         # Image Captioning (VGG16 + LSTM)
├── task4_recommendation_system.py    # Recommendation System
├── task5_face_detection.py           # Face Detection & Recognition
└── README.md
```

---

## Task 1 — Chatbot with Rule-Based Responses

**Concept:** Pattern matching with `re` module. Predefined intents → responses.

**Run:**
```bash
python task1_chatbot.py
```

**No extra installs needed** — uses Python standard library only.

---

## Task 2 — Tic-Tac-Toe AI

**Concept:** Minimax algorithm with Alpha-Beta Pruning. The AI is **unbeatable**.

**Run:**
```bash
python task2_tictactoe.py
```

**No extra installs needed** — pure Python.

---

## Task 3 — Image Captioning

**Concept:** VGG16 extracts image features → LSTM decoder generates captions.

**Dataset:** [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k)  
Download and place:
```
Flickr8k_text/captions.txt
Flickr8k_Dataset/*.jpg
```

**Install:**
```bash
pip install tensorflow numpy pillow tqdm matplotlib
```

**Train:**
```bash
python task3_image_captioning.py
```

**Predict (after training):**
```bash
python task3_image_captioning.py predict path/to/image.jpg
```

---

## Task 4 — Recommendation System

**Concept:** Three approaches implemented:
- **Collaborative Filtering** — user similarity (cosine)
- **Content-Based Filtering** — TF-IDF on movie genres
- **Hybrid** — weighted blend of both

**Dataset:** [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/)  
Download and place:
```
ml-latest-small/ratings.csv
ml-latest-small/movies.csv
```
*(Auto-generates synthetic demo data if dataset not found)*

**Install:**
```bash
pip install pandas numpy scikit-learn
```

**Run:**
```bash
python task4_recommendation_system.py
```

---

## Task 5 — Face Detection & Recognition

**Concept:**  
- **Detection:** OpenCV DNN with Caffe SSD model (auto-downloads ~10 MB)
- **Recognition:** `face_recognition` library (dlib ResNet-34 embeddings)

**Install:**
```bash
pip install opencv-python face-recognition numpy imutils
# Linux: sudo apt install build-essential cmake
```

**Commands:**
```bash
# Live webcam detection
python task5_face_detection.py

# Detect faces in a static image
python task5_face_detection.py --image photo.jpg

# Register a new face
python task5_face_detection.py --register "Your Name" face_photo.jpg

# Live webcam with recognition (register first)
python task5_face_detection.py --recognize
```

---

## Quick Install — All Dependencies

```bash
pip install tensorflow numpy pillow tqdm matplotlib pandas scikit-learn opencv-python face-recognition imutils
```

---

## Notes

- Task 1 & 2 run standalone with **no external packages**.
- Task 3 requires GPU (or patience on CPU). Feature extraction is cached in `features.pkl`.
- Task 4 works out-of-the-box with synthetic data if MovieLens isn't downloaded.
- Task 5 auto-downloads the face detector model on first run.
