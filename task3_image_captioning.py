"""
TASK 3: IMAGE CAPTIONING
CodSoft AI Internship Project
Author: Akshay Raj

Uses:
  - VGG16 (pretrained) for image feature extraction
  - LSTM-based decoder to generate captions
  - Flickr8k dataset (or any caption CSV + image folder)

Directory structure expected:
  ├── task3_image_captioning.py
  ├── Flickr8k_text/
  │     └── captions.txt          # image,caption (one per line, with header)
  └── Flickr8k_Dataset/           # JPEG images
  

Run training:
  python task3_image_captioning.py

Run prediction:
  python task3_image_captioning.py predict your_image.jpg

IMPORTANT: Delete features.pkl and tokenizer.pkl if switching from demo to real data.
"""

import os
import re
import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, Add
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical


# Fix UnicodeEncodeError on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

CAPTIONS_FILE  = "Flickr8k_text/captions.txt"
IMAGES_DIR     = "Flickr8k_Dataset/"
FEATURES_FILE  = "features.pkl"
TOKENIZER_FILE = "tokenizer.pkl"
MODEL_FILE     = "caption_model.keras"

VOCAB_SIZE     = 8000
MAX_LENGTH     = 34
EMBED_DIM      = 256
UNITS          = 256
EPOCHS         = 20
BATCH_SIZE     = 64


# ─────────────────────────────────────────────
#  1. Load & Clean Captions
# ─────────────────────────────────────────────

def load_captions(filepath: str) -> dict:
    """Returns {image_name: [list of captions]}."""
    if not os.path.exists(filepath):
        print(f"  [WARNING] Captions file not found at {filepath}. Generating demo data...")
        print("  [INFO] Download Flickr8k from https://www.kaggle.com/datasets/adityajn105/flickr8k")
        return _generate_demo_captions()

    mapping = {}
    with open(filepath, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
        # Auto-detect delimiter: comma or tab
        delimiter = "\t" if "\t" in first_line else ","
        # If first line looks like a header (no image extension), skip it
        if not first_line.split(delimiter)[0].strip().lower().endswith((".jpg", ".jpeg", ".png")):
            pass  # already skipped by readline
        else:
            # First line was actual data — reprocess it
            parts = first_line.split(delimiter, 1)
            if len(parts) == 2:
                mapping.setdefault(parts[0].strip(), []).append(parts[1].strip())

        for line in f:
            parts = line.strip().split(delimiter, 1)
            if len(parts) != 2:
                continue
            image, caption = parts[0].strip(), parts[1].strip()
            mapping.setdefault(image, []).append(caption)

    print(f"  Loaded captions for {len(mapping)} images.")
    return mapping


def _generate_demo_captions() -> dict:
    """Synthetic captions for demo/testing."""
    return {
        "img1.jpg": ["a dog sits on the grass", "a brown dog playing in the park"],
        "img2.jpg": ["a cat laying on the couch", "a tabby cat resting indoors"],
        "img3.jpg": ["a sunset over the ocean", "the sun setting on the horizon"],
        "img4.jpg": ["a person hiking in the mountains", "a hiker walking on a mountain trail"],
        "img5.jpg": ["a bicycle parked near a tree", "a red bike next to a tall tree"],
    }


def clean_captions(mapping: dict) -> dict:
    """Lowercase, remove punctuation, wrap with start/end tokens."""
    cleaned = {}
    for image, captions in mapping.items():
        new_caps = []
        for cap in captions:
            cap = cap.lower()
            cap = re.sub(r"[^a-z\s]", "", cap)
            cap = re.sub(r"\s+", " ", cap).strip()
            if cap:
                cap = "startseq " + cap + " endseq"
                new_caps.append(cap)
        if new_caps:
            cleaned[image] = new_caps
    return cleaned


# ─────────────────────────────────────────────
#  2. Extract Image Features with VGG16
# ─────────────────────────────────────────────

def extract_features(images_dir: str) -> dict:
    """Extract (4096,) feature vector per image using VGG16."""
    if not os.path.exists(images_dir):
        print(f"  [WARNING] Images directory not found at {images_dir}. Generating demo features...")
        return _generate_demo_features()

    base = VGG16()
    extractor = Model(inputs=base.inputs, outputs=base.layers[-2].output)

    features = {}
    image_files = [f for f in os.listdir(images_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    for img_name in tqdm(image_files, desc="Extracting features"):
        path = os.path.join(images_dir, img_name)
        try:
            img = Image.open(path).resize((224, 224)).convert("RGB")
            arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)
            arr = preprocess_input(arr)
            feat = extractor.predict(arr, verbose=0)
            features[img_name] = feat[0]  # shape (4096,)
        except Exception as e:
            print(f"  Skipping {img_name}: {e}")

    print(f"  Extracted features for {len(features)} images.")
    return features


def _generate_demo_features() -> dict:
    np.random.seed(42)
    return {f"img{i}.jpg": np.random.randn(4096).astype(np.float32) for i in range(1, 6)}


# ─────────────────────────────────────────────
#  3. Build Tokenizer
# ─────────────────────────────────────────────

def build_tokenizer(captions: dict) -> Tokenizer:
    all_captions = [cap for caps in captions.values() for cap in caps]
    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<unk>")
    tok.fit_on_texts(all_captions)
    print(f"  Vocabulary size: {len(tok.word_index)}")
    return tok


# ─────────────────────────────────────────────
#  4. Data Generator
# ─────────────────────────────────────────────

def data_generator(captions, features, tokenizer, max_len, vocab_size, batch_size):
    """Yields ((img_features, seq_input), next_word_one_hot) batches."""
    image_ids = [img for img in captions if img in features]

    while True:
        for start in range(0, max(1, len(image_ids)), batch_size):
            X1, X2, y = [], [], []
            batch_ids = image_ids[start: start + batch_size]
            for img_id in batch_ids:
                feat = features[img_id]
                for cap in captions[img_id]:
                    seq = tokenizer.texts_to_sequences([cap])[0]
                    for i in range(1, len(seq)):
                        in_seq = pad_sequences([seq[:i]], maxlen=max_len)[0]
                        out_word = to_categorical([seq[i]], num_classes=vocab_size)[0]
                        X1.append(feat)
                        X2.append(in_seq)
                        y.append(out_word)
            if X1:
                yield (
                    (np.array(X1, dtype=np.float32), np.array(X2, dtype=np.int32)),
                    np.array(y, dtype=np.float32)
                )


def count_training_pairs(captions, features, tokenizer):
    """Count total (sequence, next_word) pairs for steps calculation."""
    total = 0
    for img_id, caps in captions.items():
        if img_id not in features:
            continue
        for cap in caps:
            seq = tokenizer.texts_to_sequences([cap])[0]
            total += max(0, len(seq) - 1)
    return total


# ─────────────────────────────────────────────
#  5. Caption Model Architecture
# ─────────────────────────────────────────────

def build_model(vocab_size: int, max_len: int) -> Model:
    # Image feature encoder
    inputs1 = Input(shape=(4096,))
    fe1 = Dropout(0.4)(inputs1)
    fe2 = Dense(UNITS, activation="relu")(fe1)

    # Caption sequence encoder
    inputs2 = Input(shape=(max_len,))
    se1 = Embedding(vocab_size, EMBED_DIM, mask_zero=True)(inputs2)
    se2 = Dropout(0.4)(se1)
    se3 = LSTM(UNITS)(se2)

    # Decoder
    decoder1 = Add()([fe2, se3])
    decoder2 = Dense(UNITS, activation="relu")(decoder1)
    outputs = Dense(vocab_size, activation="softmax")(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    model.summary()
    return model


# ─────────────────────────────────────────────
#  6. Caption Generation (Greedy Search)
# ─────────────────────────────────────────────

def generate_caption(model, tokenizer, photo_feature, max_len: int) -> str:
    in_text = "startseq"
    idx_to_word = {v: k for k, v in tokenizer.word_index.items()}

    for _ in range(max_len):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_len)
        pred = model.predict([photo_feature.reshape(1, -1), seq], verbose=0)
        next_idx = int(np.argmax(pred))
        next_word = idx_to_word.get(next_idx)
        if next_word is None or next_word == "endseq":
            break
        in_text += " " + next_word

    caption = in_text.replace("startseq", "").strip()
    return caption if caption else "could not generate caption"


# ─────────────────────────────────────────────
#  7. Visualise
# ─────────────────────────────────────────────

def show_caption(image_path: str, caption: str):
    img = Image.open(image_path)
    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(caption, fontsize=14, wrap=True, color="navy")
    plt.tight_layout()
    plt.savefig("caption_output.png", dpi=150)
    plt.show()
    print(f"\n  Caption: {caption}\n")


# ─────────────────────────────────────────────
#  Main: Train
# ─────────────────────────────────────────────

def train():
    print("\n[1/4] Loading & cleaning captions...")
    raw = load_captions(CAPTIONS_FILE)
    captions = clean_captions(raw)
    if not captions:
        print("  [ERROR] No valid captions found. Check your captions file format.")
        return

    print("[2/4] Extracting image features (this may take a while)...")
    if os.path.exists(FEATURES_FILE):
        with open(FEATURES_FILE, "rb") as f:
            features = pickle.load(f)
        print(f"  Loaded cached features for {len(features)} images.")

        # Auto-recover from stale demo cache by checking overlap with current captions.
        overlap = sum(1 for img_id in raw if img_id in features)
        if overlap == 0:
            print("  [INFO] Cached features do not match current captions. Rebuilding cache...")
            features = extract_features(IMAGES_DIR)
            with open(FEATURES_FILE, "wb") as f:
                pickle.dump(features, f)
            print(f"  Saved rebuilt features to {FEATURES_FILE}")
    else:
        features = extract_features(IMAGES_DIR)
        with open(FEATURES_FILE, "wb") as f:
            pickle.dump(features, f)
        print(f"  Saved features to {FEATURES_FILE}")

    # Filter captions to only images that have features
    captions = {k: v for k, v in captions.items() if k in features}
    if not captions:
        print("  [ERROR] No overlap between captions and extracted features.")
        print("  [HINT] Delete features.pkl if you switched from demo to real data.")
        return

    print("[3/4] Building tokenizer and model...")
    tokenizer = build_tokenizer(captions)
    with open(TOKENIZER_FILE, "wb") as f:
        pickle.dump(tokenizer, f)

    vocab_size = min(VOCAB_SIZE, len(tokenizer.word_index) + 1)
    max_len = MAX_LENGTH

    model = build_model(vocab_size, max_len)

    # Correctly count training pairs for steps_per_epoch
    total_pairs = count_training_pairs(captions, features, tokenizer)
    steps = max(1, total_pairs // BATCH_SIZE)
    print(f"  Total training pairs: {total_pairs} | Steps/epoch: {steps}")

    print(f"[4/4] Training for {EPOCHS} epochs ({steps} steps/epoch)...")

    dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(captions, features, tokenizer, max_len, vocab_size, BATCH_SIZE),
        output_signature=(
            (
                tf.TensorSpec(shape=(None, 4096), dtype=tf.float32),
                tf.TensorSpec(shape=(None, max_len), dtype=tf.int32),
            ),
            tf.TensorSpec(shape=(None, vocab_size), dtype=tf.float32),
        ),
    )

    model.fit(dataset, epochs=EPOCHS, steps_per_epoch=steps, verbose=1)
    model.save(MODEL_FILE)
    print(f"\n  [SUCCESS] Model saved to {MODEL_FILE}")


# ─────────────────────────────────────────────
#  Main: Predict
# ─────────────────────────────────────────────

def predict(image_path: str):
    # Guard checks
    if not os.path.exists(image_path):
        print(f"  [ERROR] Image not found: {image_path}")
        return
    if not os.path.exists(MODEL_FILE):
        print(f"  [ERROR] No trained model found at {MODEL_FILE}. Run training first.")
        return
    if not os.path.exists(TOKENIZER_FILE):
        print(f"  [ERROR] Tokenizer not found at {TOKENIZER_FILE}. Run training first.")
        return

    print(f"  Loading model and tokenizer...")
    with open(TOKENIZER_FILE, "rb") as f:
        tokenizer = pickle.load(f)

    # Extract feature for the given image
    base = VGG16()
    extractor = Model(inputs=base.inputs, outputs=base.layers[-2].output)

    img = Image.open(image_path).resize((224, 224)).convert("RGB")
    arr = preprocess_input(np.expand_dims(np.array(img, "float32"), 0))
    feat = extractor.predict(arr, verbose=0)[0]

    model = load_model(MODEL_FILE)
    caption = generate_caption(model, tokenizer, feat, MAX_LENGTH)
    show_caption(image_path, caption)


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        img_path = sys.argv[2] if len(sys.argv) > 2 else "sample.jpg"
        predict(img_path)
    else:
        train()