import os
import gc
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split

# =====================================================
# GPU MEMORY SAFETY (WINDOWS)
# =====================================================
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

print("TensorFlow:", tf.__version__)
print("GPUs:", gpus)

# =====================================================
# PATHS (MATCH YOUR PROJECT)
# =====================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "Human Action Recognition")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train")
TRAIN_CSV = os.path.join(DATA_DIR, "Training_set.csv")

MODEL_PATH = os.path.join(PROJECT_DIR, "best_vgg16.keras")

# =====================================================
# CONFIG (SAFE FOR FINE-TUNING)
# =====================================================
IMG_SIZE = 160
FINE_TUNE_BATCH_SIZE = 8   # 🔥 CRITICAL
FINE_TUNE_EPOCHS = 5

# =====================================================
# LOAD CSV & LABELS
# =====================================================
train_df = pd.read_csv(TRAIN_CSV)

label_names = sorted(train_df["label"].unique())
label_to_id = {name: idx for idx, name in enumerate(label_names)}

train_df["label_id"] = train_df["label"].map(label_to_id)

train_df, val_df = train_test_split(
    train_df,
    test_size=0.2,
    stratify=train_df["label_id"],
    random_state=42
)

# =====================================================
# DATASET PIPELINE (WINDOWS SAFE)
# =====================================================
def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img)
    return img, label

def build_dataset(df, img_dir, training=True):
    paths = df["filename"].apply(lambda x: os.path.join(img_dir, x)).values
    labels = df["label_id"].values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image)

    if training:
        ds = ds.shuffle(512)

    ds = ds.batch(FINE_TUNE_BATCH_SIZE)
    ds = ds.prefetch(1)
    return ds

train_ds = build_dataset(train_df, TRAIN_IMG_DIR, True)
val_ds   = build_dataset(val_df, TRAIN_IMG_DIR, False)

# =====================================================
# CLEAN MEMORY BEFORE LOADING MODEL
# =====================================================
gc.collect()
tf.keras.backend.clear_session()

# =====================================================
# LOAD TRAINED MODEL
# =====================================================
model = tf.keras.models.load_model(MODEL_PATH)
model.summary()

# =====================================================
# UNFREEZE ONLY VGG16 block5 (SAFE)
# =====================================================
base_model = None
for layer in model.layers:
    if "vgg16" in layer.name.lower():
        base_model = layer
        break

assert base_model is not None, "❌ VGG16 backbone not found"

base_model.trainable = True
for layer in base_model.layers:
    layer.trainable = False
    if "block5" in layer.name:
        layer.trainable = True

# =====================================================
# COMPILE FOR FINE-TUNING
# =====================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================================
# CALLBACKS
# =====================================================
callbacks = [
    EarlyStopping(patience=2, restore_best_weights=True),
    ReduceLROnPlateau(patience=1, factor=0.3),
    ModelCheckpoint(
        "vgg16_finetuned.keras",
        save_best_only=True,
        monitor="val_accuracy"
    )
]

# =====================================================
# FINE-TUNE
# =====================================================
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks
)

print("✅ Fine-tuning complete. Model saved as vgg16_finetuned.keras")
