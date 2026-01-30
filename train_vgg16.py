import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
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
# PATHS (MATCH YOUR STRUCTURE)
# =====================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_DIR, "Human Action Recognition")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train")
TEST_IMG_DIR  = os.path.join(DATA_DIR, "test")

TRAIN_CSV = os.path.join(DATA_DIR, "Training_set.csv")

# =====================================================
# CONFIG
# =====================================================
IMG_SIZE = 160
BATCH_SIZE = 16     # Safe for Windows GPU
EPOCHS = 10

# =====================================================
# LOAD CSV
# =====================================================
train_df = pd.read_csv(TRAIN_CSV)

label_names = sorted(train_df["label"].unique())
label_to_id = {name: idx for idx, name in enumerate(label_names)}
id_to_label = {v: k for k, v in label_to_id.items()}

train_df["label_id"] = train_df["label"].map(label_to_id)
NUM_CLASSES = len(label_names)

print("Classes:", label_names)

# =====================================================
# TRAIN / VAL SPLIT
# =====================================================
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
        ds = ds.shuffle(1024)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(1)
    return ds

train_ds = build_dataset(train_df, TRAIN_IMG_DIR, True)
val_ds   = build_dataset(val_df, TRAIN_IMG_DIR, False)

# =====================================================
# SANITY CHECK
# =====================================================
for images, labels in train_ds.take(1):
    print("Batch:", images.shape, labels.shape)

# =====================================================
# MODEL (VGG16 OPTIMIZED)
# =====================================================
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================================
# TRAIN
# =====================================================
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True),
    ReduceLROnPlateau(patience=2, factor=0.3),
    ModelCheckpoint("best_vgg16.keras", save_best_only=True)
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =====================================================
# FINE-TUNING
# =====================================================
base_model.trainable = True
for layer in base_model.layers[:-6]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    callbacks=callbacks
)

# =====================================================
# SAVE MODEL
# =====================================================
model.save("vgg16_human_action.keras")
print("✅ Training complete.")
