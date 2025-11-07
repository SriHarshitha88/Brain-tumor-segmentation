import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import cv2
from glob import glob
from sklearn.utils import shuffle
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, EarlyStopping, TensorBoard
from tensorflow.keras.optimizers import Adam, SGD
from sklearn.model_selection import train_test_split
from unetr_2d import build_unetr_2d
from metrics import dice_loss, dice_coef


""" UNETR  Configration """
cf = {}
cf["image_size"] = 256
cf["num_channels"] = 3
cf["num_layers"] = 12
cf["hidden_dim"] = 128
cf["mlp_dim"] = 32
cf["num_heads"] = 6
cf["dropout_rate"] = 0.1
cf["patch_size"] = 16
cf["num_patches"] = (cf["image_size"]**2)//(cf["patch_size"]**2)
cf["flat_patches_shape"] = (
    cf["num_patches"],
    cf["patch_size"]*cf["patch_size"]*cf["num_channels"]
)

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_dataset(path, split=0.1):
    """Load images and masks and split while preserving image-mask alignment."""
    X = sorted(glob(os.path.join(path, "images", "*.png")))
    Y = sorted(glob(os.path.join(path, "masks", "*.png")))

    assert len(X) == len(Y), f"Mismatched counts: {len(X)} images vs {len(Y)} masks"

    # Pair image with its corresponding mask and shuffle deterministically
    pairs = list(zip(X, Y))

    # Compute absolute counts for splits
    n = len(pairs)
    n_valid = int(n * split)
    n_test = int(n * split)

    # First split off validation
    pairs_train, pairs_valid = train_test_split(pairs, test_size=n_valid, random_state=42, shuffle=True)
    # Then split test from remaining train
    pairs_train, pairs_test = train_test_split(pairs_train, test_size=n_test, random_state=42, shuffle=True)

    # Unzip back to separate lists
    train_x, train_y = zip(*pairs_train) if pairs_train else ([], [])
    valid_x, valid_y = zip(*pairs_valid) if pairs_valid else ([], [])
    test_x,  test_y  = zip(*pairs_test)  if pairs_test  else ([], [])

    # Convert tuples to lists
    return (list(train_x), list(train_y)), (list(valid_x), list(valid_y)), (list(test_x), list(test_y))

def read_image(path):
    path = path.decode()
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    image = cv2.resize(image, (cf["image_size"], cf["image_size"]))
    image = image / 255.0

    """ Processing to patches (NumPy-based) """
    ph = cf["patch_size"]
    pw = cf["patch_size"]
    c = cf["num_channels"]
    h, w, _ = image.shape
    patches = (
        image.reshape(h // ph, ph, w // pw, pw, c)
             .swapaxes(1, 2)
             .reshape(-1, ph * pw * c)
    ).astype(np.float32)

    return patches

def read_mask(path):
    path = path.decode()
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (cf["image_size"], cf["image_size"]))
    mask = mask / 255.0
    mask = mask.astype(np.float32)
    mask = np.expand_dims(mask, axis=-1)
    return mask

def tf_parse(x, y):
    def _parse(x, y):
        x = read_image(x)
        y = read_mask(y)
        return x, y

    x, y = tf.numpy_function(_parse, [x, y], [tf.float32, tf.float32])
    x.set_shape(cf["flat_patches_shape"])
    y.set_shape([cf["image_size"], cf["image_size"], 1])
    return x, y

def tf_dataset(X, Y, batch=2):
    ds = tf.data.Dataset.from_tensor_slices((X, Y))
    ds = ds.map(tf_parse).batch(batch).prefetch(10)
    return ds


if __name__ == "__main__":
    """ Seeding """
    np.random.seed(42)
    tf.random.set_seed(42)

    """ Check GPU availability """
    gpu_devices = tf.config.list_physical_devices('GPU')
    if gpu_devices:
        print(f"GPU Detected: {len(gpu_devices)} device(s)")
        for gpu in gpu_devices:
            print(f"  - {gpu}")
        print("Training will use GPU")
    else:
        print("No GPU detected - Training will use CPU")
    print("=" * 50)

    """ Directory for storing files """
    create_dir("files")
    create_dir("logs")

    """ Hyperparameters """
    batch_size = 8
    lr = 0.1
    num_epochs = 500
    model_path = os.path.join("files", "model.h5")
    csv_path = os.path.join("files", "log.csv")

    """ Dataset """
    dataset_path = "BraTS_data"
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_dataset(dataset_path)

    print(f"Train: \t{len(train_x)} - {len(train_y)}")
    print(f"Valid: \t{len(valid_x)} - {len(valid_y)}")
    print(f"Test: \t{len(test_x)} - {len(test_y)}")

    train_dataset = tf_dataset(train_x, train_y, batch=batch_size)
    valid_dataset = tf_dataset(valid_x, valid_y, batch=batch_size)

    """ Model """
    model = build_unetr_2d(cf)
    model.compile(loss=dice_loss, optimizer=SGD(lr), metrics=[dice_coef, "acc"])
    # model.summary()

    callbacks = [
        ModelCheckpoint(model_path, verbose=1, save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-7, verbose=1),
        CSVLogger(csv_path),
        EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=False),
        TensorBoard(log_dir="logs", histogram_freq=1, write_graph=True, write_images=True)
    ]

    model.fit(
        train_dataset,
        epochs=num_epochs,
        validation_data=valid_dataset,
        callbacks=callbacks
    )
