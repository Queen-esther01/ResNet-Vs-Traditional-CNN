import os
import cv2
import glob
import keras
import pathlib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from keras.optimizers import Adam
from keras.models import Sequential
from keras.utils import to_categorical
from tensorflow.keras.layers import Dropout
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
from keras.layers import Dense, Activation, Flatten, Conv2D, InputLayer, MaxPooling2D


files_to_ignore = [".DS_Store", "README.roboflow.txt", "README.dataset.txt"]
labels = ["overripe", "ripe", "rotten", "unripe"]

def view_image(image, title):
    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image)
    plt.show()
    plt.title(title)

CACHE_PATH = "data/processed.npz"

def read_data():
    # if not os.path.exists(CACHE_PATH):
    #     os.makedirs(CACHE_PATH)
    if os.path.exists(CACHE_PATH):
        print("Loading cached data...")
        cached = np.load(CACHE_PATH, allow_pickle=True)
        data = {
            'train': [cached['train_images'], cached['train_classes']],
            'valid': [cached['valid_images'], cached['valid_classes']],
            'test':  [cached['test_images'],  cached['test_classes']],
        }
        for key in data:
            print(f"{key}: {data[key][0].shape}, {data[key][1].shape}")
        return data

    test_labels = os.listdir("data")
    training_names = [file for file in test_labels if file not in files_to_ignore] # test, train, valid
    print(training_names)

    data = {}
    for folder in training_names:
        classes = []
        dataset = []
        for index, label in enumerate(labels):
            for item in sorted(glob.glob(f"data/{folder}/{label}/*")):
                img = cv2.imread(item)
                color_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(color_image, (200, 200), interpolation=cv2.INTER_AREA)
                dataset.append(resized / 255)
                classes.append(index)
        data[folder] = [np.array(dataset), np.array(classes)]

    print(data['test'][0].shape, data['test'][1].shape)
    print(data['valid'][0].shape, data['valid'][1].shape)
    print(data['train'][0].shape, data['train'][1].shape)

    np.savez_compressed(CACHE_PATH,
        train_images=data['train'][0], train_classes=data['train'][1],
        valid_images=data['valid'][0], valid_classes=data['valid'][1],
        test_images=data['test'][0],   test_classes=data['test'][1],
    )
    print(f"Cached processed data to {CACHE_PATH}")

    return data
data = read_data()

for index, label in enumerate(labels):
    print(f"Processing {label}...{index}")

def load_data(data):
    # data = np.load("data/processed.npz")
    train_images = data['train_images']
    train_classes = data['train_classes']
    valid_images = data['valid_images']
    valid_classes = data['valid_classes']
    test_images = data['test_images']
    test_classes = data['test_classes']
    print(train_images.shape, train_classes.shape, valid_images.shape, valid_classes.shape)
    return train_images, train_classes, valid_images, valid_classes, test_images, test_classes
train_images, train_classes, valid_images, valid_classes, test_images, test_classes = load_data(data)

def one_hot_encoding(y_train, y_test, y_valid):
    print(y_train.shape, y_test.shape, y_valid.shape)
    print(y_train)
    NUM_CLASSES = len(labels)
    y_train = to_categorical(y_train, NUM_CLASSES)
    y_test = to_categorical(y_test, NUM_CLASSES)
    y_valid = to_categorical(y_valid, NUM_CLASSES)
    return y_train, y_test, y_valid
train_classes, test_classes, valid_classes = one_hot_encoding(train_classes, test_classes, valid_classes)


def create_cnn_model():
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(200, 200, 3)))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), padding='same'))
    model.add(Flatten())
    model.add(Dense(100, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(4, activation='softmax'))
    model.summary()
    return model
cnn_model = create_cnn_model()

def train_model(model):
    batch_size = 128
    epochs = 100
    LEARNING_RATE = 0.001
    model.compile(loss='categorical_crossentropy', optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), metrics=['accuracy'])
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True
    )
    result = model.fit(train_images, train_classes, batch_size=batch_size, epochs=epochs, validation_data=(valid_images, valid_classes), callbacks=[early_stop], verbose=1)
    model.save("models/cnn_model.h5")
    return result
result = train_model(cnn_model)


def evaluate_model(model, model_log, X_test, y_test):
    score = model.evaluate(X_test, y_test, verbose=1)
    print("Test loss:", score[0])
    print("Test accuracy:", score[1])

    y_predict_output = model.predict(X_test)
    y_predict_labels = y_predict_output.argmax(1)
    sample_size = 5  # print predictions of the five first test cases
    print(y_predict_output[:sample_size])
    print(f"Class labels:\n{y_predict_labels[:sample_size].reshape(-1, 1)}")

    true_labels = y_test.argmax(1)  # y_test is in one-hot encoding format
    cm = confusion_matrix(true_labels, y_predict_labels)
    print(cm)
    print(classification_report(true_labels, y_predict_labels))

    fig = plt.figure()
    plt.subplot(1, 2, 1)
    plt.plot(model_log.history["accuracy"])
    plt.plot(model_log.history["val_accuracy"])
    plt.title("model accuracy")
    plt.ylabel("accuracy")
    plt.xlabel("epoch")
    plt.legend(["training", "validation"], loc="lower right")
    plt.subplot(1, 2, 2)
    plt.plot(model_log.history["loss"])
    plt.plot(model_log.history["val_loss"])
    plt.title("model loss")
    plt.ylabel("loss")
    plt.xlabel("epoch")
    plt.legend(["training", "validation"], loc="upper right")
    plt.tight_layout()
    plt.show()
evaluate_model(cnn_model, result, test_images, test_classes)


