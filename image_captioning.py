import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, add

# -------------------------------
# 1. Load CNN model (ResNet50)
# -------------------------------
resnet = ResNet50(weights='imagenet', include_top=False, pooling='avg')
print("ResNet50 loaded for feature extraction.")

# -------------------------------
# 2. Function to extract features
# -------------------------------
def extract_features(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    features = resnet.predict(x, verbose=0)
    return features

# -------------------------------
# 3. Toy vocabulary & data
# -------------------------------
# Suppose this is our tokenizer with a tiny vocab for demonstration
tokenizer = tf.keras.preprocessing.text.Tokenizer()
tokenizer.fit_on_texts(['startseq a dog is running endseq', 
                        'startseq a cat is sleeping endseq'])

vocab_size = len(tokenizer.word_index) + 1
max_length = 5

# -------------------------------
# 4. Define the Captioning Model
# -------------------------------
# Feature extractor (image features)
inputs1 = Input(shape=(2048,))
fe1 = Dense(256, activation='relu')(inputs1)

# Sequence processor (text sequence)
inputs2 = Input(shape=(max_length,))
se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
se2 = LSTM(256)(se1)

# Decoder (combine image + sequence)
decoder1 = add([fe1, se2])
decoder2 = Dense(256, activation='relu')(decoder1)
outputs = Dense(vocab_size, activation='softmax')(decoder2)

model = Model(inputs=[inputs1, inputs2], outputs=outputs)
model.compile(loss='categorical_crossentropy', optimizer='adam')

print("Captioning model built.")

# -------------------------------
# 5. Simple predict function
# -------------------------------
def greedy_search(photo_feature):
    in_text = 'startseq'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = model.predict([photo_feature, sequence], verbose=0)
        yhat = np.argmax(yhat)
        word = None
        for w, index in tokenizer.word_index.items():
            if index == yhat:
                word = w
                break
        if word is None:
            break
        in_text += ' ' + word
        if word == 'endseq':
            break
    return in_text

# -------------------------------
# 6. Example usage
# -------------------------------
if _name_ == "_main_":
    # Extract features from an image
    photo_path = 'sample.jpg'  # replace with your image path
    photo_feature = extract_features(photo_path)

    # This example won't give meaningful sentences yet (model needs training!)
    caption = greedy_search(photo_feature)
    print("Generated Caption:", caption)