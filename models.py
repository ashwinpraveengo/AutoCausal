"""
AutoCausal-CAN Models (Paper-accurate)
Includes:
- LSTM Classifier
- Conditional Variational Autoencoder (CVAE)
"""

import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Lambda,
    RepeatVector, TimeDistributed, Concatenate, Bidirectional
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np


class LSTMClassifier:
    def __init__(self, input_shape, bidirectional=False):

        if bidirectional:
            self.model = Sequential([
                Bidirectional(LSTM(128, return_sequences=True), input_shape=input_shape),
                Bidirectional(LSTM(64)),
                Dropout(0.2),
                Dense(32, activation='relu'),
                Dense(1, activation='sigmoid')
            ])
        else:
            self.model = Sequential([
                LSTM(64, input_shape=input_shape),
                Dropout(0.2),
                Dense(32, activation='relu'),
                Dense(1, activation='sigmoid')
            ])

        self.model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

    def fit(self, X_train, y_train, epochs=60, batch_size=32):

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )

        self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=1
        )

    def predict(self, X):
        return (self.model.predict(X) > 0.5).astype(int)

    def score(self, X, y):
        loss, acc = self.model.evaluate(X, y, verbose=0)
        return acc

# =========================
# SAMPLING (REPARAMETERIZATION)
# =========================
def sampling(args):
    mu, log_var = args
    epsilon = tf.random.normal(shape=tf.shape(mu))
    return mu + tf.exp(0.5 * log_var) * epsilon


# =========================
# CONDITIONAL VAE (CVAE)
# =========================
class CVAE:
    def __init__(self, seq_len, num_features, latent_dim=32):
        self.seq_len = seq_len
        self.num_features = num_features
        self.latent_dim = latent_dim

        self._build_model()

    def _build_model(self):

        # =========================
        # INPUTS
        # =========================
        x_input = Input(shape=(self.seq_len, self.num_features))
        c_input = Input(shape=(1,))  # condition (fault label)

        # =========================
        # CONDITION EMBEDDING
        # =========================
        c_embed = Dense(self.num_features)(c_input)
        c_embed = RepeatVector(self.seq_len)(c_embed)

        # Combine x and condition
        x_cond = Concatenate()([x_input, c_embed])

        # =========================
        # ENCODER
        # =========================
        h = LSTM(64)(x_cond)

        mu = Dense(self.latent_dim)(h)
        log_var = Dense(self.latent_dim)(h)

        z = Lambda(sampling)([mu, log_var])

        self.encoder = Model([x_input, c_input], [mu, log_var, z])

        # =========================
        # DECODER
        # =========================
        z_input = Input(shape=(self.latent_dim,))
        c_input_dec = Input(shape=(1,))

        c_embed_dec = Dense(self.latent_dim)(c_input_dec)

        z_cond = Concatenate()([z_input, c_embed_dec])

        h_dec = RepeatVector(self.seq_len)(z_cond)
        h_dec = LSTM(64, return_sequences=True)(h_dec)

        outputs = TimeDistributed(
            Dense(self.num_features, activation='sigmoid')
        )(h_dec)

        self.decoder = Model([z_input, c_input_dec], outputs)

        # =========================
        # FULL MODEL
        # =========================
        z_out = self.encoder([x_input, c_input])[2]
        x_hat = self.decoder([z_out, c_input])

        self.model = Model([x_input, c_input], x_hat)

        # =========================
        # LOSS (ELBO)
        # =========================
        reconstruction_loss = tf.reduce_mean(
            tf.square(x_input - x_hat)
        )

        kl_loss = -0.5 * tf.reduce_mean(
            1 + log_var - tf.square(mu) - tf.exp(log_var)
        )

        self.model.add_loss(reconstruction_loss + 0.1 * kl_loss)

        self.model.compile(optimizer=Adam(1e-3))

    # =========================
    # TRAIN
    # =========================
    def fit(self, X_train, y_train, epochs=20, batch_size=32):
        self.model.fit([X_train, y_train], epochs=epochs, batch_size=batch_size)

    # =========================
    # GENERATE
    # =========================
    def generate(self, num_samples, condition=1):
        z = np.random.normal(size=(num_samples, self.latent_dim))
        c = np.full((num_samples, 1), condition)
        return self.decoder.predict([z, c])


# =========================
# WRAPPERS
# =========================
def train_classifier(model, X_train, y_train):
    model.fit(X_train, y_train)
    return {"status": "trained"}


def evaluate_classifier(model, X_test, y_test):
    acc = model.score(X_test, y_test)
    return acc, 1 - acc


def generate_signals(generator, num_samples, condition=1):
    return generator.generate(num_samples, condition)