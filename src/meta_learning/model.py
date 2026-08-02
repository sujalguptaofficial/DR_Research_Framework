"""Transformer encoder for fused CNN feature vectors."""
from __future__ import annotations
from typing import Any
from src.training.runtime import get_tensorflow


def build_transformer(config: Any) -> Any:
    """Project 3072 features into learned tokens and classify five grades."""
    tf = get_tensorflow()
    m = config.model
    inputs = tf.keras.Input(shape=(m["input_dim"],), name="fused_features")
    tokens = tf.keras.layers.Dense(m["token_count"] * m["embedding_dim"], name="linear_projection")(inputs)
    tokens = tf.keras.layers.Reshape((m["token_count"], m["embedding_dim"]))(tokens)
    tokens = tokens + tf.keras.layers.Embedding(m["token_count"], m["embedding_dim"], name="positional_encoding")(tf.range(m["token_count"]))
    x = tokens
    for index in range(m["encoder_blocks"]):
        attention = tf.keras.layers.MultiHeadAttention(
            num_heads=m["attention_heads"], key_dim=m["embedding_dim"] // m["attention_heads"],
            dropout=m["dropout_rate"], name=f"encoder_{index + 1}_attention",
        )(x, x)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"encoder_{index + 1}_attention_norm")(x + attention)
        feed_forward = tf.keras.layers.Dense(m["feed_forward_dim"], activation="gelu")(x)
        feed_forward = tf.keras.layers.Dropout(m["dropout_rate"])(feed_forward)
        feed_forward = tf.keras.layers.Dense(m["embedding_dim"])(feed_forward)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6, name=f"encoder_{index + 1}_ffn_norm")(x + feed_forward)
    x = tf.keras.layers.GlobalAveragePooling1D(name="global_representation")(x)
    x = tf.keras.layers.Dropout(m["dropout_rate"], name="classifier_dropout")(x)
    outputs = tf.keras.layers.Dense(m["num_classes"], activation="softmax", name="classification_head")(x)
    return tf.keras.Model(inputs, outputs, name="transformer_meta_learner")
