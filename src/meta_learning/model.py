"""Transformer encoder for fused CNN feature vectors."""
from __future__ import annotations

from typing import Any

from src.training.runtime import get_tensorflow


def build_transformer(config: Any) -> Any:
    """Project 3,072-D fused features into 24 tokens and classify five DR grades."""
    tf = get_tensorflow()
    m = config.model
    tokenization = str(m.get("tokenization", "global_linear")).lower()
    if tokenization not in {"global_linear", "contiguous_chunks"}:
        raise ValueError(
            f"Unsupported tokenization mode {tokenization!r}; "
            "expected 'global_linear' or 'contiguous_chunks'."
        )

    inputs = tf.keras.Input(shape=(m["input_dim"],), name="fused_features")
    if tokenization == "global_linear":
        projected = tf.keras.layers.Dense(
            m["token_count"] * m["embedding_dim"],
            name="linear_projection",
        )(inputs)
        tokens = tf.keras.layers.Reshape(
            (m["token_count"], m["embedding_dim"]),
            name="token_reshape",
        )(projected)
    else:
        chunk_dim = m["input_dim"] // m["token_count"]
        chunks = tf.keras.layers.Reshape(
            (m["token_count"], chunk_dim),
            name="chunk_reshape",
        )(inputs)
        tokens = tf.keras.layers.Dense(
            m["embedding_dim"],
            name="chunk_projection",
        )(chunks)

    positions = tf.keras.layers.Embedding(
        m["token_count"],
        m["embedding_dim"],
        name="positional_encoding",
    )(tf.range(m["token_count"]))
    x = tokens + positions

    for index in range(m["encoder_blocks"]):
        attention = tf.keras.layers.MultiHeadAttention(
            num_heads=m["attention_heads"],
            key_dim=m["embedding_dim"] // m["attention_heads"],
            dropout=m["dropout_rate"],
            name=f"encoder_{index + 1}_attention",
        )(x, x)
        x = tf.keras.layers.LayerNormalization(
            epsilon=1e-6,
            name=f"encoder_{index + 1}_attention_norm",
        )(x + attention)
        feed_forward = tf.keras.layers.Dense(
            m["feed_forward_dim"],
            activation="gelu",
            name=f"encoder_{index + 1}_ffn_1",
        )(x)
        feed_forward = tf.keras.layers.Dropout(
            m["dropout_rate"],
            name=f"encoder_{index + 1}_ffn_dropout",
        )(feed_forward)
        feed_forward = tf.keras.layers.Dense(
            m["embedding_dim"],
            name=f"encoder_{index + 1}_ffn_2",
        )(feed_forward)
        x = tf.keras.layers.LayerNormalization(
            epsilon=1e-6,
            name=f"encoder_{index + 1}_ffn_norm",
        )(x + feed_forward)

    x = tf.keras.layers.GlobalAveragePooling1D(name="global_representation")(x)
    x = tf.keras.layers.Dropout(m["dropout_rate"], name="classifier_dropout")(x)
    outputs = tf.keras.layers.Dense(
        m["num_classes"],
        activation="softmax",
        name="classification_head",
    )(x)
    return tf.keras.Model(inputs, outputs, name="transformer_meta_learner")
