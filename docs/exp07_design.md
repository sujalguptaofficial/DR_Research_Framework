# EXP07 Design

The 3072-dimensional fused vector is projected to 24 tokens of 128 dimensions. Learned positional embeddings are added because token order represents contiguous feature groups. Each of two configurable encoder blocks uses Keras MultiHeadAttention, residual connections, LayerNorm, GELU feed-forward layers, and dropout. GlobalAveragePooling1D supplies the classification representation. Only the validation set controls checkpointing, early stopping, and learning-rate scheduling; the test set is evaluated once after training.
