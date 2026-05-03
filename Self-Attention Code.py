import numpy as np

# Example input embeddings (7 tokens, embedding size = 4)
X = np.array([
    [1, 0, 1, 0],  # What
    [0, 1, 0, 1],  # are
    [1, 1, 1, 1],  # the
    [1, 0, 0, 1],  # symptoms
    [0, 1, 1, 0],  # of
    [1, 1, 0, 0],  # diabetes
    [0, 0, 1, 1]   # ?
])

# Initialize weights
W_Q = np.random.rand(4, 4)
W_K = np.random.rand(4, 4)
W_V = np.random.rand(4, 4)

# Compute Q, K, V
Q = X @ W_Q
K = X @ W_K
V = X @ W_V

# Scaled dot-product attention
d_k = K.shape[1]

scores = Q @ K.T / np.sqrt(d_k)

# Softmax function
def softmax(x):
    return np.exp(x) / np.sum(np.exp(x), axis=-1, keepdims=True)

attention_weights = softmax(scores)

# Final output
output = attention_weights @ V

print("Attention Weights:\n", attention_weights)
print("\nSelf-Attention Output:\n", output)