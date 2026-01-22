import zipfile
import os
import wget
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from transformers import AutoTokenizer

# Get data
zip_url = "https://data.mendeley.com/public-file.../file_downloaded"
zip_path = "WebOfScience.zip"

if not os.path.exists(zip_path):
    print("Downloading dataset...")
    wget.download(zip_url, zip_path)
    print("\nDownload complete.")
else:
    print("WebOfScience.zip already exists, skipping download.")

# Unzip WebOfScience ZIP
with zipfile.ZipFile("WebOfScience.zip", 'r') as zip_ref:
    zip_ref.extractall("WebOfScience")

WOS_DIR = "WebOfScience/WOS11967"
os.listdir(WOS_DIR)

# Load text abstracts
with open(f"{WOS_DIR}/X.txt", encoding="utf-8") as f:
    X_raw = [line.strip() for line in f]

# Load primary labels (7 fields) & Load secondary labels (34 subfields)
YL1 = pd.read_csv(f"{WOS_DIR}/YL1.txt", header=None)[0].tolist()
YL2 = pd.read_csv(f"{WOS_DIR}/YL2.txt", header=None)[0].tolist()
Y = pd.read_csv(f"{WOS_DIR}/Y.txt", header=None)[0].tolist()

num_classes1 = np.unique(YL1).size
num_classes2 = np.unique(YL2).size
num_classes = np.unique(Y).size
print("Number of classes:", num_classes1)
print("Number of classes:", num_classes2)
print("Number of classes:", num_classes)
print("Number of samples:", len(X_raw))



########## LSTM PRE PROCESSING + DATA DISTRIBUTION ##########

# text cleaning + tokenization:

def clean_and_tokenize(text):
    # lowercase
    text = text.lower()
    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # remove digits
    text = re.sub(r"\d+", "", text)
    # collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    # whitespace tokenize
    return text.split()

X_tokens = [clean_and_tokenize(t) for t in X_raw]
print("Original:", X_raw[0][:200])
print("Tokens:", X_tokens[0][:25])


# vocab: convert tokens to integer IDs
word_counter = Counter()
for tokens in X_tokens:
    word_counter.update(tokens)

# index 0 for PAD, 1 for UNK
vocab = {"<PAD>": 0, "<UNK>": 1}
for word, freq in word_counter.items():
    vocab[word] = len(vocab)

vocab_size = len(vocab)
print("Vocabulary size:", len(vocab))


# convert token lists to integer sequences
MAX_LEN = 200

def encode(tokens, vocab=vocab, max_len=MAX_LEN):
    ids = [vocab.get(t, 1) for t in tokens]  # 1 = UNK
    # truncate
    ids = ids[:max_len]
    # pad
    ids += [0] * (max_len - len(ids))
    return ids

X_encoded = [encode(toks) for toks in X_tokens]
X_encoded = np.array(X_encoded)

print("Encoded shape:", X_encoded.shape)
print("Example encoded sequence:", X_encoded[0][:30])

# For YL1 (main fields)
X_train_yl1, X_test_yl1, YL1_train, YL1_test = train_test_split(
    X_encoded, YL1, test_size=0.2, random_state=42, stratify=YL1
)

# For YL2 (sub-fields)
X_train_yl2, X_test_yl2, YL2_train, YL2_test = train_test_split(
    X_encoded, Y, test_size=0.2, random_state=42, stratify=Y
)

# Convert to tensors
X_train_yl1 = torch.tensor(X_train_yl1, dtype=torch.long)
X_test_yl1 = torch.tensor(X_test_yl1, dtype=torch.long)
YL1_train = torch.tensor(YL1_train, dtype=torch.long)
YL1_test = torch.tensor(YL1_test, dtype=torch.long)

X_train_yl2 = torch.tensor(X_train_yl2, dtype=torch.long)
X_test_yl2 = torch.tensor(X_test_yl2, dtype=torch.long)
YL2_train = torch.tensor(YL2_train, dtype=torch.long)
YL2_test = torch.tensor(YL2_test, dtype=torch.long)

# Also for BERT (raw text)
X_raw_train_yl1, X_raw_test_yl1, YL1_train_list, YL1_test_list = train_test_split(
    X_raw, YL1, test_size=0.2, random_state=42, stratify=YL1
)

X_raw_train_yl2, X_raw_test_yl2, YL2_train_list, YL2_test_list = train_test_split(
    X_raw, YL2, test_size=0.2, random_state=42, stratify=YL2
)

# Data distribution

# Vocabulary: most common words
most_common = word_counter.most_common(20)

plt.figure(figsize=(10,4))
sns.barplot(x=[w for w,_ in most_common], y=[c for _,c in most_common])
plt.xticks(rotation=45)
plt.title("20 Most Common Words in Dataset (LSTM preprocessing)")
plt.show()

print("Vocabulary size:", len(vocab))
print("Most common words:", most_common)

# Abstract length: raw
lengths_raw = [len(x) for x in X_raw]

plt.figure(figsize=(8,5))
sns.histplot(lengths_raw, bins=40, kde=True)
plt.title("Distribution of Abstract Lengths (Characters)")
plt.xlabel("Characters")
plt.ylabel("Frequency")
plt.show()

print("Avg length (chars):", sum(lengths_raw)/len(lengths_raw))

# Abstract length: tokenized
lengths_tokens = [len(tokens) for tokens in X_tokens]

plt.figure(figsize=(8,5))
sns.histplot(lengths_tokens, bins=40, kde=True)
plt.title("Distribution of Abstract Lengths (Tokens, LSTM preprocessing)")
plt.xlabel("Tokens")
plt.ylabel("Frequency")
plt.show()

print("Avg length (tokens):", sum(lengths_tokens)/len(lengths_tokens))



######### LSTM IMPLEMENTATION BELOW #########

class LSTM_cell(nn.Module):
    def __init__(self, input_dim, hidden_dim, activation="tanh", use_xavier=False):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        if activation == "tanh":
            self.act = torch.tanh
        elif activation == "relu":
            self.act = F.relu
        else:
            raise ValueError(f"Unknown activation: {activation}")

        def init_weights():
            W = torch.empty(hidden_dim, input_dim + hidden_dim)
            if use_xavier:
                nn.init.xavier_uniform_(W)
            else:
                nn.init.uniform_(W, -0.1, 0.1)  # Better than randn * 0.1
            return nn.Parameter(W)

        def init_bias():
            return nn.Parameter(torch.zeros(hidden_dim))

        # Gates
        self.W_f = init_weights()
        self.B_f = init_bias()
        self.W_i = init_weights()
        self.B_i = init_bias()
        self.W_c = init_weights()
        self.B_c = init_bias()
        self.W_o = init_weights()
        self.B_o = init_bias()

    def forward(self, x_t, h_prev, c_prev):
        z = torch.cat([h_prev, x_t], dim=1)
        f_t = torch.sigmoid(z @ self.W_f.T + self.B_f)
        i_t = torch.sigmoid(z @ self.W_i.T + self.B_i)
        c_hat_t = self.act(z @ self.W_c.T + self.B_c)
        o_t = torch.sigmoid(z @ self.W_o.T + self.B_o)

        c_t = f_t * c_prev + i_t * c_hat_t
        h_t = o_t * torch.tanh(c_t)

        return h_t, c_t


class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, vocab_size,
                 lr=5e-4, num_epochs=10, batch_size=64,
                 use_layernorm=False, dropout_p=0.2, cell_activation="tanh",
                 xavier_init=True, device=None):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.lr = lr
        self.num_epochs = num_epochs
        self.batch_size = batch_size

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Embedding with padding_idx
        self.embedding = nn.Embedding(vocab_size, input_dim, padding_idx=0)

        # LSTM cell
        self.cell = LSTM_cell(input_dim, hidden_dim,
                             activation=cell_activation,
                             use_xavier=xavier_init)

        # Optional normalization and dropout
        self.use_layernorm = use_layernorm
        if use_layernorm:
            self.layernorm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(p=dropout_p)

        # Output layer
        self.fc = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_uniform_(self.fc.weight)

        self.to(self.device)

    def forward(self, X):
        X = X.to(self.device)
        emb = self.embedding(X)  # (batch, seq_len, input_dim)

        batch_size, seq_len, _ = emb.size()

        h_t = torch.zeros(batch_size, self.hidden_dim, device=self.device)
        c_t = torch.zeros(batch_size, self.hidden_dim, device=self.device)

        for t in range(seq_len):
            x_t = emb[:, t, :]
            h_t, c_t = self.cell.forward(x_t, h_t, c_t)
            if self.use_layernorm:
              h_t = self.layernorm(h_t)

        # Apply dropout
        h_t = self.dropout(h_t)

        # Final classification
        logits = self.fc(h_t)
        return logits

    def fit(self, X_train, y_train):
        """Train the model"""
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr
        )
        criterion = nn.CrossEntropyLoss()

        self.train()
        epoch_losses = []

        for epoch in range(self.num_epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0

            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                logits = self.forward(X_batch)
                loss = criterion(logits, y_batch)

                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

                optimizer.step()

                epoch_loss += loss.item() * X_batch.size(0)

                # Calculate accuracy
                _, predicted = torch.max(logits, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()

            avg_loss = epoch_loss / len(dataset)
            accuracy = 100 * correct / total
            epoch_losses.append(avg_loss)

            print(f"Epoch {epoch+1}/{self.num_epochs} - Loss: {avg_loss:.4f}, "
                  f"Train Acc: {accuracy:.2f}%")

        return epoch_losses

    def predict(self, X):
        """Make predictions"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(X.to(self.device))
            y_pred = torch.argmax(logits, dim=1)
        return y_pred.cpu()

    def evaluate_acc(self, y, y_hat):
        """Calculate accuracy"""
        correct = (y == y_hat).sum().item()
        total = y.numel()
        return correct / total


###### LSTM PRELIMINARIES ######

#Experiment on YL1

embed_dim = 100
hidden_dim = 256
num_classes_yl1 = 7
num_classes_yl2 = 33

results = {}
loss_histories = {}

def train_and_evaluate_lstm(task_name, X_train, X_test, y_train, y_test,
                            num_classes, vocab_size, **kwargs):
    """Train and evaluate LSTM on one task"""
    print(f"\n{'='*60}")
    print(f"Training LSTM on {task_name}")

    model = LSTM(
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        vocab_size=vocab_size,
        lr=1e-3,
        num_epochs=14,
        batch_size=64,
        **kwargs
    )

    # Train
    losses = model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    test_acc = model.evaluate_acc(y_test, y_pred)

    print(f"\n{task_name} Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    return model, test_acc, losses

# Baseline
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "Baseline - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=False,
    dropout_p=0.0,
    cell_activation="tanh",
    xavier_init = False
)
results['Baseline - LSTM_YL1'] = lstm_yl1_acc
loss_histories['Baseline - LSTM_YL1'] = lstm_yl1_losses

# Normalization
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "layernorm - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=True,
    dropout_p=0.0,
    cell_activation="tanh",
    xavier_init = False
)
results['layernorm - LSTM_YL1'] = lstm_yl1_acc
loss_histories['layernorm - LSTM_YL1'] = lstm_yl1_losses

# Regularization - dropout=0.5
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "Regularization (0.5) - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=False,
    dropout_p=0.5,
    cell_activation="tanh",
    xavier_init = False
)
results['Regularization (0.5) - LSTM_YL1'] = lstm_yl1_acc
loss_histories['Regularization (0.5) - LSTM_YL1'] = lstm_yl1_losses

# Regularization - dropout=0.3
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "Regularization (0.3) - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=False,
    dropout_p=0.3,
    cell_activation="tanh",
    xavier_init = False
)
results['Regularization (0.3) - LSTM_YL1'] = lstm_yl1_acc
loss_histories['Regularization (0.3) - LSTM_YL1'] = lstm_yl1_losses

# Regularization - dropout=0.15
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "Regularization (0.15) - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=False,
    dropout_p=0.15,
    cell_activation="tanh",
    xavier_init = False
)
results['Regularization (0.15) - LSTM_YL1'] = lstm_yl1_acc
loss_histories['Regularization (0.15) - LSTM_YL1'] = lstm_yl1_losses

# Initialisation
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "Initialisation - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=False,
    dropout_p=0.0,
    cell_activation="tanh",
    xavier_init = True
)
results['Initialisation - LSTM_YL1'] = lstm_yl1_acc
loss_histories['Initialisation - LSTM_YL1'] = lstm_yl1_losses

# Alt activation
lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "activation - YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=False,
    dropout_p=0.0,
    cell_activation="relu",
    xavier_init = False
)
results['activation - LSTM_YL1'] = lstm_yl1_acc
loss_histories['activation - LSTM_YL1'] = lstm_yl1_losses

# ---------- YL1 ----------
plt.figure(figsize=(8, 5))
for name, losses in loss_histories.items():
    if 'YL1' in name:   # all experiments on YL1
        epochs = range(1, len(losses) + 1)
        plt.plot(epochs, losses, label=name)

plt.title("Training Loss per Epoch - YL1")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#Experiment on YL2

def train_and_evaluate_lstm(task_name, X_train, X_test, y_train, y_test,
                            num_classes, vocab_size, **kwargs):
    """Train and evaluate LSTM on one task"""
    print(f"\n{'='*60}")
    print(f"Training LSTM on {task_name}")
    print(f"{'='*60}")

    model = LSTM(
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        vocab_size=vocab_size,
        lr=1e-3,
        num_epochs=20,
        batch_size=64,
        **kwargs
    )

    # Train
    losses = model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    test_acc = model.evaluate_acc(y_test, y_pred)

    print(f"\n{task_name} Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    return model, test_acc, losses

lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Baseline - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=False,
    dropout_p=0.0,
    cell_activation="tanh",
    xavier_init = False
)
results['Baseline - LSTM_YL2'] = lstm_yl2_acc
loss_histories['Baseline - LSTM_YL2'] = lstm_yl2_losses

# layernorm
lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "LayerNorm - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=True,
    dropout_p=0.0,
    cell_activation="tanh",
    xavier_init = False
)
results['LayerNorm - LSTM_YL2'] = lstm_yl2_acc
loss_histories['LayerNorm - LSTM_YL2'] = lstm_yl2_losses


# regularisation - Dropout (0.5)
lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Regularisation (0.5) - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=False,
    dropout_p=0.5,
    cell_activation="tanh",
    xavier_init = False
)
results['Regularisation (0.5) - LSTM_YL2'] = lstm_yl2_acc
loss_histories['Regularisation (0.5) - LSTM_YL2'] = lstm_yl2_losses

# regularisation - Dropout (0.3)
lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Regularisation (0.3) - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=False,
    dropout_p=0.3,
    cell_activation="tanh",
    xavier_init = False
)
results['Regularisation (0.3) - LSTM_YL2'] = lstm_yl2_acc
loss_histories['Regularisation (0.3) - LSTM_YL2'] = lstm_yl2_losses

# regularisation - Dropout (0.15)
lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Regularisation (0.15) - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=False,
    dropout_p=0.15,
    cell_activation="tanh",
    xavier_init = False
)
results['Regularisation (0.15) - LSTM_YL2'] = lstm_yl2_acc
loss_histories['Regularisation (0.15) - LSTM_YL2'] = lstm_yl2_losses

# Initialization
lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Initialization - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=False,
    dropout_p=0.0,
    cell_activation="tanh",
    xavier_init = True
)
results['Initialization - LSTM_YL2'] = lstm_yl2_acc
loss_histories['Initialization - LSTM_YL2'] = lstm_yl2_losses


# Activation
lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Activation - YL2 (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=False,
    dropout_p=0.0,
    cell_activation="relu",
    xavier_init = False
)
results['Activation - LSTM_YL2'] = lstm_yl2_acc
loss_histories['Activation - LSTM_YL2'] = lstm_yl2_losses

#Graph
plt.figure(figsize=(8, 5))
for name, losses in loss_histories.items():
  if 'YL2' in name:
    epochs = range(1, len(losses) + 1)
    plt.plot(epochs, losses, label=name)

plt.title("Training Loss per Epoch - YL2")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

############## LSTM TRAINING OPTIMAL CHOSEN PARAMETERS ###############

embed_dim = 100
hidden_dim = 256
num_classes_yl1 = 7
num_classes_yl2 = 33

results = {}
loss_histories = {}

def train_and_evaluate_lstm(task_name, X_train, X_test, y_train, y_test,
                            num_classes, vocab_size, **kwargs):
    """Train and evaluate LSTM on one task"""
    print(f"\n{'='*60}")
    print(f"Training LSTM on {task_name}")
    print(f"{'='*60}")

    model = LSTM(
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        vocab_size=vocab_size,
        lr=1e-3,
        num_epochs=40,
        batch_size=32,
        **kwargs
    )

    # Train
    losses = model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    test_acc = model.evaluate_acc(y_test, y_pred)

    print(f"\n{task_name} Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    return model, test_acc, losses

lstm_yl1_model, lstm_yl1_acc, lstm_yl1_losses = train_and_evaluate_lstm(
    "YL1 (LSTM)", X_train_yl1, X_test_yl1, YL1_train, YL1_test,
    num_classes_yl1, vocab_size,
    use_layernorm=True,
    dropout_p=0.3,
    cell_activation="relu",
    xavier_init = False
)
results['LSTM_YL1'] = lstm_yl1_acc
loss_histories['LSTM_YL1'] = lstm_yl1_losses

lstm_yl2_model, lstm_yl2_acc, lstm_yl2_losses = train_and_evaluate_lstm(
    "Y (LSTM)", X_train_yl2, X_test_yl2, YL2_train, YL2_test,
    num_classes_yl2, vocab_size,
    use_layernorm=True,
    dropout_p=0.3,
    cell_activation="relu",
    xavier_init = False
)
results['LSTM_Y'] = lstm_yl2_acc
loss_histories['LSTM_Y'] = lstm_yl2_losses


plt.figure(figsize=(8, 5))
losses_yl1 = loss_histories['LSTM_YL1']
losses_yl2 = loss_histories['LSTM_Y']

epochs_yl1 = range(1, len(losses_yl1) + 1)
epochs_yl2 = range(1, len(losses_yl2) + 1)

plt.plot(epochs_yl1, losses_yl1, label="YL1 (train loss)")
plt.plot(epochs_yl2, losses_yl2, label="Y (train loss)")

plt.title("Training Loss per Epoch - YL1 vs Y")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
