# Sentiment Analysis Using LSTM on the SST-2 Dataset

## 1. Introduction

This project implements a sentiment analysis model using a bidirectional Long Short-Term Memory (BiLSTM) network in PyTorch. It classifies text from the Stanford Sentiment Treebank SST-2 dataset as:

- **Positive**
- **Negative**

The notebook demonstrates data loading, tokenization, model development, training, evaluation, and prediction on custom sentences.

Repository: [DhammikaKumara/Sentiment-Analysis-using-LSTM](https://github.com/DhammikaKumara/Sentiment-Analysis-using-LSTM)

## 2. Case Description

SST-2 is a binary sentiment classification benchmark derived from short movie-review sentences. Given an input sentence, the model predicts whether the expressed sentiment is positive or negative.

The implementation is based on:

- A pretrained BERT uncased tokenizer
- A trainable word embedding layer
- A two-layer bidirectional LSTM
- A fully connected output layer
- Binary cross-entropy loss

BERT tokenization converts each sentence into token IDs, while the LSTM learns contextual relationships between tokens. Its final hidden representations are passed to the classifier.

## 3. Data Description

### Dataset

The project downloads and uses the GLUE SST-2 dataset:

- Training samples: **67,349**
- Validation samples: **872**
- Text field: `sentence`
- Label field: `label`
  - `0` = Negative
  - `1` = Positive

### Preprocessing

Each sentence is:

1. Tokenized using `bert-base-uncased`
2. Truncated to a maximum of 64 tokens
3. Padded to the same fixed length
4. Converted into a PyTorch tensor
5. Associated with a binary label

The data loaders use:

- Batch size: **64**
- Shuffle enabled for training
- Shuffle disabled for validation

## 4. Performance Analysis

The model was trained for five epochs.

| Epoch | Train Loss | Train Accuracy | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.618 | 64.71% | 0.520 | 77.46% |
| 2 | 0.432 | 80.25% | 0.429 | 82.17% |
| 3 | 0.341 | 85.11% | 0.438 | 81.72% |
| 4 | 0.289 | 87.92% | 0.501 | 83.08% |
| 5 | 0.254 | 89.50% | 0.450 | 82.75% |

The best recorded validation accuracy was **83.08%** at epoch 4. Training accuracy continued increasing, reaching 89.50%, while validation loss rose after epoch 2. This indicates that the model began to overfit in later epochs.

The custom-sentence predictions were:

| Sentence | Prediction | Confidence |
|---|---|---:|
| "This movie was absolutely wonderful and the acting was top-notch!" | Positive | 99.41% |
| "I wasted two hours of my life on this boring and predictable film." | Negative | 99.28% |
| "It had some decent moments, but overall it felt lacking and incomplete." | Negative | 94.99% |

## 5. Coding

### Environment and Dependencies

The notebook uses:

- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Pandas
- NumPy
- tqdm

```python
!pip install -q datasets transformers
```

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
```

### Dataset Download and Loading

The SST-2 archive is downloaded directly and extracted locally.

```python
train_df = pd.read_csv("SST-2/train.tsv", sep="\t")
val_df = pd.read_csv("SST-2/dev.tsv", sep="\t")
```

### Custom Dataset Class

```python
class SST2DirectDataset(Dataset):
    def __init__(self, df, max_length=64):
        self.sentences = df["sentence"].tolist()
        self.labels = df["label"].tolist()
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        encoding = tokenizer(
            str(self.sentences[idx]),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "label": torch.tensor(
                self.labels[idx],
                dtype=torch.float32
            )
        }
```

### LSTM Architecture

```python
class LSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        output_dim,
        n_layers,
        bidirectional,
        dropout
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=tokenizer.pad_token_id
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )

        self.fc = nn.Linear(
            hidden_dim * 2 if bidirectional else hidden_dim,
            output_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, text):
        embedded = self.dropout(self.embedding(text))

        lstm_out, (hidden, cell) = self.lstm(embedded)

        if self.lstm.bidirectional:
            hidden = torch.cat(
                (hidden[-2, :, :], hidden[-1, :, :]),
                dim=1
            )
        else:
            hidden = hidden[-1, :, :]

        hidden = self.dropout(hidden)
        return self.fc(hidden).squeeze(1)
```

Model configuration:

- Vocabulary size: **30,522**
- Embedding dimension: **128**
- Hidden dimension: **256**
- LSTM layers: **2**
- Bidirectional: **Yes**
- Dropout: **0.5**
- Output dimension: **1**

### Loss Function and Optimizer

Because the model produces a single raw logit, it uses binary cross-entropy with logits.

```python
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

### Accuracy Calculation

```python
def binary_accuracy(preds, y):
    rounded_preds = torch.round(torch.sigmoid(preds))
    correct = (rounded_preds == y).float()
    return correct.sum() / len(correct)
```

### Training Loop

```python
def train_epoch(model, iterator, optimizer, criterion):
    epoch_loss = 0
    epoch_acc = 0
    model.train()

    for batch in iterator:
        optimizer.zero_grad()

        predictions = model(
            batch["input_ids"].to(device)
        )

        loss = criterion(
            predictions,
            batch["label"].to(device)
        )

        acc = binary_accuracy(
            predictions,
            batch["label"].to(device)
        )

        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_acc += acc.item()

    return (
        epoch_loss / len(iterator),
        epoch_acc / len(iterator)
    )
```

### Evaluation Loop

```python
def evaluate(model, iterator, criterion):
    epoch_loss = 0
    epoch_acc = 0
    model.eval()

    with torch.no_grad():
        for batch in iterator:
            predictions = model(
                batch["input_ids"].to(device)
            )

            loss = criterion(
                predictions,
                batch["label"].to(device)
            )

            acc = binary_accuracy(
                predictions,
                batch["label"].to(device)
            )

            epoch_loss += loss.item()
            epoch_acc += acc.item()

    return (
        epoch_loss / len(iterator),
        epoch_acc / len(iterator)
    )
```

### Running Training

```python
for epoch in range(5):
    train_loss, train_acc = train_epoch(
        model,
        train_loader,
        optimizer,
        criterion
    )

    val_loss, val_acc = evaluate(
        model,
        val_loader,
        criterion
    )

    print(
        f"Epoch: {epoch + 1}",
        f"Train Loss: {train_loss:.3f}",
        f"Train Accuracy: {train_acc:.2%}",
        f"Validation Loss: {val_loss:.3f}",
        f"Validation Accuracy: {val_acc:.2%}"
    )
```

### Custom Sentiment Prediction

```python
def predict_sentiment(model, tokenizer, sentence, max_length=64):
    model.eval()

    tokens = tokenizer(
        sentence,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    input_ids = tokens["input_ids"].to(device)

    with torch.no_grad():
        probability = torch.sigmoid(
            model(input_ids)
        ).item()

    sentiment = "Positive" if probability >= 0.5 else "Negative"
    confidence = probability if probability >= 0.5 else 1 - probability

    return sentiment, confidence
```

## Conclusion

The project successfully implements a bidirectional LSTM classifier for SST-2 sentiment analysis. The model achieved approximately **83% validation accuracy** and correctly classified positive and negative custom sentences.

Possible future improvements include early stopping, learning-rate scheduling, frozen or pretrained embeddings, an attention mechanism, or regularization tuned through cross-validation.
