import torch
import torch.nn as nn
import torch.optim as optim
import soundfile as sf
from torch.utils.data import Dataset, DataLoader, random_split
import torchaudio
import os
import glob

# ============================================================
# PARTE 1: DATOS Y PREPROCESAMIENTO
# ============================================================

class SpeechCommandsDataset(Dataset):
    def __init__(self, data_dir, target_words, transform=None):
        self.file_paths = []
        self.labels = []
        self.word2idx = {word: idx for idx, word in enumerate(target_words)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.transform = transform

        for word in target_words:
            word_dir = os.path.join(data_dir, word)
            if not os.path.isdir(word_dir):
                print(f"Advertencia: no existe {word_dir}")
                continue
            wav_files = glob.glob(os.path.join(word_dir, "*.wav"))
            self.file_paths.extend(wav_files)
            self.labels.extend([self.word2idx[word]] * len(wav_files))

        print(f"Dataset cargado: {len(self.file_paths)} audios, "
              f"{len(target_words)} clases: {target_words}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        data, sr = sf.read(path, dtype="float32")        # data: (samples,) o (samples, canales)
        waveform = torch.from_numpy(data)                 # a tensor
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)              # (1, samples)
        else:
            waveform = waveform.T                         # (canales, samples)        # (1, samples)

        # Extracción de MFCC
        mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=sr,
            n_mfcc=40,
            melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}
        )
        mfcc = mfcc_transform(waveform)               # (1, n_mfcc, time)
        mfcc = mfcc.squeeze(0).transpose(0, 1)        # (time, n_mfcc)

        # Normalización por media/std (mejora estabilidad del entrenamiento)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)

        return mfcc, label


def collate_fn(batch):
    """
    Agrupa audios de distinta duración en un batch rectangular.
    Aplica padding con ceros y devuelve las longitudes reales.
    """
    mfccs, labels = zip(*batch)
    lengths = torch.tensor([m.shape[0] for m in mfccs], dtype=torch.long)
    # pad_sequence espera (time, feat) y devuelve (batch, max_time, feat)
    mfccs_padded = nn.utils.rnn.pad_sequence(
        mfccs, batch_first=True, padding_value=0.0
    )
    labels = torch.tensor(labels, dtype=torch.long)
    return mfccs_padded, lengths, labels


# --- Uso ---
DATA_DIR = "./mis_comandos"
TARGET_WORDS = ["correo", "mover", "gamer", "trabajo", "normal"]

full_dataset = SpeechCommandsDataset(DATA_DIR, TARGET_WORDS)

# División 80% train / 20% val
n_total = len(full_dataset)
n_val = int(0.2 * n_total)
n_train = n_total - n_val
train_set, val_set = random_split(
    full_dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_set, batch_size=16, shuffle=True,
                          collate_fn=collate_fn)
val_loader   = DataLoader(val_set,   batch_size=16, shuffle=False,
                          collate_fn=collate_fn)

# Verificar un batch
mfccs, lengths, labels = next(iter(train_loader))
print(f"Batch MFCC: {mfccs.shape}")     # (16, max_time, 40)
print(f"Longitudes: {lengths[:5]}")     # longitudes reales
print(f"Etiquetas: {labels[:5]}")

# ============================================================
# PARTE 2: MODELO GRU
# ============================================================

class GRUCommandClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes,
                 num_layers=2, bidirectional=True, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Si es bidireccional, la salida tiene 2 * hidden_size
        gru_out_dim = hidden_size * (2 if bidirectional else 1)

        # Capa de clasificación
        self.fc = nn.Linear(gru_out_dim, num_classes)

    def forward(self, x, lengths):
        # x: (batch, max_time, input_size)
        # lengths: (batch,) longitudes reales antes del padding

        # Empaquetar para que GRU ignore el padding
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True
        )  # out: (batch, max_time, gru_out_dim)

        # Tomar el último paso válido de cada secuencia
        # (no el último del padding)
        idx = (lengths - 1).view(-1, 1, 1).expand(
            out.size(0), 1, out.size(2)
        )
        last_out = out.gather(1, idx).squeeze(1)   # (batch, gru_out_dim)

        logits = self.fc(last_out)
        return logits


# --- Instanciación con hiperparámetros comentados ---
INPUT_SIZE   = 40     # dimensión MFCC (coincide con Parte 1)
HIDDEN_SIZE  = 128    # unidades ocultas; 128 da buen equilibrio capacidad/velocidad
NUM_CLASSES  = len(TARGET_WORDS)
NUM_LAYERS   = 2      # 2 capas capturan patrones temporales más abstractos
BIDIR       = True    # bidireccional: usa contexto pasado y futuro
DROPOUT      = 0.3    # regularización para evitar overfitting

model = GRUCommandClassifier(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_classes=NUM_CLASSES,
    num_layers=NUM_LAYERS,
    bidirectional=BIDIR,
    dropout=DROPOUT
)

print(model)
print(f"Parámetros totales: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# PARTE 3: ENTRENAMIENTO
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=2
)

EPOCHS = 3
best_val_acc = 0.0
patience_counter = 0
EARLY_STOP_PATIENCE = 4


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for mfccs, lengths, labels in loader:
        mfccs, labels = mfccs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(mfccs, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for mfccs, lengths, labels in loader:
        mfccs, labels = mfccs.to(DEVICE), labels.to(DEVICE)
        logits = model(mfccs, lengths)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


print(f"Entrenando en {DEVICE}")
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss, val_acc = evaluate(model, val_loader, criterion)
    scheduler.step(val_loss)

    print(f"Época {epoch+1:02d}/{EPOCHS} | "
          f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
          f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
          f"lr={optimizer.param_groups[0]['lr']:.1e}")

    # Guardar el mejor modelo
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'model_state': model.state_dict(),
            'idx2word': full_dataset.idx2word,
            'input_size': INPUT_SIZE,
            'hidden_size': HIDDEN_SIZE,
            'num_layers': NUM_LAYERS,
            'bidirectional': BIDIR,
        }, 'best_gru_asr.pt')
        print(f"  → Nuevo mejor modelo guardado (val_acc={val_acc:.3f})")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            print("Early stopping: sin mejora en validación.")
            break

print(f"Entrenamiento finalizado. Mejor val_acc = {best_val_acc:.3f}")