import torch
import torch.nn as nn
import torchaudio
import soundfile as sf

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load('best_gru_asr.pt', map_location=DEVICE)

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

model_inf = GRUCommandClassifier(
    input_size=checkpoint['input_size'],
    hidden_size=checkpoint['hidden_size'],
    num_classes=len(checkpoint['idx2word']),
    num_layers=checkpoint['num_layers'],
    bidirectional=checkpoint['bidirectional'],
).to(DEVICE)
model_inf.load_state_dict(checkpoint['model_state'])
model_inf.eval()
idx2word = checkpoint['idx2word']

# --- Inferencia sobre un audio nuevo ---
def predict_wav(path, model, idx2word, device):
    data, sr = sf.read(path, dtype="float32")
    waveform = torch.from_numpy(data)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.T
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=16000, n_mfcc=40,
        melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}
    )
    mfcc = mfcc_transform(waveform).squeeze(0).transpose(0, 1)
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
    mfcc = mfcc.unsqueeze(0).to(device)
    lengths = torch.tensor([mfcc.size(1)], dtype=torch.long)

    with torch.no_grad():
        logits = model(mfcc, lengths)
        probs = logits.softmax(dim=1).squeeze(0)
    conf, pred_idx = probs.max(dim=0)
    return idx2word[int(pred_idx)], float(conf), probs.cpu().numpy()

word, conf, probs = predict_wav("prueba.wav", model_inf, idx2word, DEVICE)
print(f"Predicción: '{word}' (confianza {conf:.3f})")
for i, p in enumerate(probs):
    print(f"  {idx2word[i]:>6s}: {p:.3f}")