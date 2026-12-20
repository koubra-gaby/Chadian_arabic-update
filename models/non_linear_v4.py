import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from gensim.models import KeyedVectors


device = "cuda" if torch.cuda.is_available() else "cpu"
DIM = 1024  # FastText arabe et NLLB français

# ------------------------------------------------------------------
# 1. Données (vecteurs bruts, sans normalisation)
# ------------------------------------------------------------------
def load_data(ar_vecs, fr_vecs, val_ratio=0.1, seed=0):
    ar = torch.tensor(ar_vecs, dtype=torch.float32)
    fr = torch.tensor(fr_vecs, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(ar), generator=g)
    n_val = int(len(ar) * val_ratio)
    val, tr = perm[:n_val], perm[n_val:]
    return (ar[tr], fr[tr]), (ar[val], fr[val])

# ------------------------------------------------------------------
# 2. Modèles
# ------------------------------------------------------------------
class SpaceWarp(nn.Module):
    """Φ : déforme l'espace arabe. x' = x + MLP(x), initialisé à l'identité."""
    def __init__(self, dim=DIM, hidden=2048, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)

class Mapping(nn.Module):
    """W (1024x1024), gardée orthogonale (MUSE)."""
    def __init__(self, dim=DIM):
        super().__init__()
        self.W = nn.Parameter(torch.empty(dim, dim))
        nn.init.orthogonal_(self.W)

    def forward(self, x):
        return x @ self.W.T            # Wx pour chaque ligne x

    @torch.no_grad()
    def orthogonalize(self, beta=0.01):
        W = self.W
        self.W.copy_((1 + beta) * W - beta * (W @ W.T) @ W)

    @torch.no_grad()
    def procrustes(self, X, Y):
        # MODIF : sert uniquement à initialiser W avant l'entraînement
        U, _, Vh = torch.linalg.svd(Y.T @ X, full_matrices=False)
        self.W.copy_(U @ Vh)

# ------------------------------------------------------------------
# 3. Pertes
# ------------------------------------------------------------------
def structure_loss(x_warped, y):
    """cos(Φ(x_i), Φ(x_j)) ≈ cos(y_i, y_j) pour tout i != j du batch."""
    xa = F.normalize(x_warped, dim=1)
    yf = F.normalize(y, dim=1)
    S_ar, S_fr = xa @ xa.T, yf @ yf.T
    mask = ~torch.eye(len(xa), dtype=torch.bool, device=xa.device)
    return F.mse_loss(S_ar[mask], S_fr[mask])

def align_loss(mapping, x_warped, y):
    return ((mapping(x_warped) - y) ** 2).sum(1).mean()   # ||WΦ(x) - Y||²

# ------------------------------------------------------------------
# 4. Évaluation (P@1 par similarité cosinus)
# ------------------------------------------------------------------
@torch.no_grad()
def evaluate(phi, mapping, ar_val, fr_val, fr_candidates):
    phi.eval()
    pred = F.normalize(mapping(phi(ar_val.to(device))), dim=1)
    cand = F.normalize(fr_candidates.to(device), dim=1)
    gold = (F.normalize(fr_val.to(device), dim=1) @ cand.T).argmax(1)
    p1 = ((pred @ cand.T).argmax(1) == gold).float().mean().item()
    phi.train()
    return p1

# ------------------------------------------------------------------
# 5. Entraînement : dans chaque batch, étape A (Φ) puis étape B (W)
# ------------------------------------------------------------------
# MODIF : le paramètre lam_align a été supprimé (l'alignement ne sert plus qu'à W)
# MODIF : lam_align est de retour dans la signature

def train(ar_vecs, fr_vecs, epochs=200, batch_size=512,
          lr_phi=1e-4, lr_W=1e-3, lam_struct=1.0, lam_align=1.0,
          lam_id=0.1, patience=20):

    (ar_tr, fr_tr), (ar_val, fr_val) = load_data(ar_vecs, fr_vecs)

    phi = SpaceWarp().to(device)
    mapping = Mapping().to(device)
    opt_phi = torch.optim.Adam(phi.parameters(), lr=lr_phi, weight_decay=1e-5)
    opt_W = torch.optim.SGD(mapping.parameters(), lr=lr_W)

    loader = DataLoader(TensorDataset(ar_tr, fr_tr), batch_size=batch_size,
                        shuffle=True, drop_last=True)
    fr_candidates = torch.cat([fr_tr, fr_val])

    # Initialisation de W par Procrustes sur tout le jeu d'entraînement
    with torch.no_grad():
        phi.eval()
        mapping.procrustes(phi(ar_tr.to(device)), fr_tr.to(device))
        phi.train()
    p1_init = evaluate(phi, mapping, ar_val, fr_val, fr_candidates)
    print(f"Init Procrustes | val P@1 {p1_init:.3f}")

    best_p1 = p1_init
    best_state = ({k: v.clone() for k, v in phi.state_dict().items()},
                  {k: v.clone() for k, v in mapping.state_dict().items()})
    wait = 0

    for epoch in range(epochs):
        tot_s = tot_a = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            # ---- Étape A : transformer l'espace arabe (Φ, avec W fixe) ----
            xw = phi(x)
            l_struct = structure_loss(xw, y)
            l_align = align_loss(mapping, xw, y)      # MODIF : alignement de retour (W fixe)
            l_id = ((xw - x) ** 2).sum(1).mean()
            # MODIF : l'alignement est de nouveau dans la perte de Φ
            loss_phi = lam_struct * l_struct + lam_align * l_align + lam_id * l_id
            opt_phi.zero_grad(); loss_phi.backward(); opt_phi.step()

            # ---- Étape B : apprendre W sur l'espace transformé (Φ fixe) ----
            with torch.no_grad():
                xw = phi(x)
            l_W = align_loss(mapping, xw, y)
            opt_W.zero_grad(); l_W.backward(); opt_W.step()
            mapping.orthogonalize(beta=0.01)

            tot_s += l_struct.item(); tot_a += l_W.item()

        p1 = evaluate(phi, mapping, ar_val, fr_val, fr_candidates)
        n = len(loader)
        print(f"ep {epoch+1:3d} | struct {tot_s/n:.4f} | align {tot_a/n:.4f} | val P@1 {p1:.3f}")

        if p1 > best_p1:
            best_p1, wait = p1, 0
            best_state = ({k: v.clone() for k, v in phi.state_dict().items()},
                          {k: v.clone() for k, v in mapping.state_dict().items()})
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping."); break

    phi.load_state_dict(best_state[0]); mapping.load_state_dict(best_state[1])
    return phi, mapping

# ------------------------------------------------------------------
# 6. Application à tout l'espace FastText arabe (inchangé)
# ------------------------------------------------------------------
@torch.no_grad()
def transform_full_space(phi, mapping, all_ar_vecs, chunk=50000):
    phi.eval()
    X = torch.tensor(all_ar_vecs.vectors, dtype=torch.float32)
    warped, aligned = [], []
    for i in range(0, len(X), chunk):
        xw = phi(X[i:i+chunk].to(device))
        warped.append(xw.cpu()); aligned.append(mapping(xw).cpu())

    aligned_tensor = torch.cat(aligned)
    warped_tensor = torch.cat(warped)
    aligned_nump = aligned_tensor.numpy()
    vector_size = aligned_nump.shape[1]

    aligned_vectors_ar = KeyedVectors(vector_size)
    words_list = all_ar_vecs.index_to_key
    aligned_vectors_ar.add_vectors(words_list, aligned_nump)

    return warped_tensor, aligned_vectors_ar