import torch
import torch.nn as nn  # noqa: PLR0402
import torch.nn.functional as F
from gensim.models import KeyedVectors

device = "cuda" if torch.cuda.is_available() else "cpu"
DIM = 1024

CFG = {
    "epochs": 100, "batch_size": 512, "patience": 15,
    "lr_phi": 1e-4, "lr_W": 1e-3,
    "lam_struct": 1.0, "lam_align": 1.0, "lam_con": 1.0, "lam_id": 0.1, "lam_anchor": 1.0,
    "n_neg": 4096, "tau": 0.07,            # perte contrastive : nb de négatifs, température
    "n_anchor": 512,                    # nb de mots arabes non étiquetés par batch
    "csls_k": 10, "hub_size": 50000,       # CSLS : voisins pour la hubness, nb de mots arabes pour l'estimer
    "n_refine": 5, "refine_rank": 50000,   # raffinement : itérations, nb de mots arabes (les plus fréquents)
    "min_cos": 0.35, "max_new_pairs": 20000,
}

# ------------------------------------------------------------------
# 1. Dictionnaire (indices dans les matrices complètes)
# ------------------------------------------------------------------
import numpy as np
import torch

def split_dictionary(words_ar, vec_ar_extracted, words_fr, vec_fr_extracted,
                     vectors_ar, vectors_fr,
                     val_ratio=0.1, seed=0, split_by_arabic_word=True, check=True):
    """
    Entrées : les 4 sorties de extract_dictionary_vectors + les KeyedVectors complets.
    Sorties : (ia_tr, ifr_tr), (ia_val, ifr_val)
              = indices dans vectors_ar.vectors / vectors_fr.vectors.
    """
    assert len(words_ar) == len(words_fr) == len(vec_ar_extracted) == len(vec_fr_extracted)

    # 1. mot -> indice de ligne dans la matrice complète
    ar_idx = torch.tensor([vectors_ar.key_to_index[w] for w in words_ar], dtype=torch.long)
    fr_idx = torch.tensor([vectors_fr.key_to_index[w] for w in words_fr], dtype=torch.long)

    # 2. vérification : les indices pointent bien vers les vecteurs extraits
    if check:
        assert np.allclose(vectors_ar.vectors[ar_idx.numpy()], vec_ar_extracted, atol=1e-5), \
            "indices arabes incohérents avec les vecteurs extraits"
        assert np.allclose(vectors_fr.vectors[fr_idx.numpy()], vec_fr_extracted, atol=1e-5), \
            "indices français incohérents avec les vecteurs extraits"

    # 3. séparation train / validation
    g = torch.Generator().manual_seed(seed)
    if split_by_arabic_word:
        # on tire au sort des MOTS ARABES uniques : toutes les paires d'un même mot
        # arabe vont du même côté (évite qu'un mot vu à l'entraînement soit en validation)
        unique_ar = torch.unique(ar_idx)
        shuffled = unique_ar[torch.randperm(len(unique_ar), generator=g)]
        val_words = shuffled[:int(len(shuffled) * val_ratio)]
        is_val = torch.isin(ar_idx, val_words)
    else:
        perm = torch.randperm(len(ar_idx), generator=g)
        is_val = torch.zeros(len(ar_idx), dtype=torch.bool)
        is_val[perm[:int(len(perm) * val_ratio)]] = True

    return (ar_idx[~is_val], fr_idx[~is_val]), (ar_idx[is_val], fr_idx[is_val])

# ------------------------------------------------------------------
# 2. Modèles (inchangés)
# ------------------------------------------------------------------
class SpaceWarp(nn.Module):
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
    def __init__(self, dim=DIM):
        super().__init__()
        self.W = nn.Parameter(torch.empty(dim, dim))
        nn.init.orthogonal_(self.W)

    def forward(self, x):
        return x @ self.W.T

    @torch.no_grad()
    def orthogonalize(self, beta=0.01):
        W = self.W
        self.W.copy_((1 + beta) * W - beta * (W @ W.T) @ W)

    @torch.no_grad()
    def procrustes(self, X, Y):
        U, _, Vh = torch.linalg.svd(Y.T @ X, full_matrices=False)
        self.W.copy_(U @ Vh)

# ------------------------------------------------------------------
# 3. Pertes
# ------------------------------------------------------------------
def structure_loss(x_warped, y):
    """cos(x_i, x_j) ≈ cos(y_i, y_j), hors diagonale."""
    xa, yf = F.normalize(x_warped, dim=1), F.normalize(y, dim=1)
    S_a, S_y = xa @ xa.T, yf @ yf.T
    mask = ~torch.eye(len(xa), dtype=torch.bool, device=xa.device)
    return F.mse_loss(S_a[mask], S_y[mask])

def align_loss(mapping, x_warped, y):
    return ((mapping(x_warped) - y) ** 2).sum(1).mean()

def contrastive_loss(mapping, x_warped, cand_n, mask, tau):
    """InfoNCE : la projection du mot i doit être plus proche de sa traduction
    (colonne i) que des négatifs tirés dans tout le français.
    mask = True pour les candidats qui sont en réalité des traductions valides
    du même mot (doublons) : on les exclut pour ne pas pénaliser une bonne réponse."""
    proj = F.normalize(mapping(x_warped), dim=1)
    logits = (proj @ cand_n.T) / tau
    logits = logits.masked_fill(mask, float("-inf"))
    target = torch.arange(len(proj), device=proj.device)
    return F.cross_entropy(logits, target)

# ------------------------------------------------------------------
# 4. Outils CSLS
# ------------------------------------------------------------------
@torch.no_grad()
def mean_topk_sim(A, B, k=10, chunk=2048):
    """Pour chaque ligne de A : moyenne des k plus grandes similarités cosinus avec B.
    A et B doivent être normalisés."""
    out = []
    for i in range(0, len(A), chunk):
        out.append((A[i:i + chunk] @ B.T).topk(k, dim=1).values.mean(1))
    return torch.cat(out)

@torch.no_grad()
def project(phi, mapping, X, chunk=20000):
    """Applique Φ puis W, renvoie des vecteurs normalisés."""
    was_training = phi.training
    phi.eval()
    out = [F.normalize(mapping(phi(X[i:i + chunk])), dim=1) for i in range(0, len(X), chunk)]
    phi.train(was_training)
    return torch.cat(out)

@torch.no_grad()
def evaluate_csls(phi, mapping, ar_full, fr_n, ia_val, ifr_val, hub_idx, k=10, chunk=2048):
    """P@1 et P@5 avec CSLS, contre TOUT le vocabulaire français.
    CSLS(x,y) = 2cos(x,y) - r_fr(x) - r_ar(y)."""
    P_hub = project(phi, mapping, ar_full[hub_idx])          # arabes projetés (pour la hubness)
    r_fr_words = mean_topk_sim(fr_n, P_hub, k)               # hubness de chaque mot français
    Q = project(phi, mapping, ar_full[ia_val])
    hits1 = hits5 = 0
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]
        cos = q @ fr_n.T
        r_q = cos.topk(k, dim=1).values.mean(1, keepdim=True)
        csls = 2 * cos - r_q - r_fr_words[None, :]
        top5 = csls.topk(5, dim=1).indices
        gold = ifr_val[i:i + chunk, None]
        hits1 += (top5[:, :1] == gold).sum().item()
        hits5 += (top5 == gold).any(1).sum().item()
    return hits1 / len(Q), hits5 / len(Q)

# ------------------------------------------------------------------
# 5. Entraînement
# ------------------------------------------------------------------
def train(ar_full, fr_full, train_pairs, val_pairs, cfg=CFG):
    ar_full = torch.as_tensor(ar_full, dtype=torch.float32, device=device)
    fr_full = torch.as_tensor(fr_full, dtype=torch.float32, device=device)
    fr_n = F.normalize(fr_full, dim=1)
    Na, Nf = len(ar_full), len(fr_full)

    (ia_tr, ifr_tr), (ia_val, ifr_val) = train_pairs, val_pairs
    ia_tr, ifr_tr, ia_val, ifr_val = [t.to(device) for t in (ia_tr, ifr_tr, ia_val, ifr_val)]

    g = torch.Generator().manual_seed(0)
    hub_idx = torch.randperm(Na, generator=g)[:cfg["hub_size"]].to(device)

    phi, mapping = SpaceWarp().to(device), Mapping().to(device)
    opt_phi = torch.optim.Adam(phi.parameters(), lr=cfg["lr_phi"], weight_decay=1e-5)
    opt_W = torch.optim.SGD(mapping.parameters(), lr=cfg["lr_W"])

    B = cfg["batch_size"]
    best_p1, best_state, wait = -1.0, None, 0

    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(len(ia_tr), device=device)
        tot = {"struct": 0., "con": 0., "align": 0.}
        n_batches = 0

        for s in range(0, len(perm) - B + 1, B):          # on ignore le dernier batch incomplet
            b = perm[s:s + B]
            ia, ifr = ia_tr[b], ifr_tr[b]
            x, y = ar_full[ia], fr_full[ifr]

            # candidats = traductions du batch + négatifs tirés dans TOUT le français
            neg = torch.randint(0, Nf, (cfg["n_neg"],), device=device)
            cand_idx = torch.cat([ifr, neg])
            cand_n = fr_n[cand_idx]
            mask = cand_idx[None, :] == ifr[:, None]       # doublons de la bonne réponse
            ar_b = torch.arange(B, device=device)
            mask[ar_b, ar_b] = False                        # on garde la vraie traduction

            # mots arabes quelconques (hors dictionnaire) pour préserver la géométrie
            xu = ar_full[torch.randint(0, Na, (cfg["n_anchor"],), device=device)]

            # ---- Étape A : Φ (W fixe) ----
            xw = phi(x)
            l_struct = structure_loss(xw, y)
            l_align = align_loss(mapping, xw, y)
            l_con = contrastive_loss(mapping, xw, cand_n, mask, cfg["tau"])
            l_id = ((xw - x) ** 2).sum(1).mean()
            l_anchor = structure_loss(phi(xu), xu)         # cosinus entre mots arabes libres ≈ ceux d'origine
            loss_phi = (cfg["lam_struct"] * l_struct + cfg["lam_align"] * l_align
                        + cfg["lam_con"] * l_con + cfg["lam_id"] * l_id
                        + cfg["lam_anchor"] * l_anchor)
            opt_phi.zero_grad(); loss_phi.backward(); opt_phi.step()

            # ---- Étape B : W (Φ fixe) ----
            with torch.no_grad():
                xw = phi(x)
            l_W_align = align_loss(mapping, xw, y)
            l_W_con = contrastive_loss(mapping, xw, cand_n, mask, cfg["tau"])
            loss_W = cfg["lam_align"] * l_W_align + cfg["lam_con"] * l_W_con
            opt_W.zero_grad(); loss_W.backward(); opt_W.step()
            mapping.orthogonalize(beta=0.01)

            tot["struct"] += l_struct.item(); tot["con"] += l_W_con.item(); tot["align"] += l_W_align.item()
            n_batches += 1

        # Procrustes exact sur le dictionnaire d'entraînement
        with torch.no_grad():
            phi.eval()
            mapping.procrustes(phi(ar_full[ia_tr]), fr_full[ifr_tr])
            phi.train()

        # Évaluation + early stopping : CSLS sur TOUT le français
        p1, p5 = evaluate_csls(phi, mapping, ar_full, fr_n, ia_val, ifr_val, hub_idx, cfg["csls_k"])
        n = max(n_batches, 1)
        print(f"ep {epoch+1:3d} | struct {tot['struct']/n:.4f} | contr {tot['con']/n:.4f} "
              f"| align {tot['align']/n:.3f} | val CSLS P@1 {p1:.3f} P@5 {p5:.3f}")

        if p1 > best_p1:
            best_p1, wait = p1, 0
            best_state = ({k: v.clone() for k, v in phi.state_dict().items()},
                          {k: v.clone() for k, v in mapping.state_dict().items()})
        else:
            wait += 1
            if wait >= cfg["patience"]:
                print("Early stopping."); break

    phi.load_state_dict(best_state[0]); mapping.load_state_dict(best_state[1])
    ctx = {"ar_full": ar_full, "fr_full": fr_full, "fr_n": fr_n, "ia_tr": ia_tr, "ifr_tr": ifr_tr,
               "ia_val": ia_val, "ifr_val": ifr_val, "hub_idx": hub_idx}
    return phi, mapping, ctx

# ------------------------------------------------------------------
# 6. Raffinement itératif à la MUSE
# ------------------------------------------------------------------
@torch.no_grad()
def mutual_pairs(P_ar, fr_n, k=10, chunk=2048, min_cos=0.35, max_pairs=20000):
    """Paires (arabe, français) qui sont voisins CSLS l'un de l'autre dans les deux sens.
    P_ar et fr_n sont normalisés."""
    Na, Nf = len(P_ar), len(fr_n)
    r_ar = mean_topk_sim(P_ar, fr_n, k)       # hubness côté arabe projeté
    r_fr = mean_topk_sim(fr_n, P_ar, k)       # hubness côté français

    best_fr = torch.empty(Na, dtype=torch.long, device=P_ar.device)
    best_sc = torch.empty(Na, device=P_ar.device)
    for i in range(0, Na, chunk):             # arabe -> français
        s = 2 * (P_ar[i:i + chunk] @ fr_n.T) - r_ar[i:i + chunk, None] - r_fr[None, :]
        v, j = s.max(1)
        best_fr[i:i + chunk], best_sc[i:i + chunk] = j, v

    best_ar = torch.empty(Nf, dtype=torch.long, device=P_ar.device)
    for j in range(0, Nf, chunk):             # français -> arabe
        s = 2 * (fr_n[j:j + chunk] @ P_ar.T) - r_fr[j:j + chunk, None] - r_ar[None, :]
        best_ar[j:j + chunk] = s.argmax(1)

    ar_ids = torch.arange(Na, device=P_ar.device)
    mutual = best_ar[best_fr] == ar_ids
    cos = (P_ar * fr_n[best_fr]).sum(1)
    idx = (mutual & (cos >= min_cos)).nonzero().squeeze(1)
    if len(idx) > max_pairs:                  # on garde les plus sûres
        idx = idx[best_sc[idx].topk(max_pairs).indices]
    return idx, best_fr[idx]

@torch.no_grad()
def refine(phi, mapping, ctx, cfg=CFG):
    ar_full, fr_full, fr_n = ctx["ar_full"], ctx["fr_full"], ctx["fr_n"]
    ia_tr, ifr_tr = ctx["ia_tr"], ctx["ifr_tr"]
    ia_val, ifr_val, hub_idx = ctx["ia_val"], ctx["ifr_val"], ctx["hub_idx"]
    R = min(cfg["refine_rank"], len(ar_full))     # suppose ar_full trié par fréquence décroissante

    best_p1, _ = evaluate_csls(phi, mapping, ar_full, fr_n, ia_val, ifr_val, hub_idx, cfg["csls_k"])
    best_W = mapping.W.detach().clone()
    print(f"Avant raffinement : val CSLS P@1 {best_p1:.3f}")

    known = torch.zeros(len(ar_full), dtype=torch.bool, device=ar_full.device)
    known[ia_tr] = True                           # le dictionnaire d'origine reste prioritaire
    known[ia_val] = True                          # on exclut la validation : pas de fuite

    for it in range(cfg["n_refine"]):
        P = project(phi, mapping, ar_full[:R])
        idx, fr_match = mutual_pairs(P, fr_n, cfg["csls_k"], min_cos=cfg["min_cos"],
                                     max_pairs=cfg["max_new_pairs"])
        new = ~known[idx]
        ia_ext = torch.cat([ia_tr, idx[new]])
        ifr_ext = torch.cat([ifr_tr, fr_match[new]])

        phi.eval()
        mapping.procrustes(phi(ar_full[ia_ext]), fr_full[ifr_ext])
        p1, p5 = evaluate_csls(phi, mapping, ar_full, fr_n, ia_val, ifr_val, hub_idx, cfg["csls_k"])
        print(f"Raffinement {it+1} | +{int(new.sum())} paires | dico = {len(ia_ext)} "
              f"| val CSLS P@1 {p1:.3f} P@5 {p5:.3f}")

        if p1 > best_p1:
            best_p1, best_W = p1, mapping.W.detach().clone()
        else:
            print("Pas d'amélioration : on garde la meilleure W et on arrête.")
            break
    mapping.W.copy_(best_W)
    return mapping

# ------------------------------------------------------------------
# 7. Application à tout l'espace arabe + traduction
# ------------------------------------------------------------------
@torch.no_grad()
def transform_full_space(phi, mapping, ar_full, chunk=20000):
    phi.eval()
    X = torch.as_tensor(ar_full.vectors, dtype=torch.float32)
    warped, aligned = [], []
    for i in range(0, len(X), chunk):
        xw = phi(X[i:i + chunk].to(device))
        warped.append(xw.cpu()); aligned.append(mapping(xw).cpu())

    # 1. Concaténer correctement les tenseurs PyTorch pour aplatir la dimension des blocs
    aligned_tensor = torch.cat(aligned)
    warped_tensor = torch.cat(warped)

    # 2. Convertir en tableau NumPy (dimension 2D attendue : [36426, 1024])
    aligned_nump = aligned_tensor.numpy()
    
    # 3. Récupérer la vraie dimension des vecteurs (ex: 1024)
    vector_size = aligned_nump.shape[1]
    
    # 4. Créer un nouvel objet KeyedVectors vide avec la bonne dimension (1024)
    aligned_vectors_ar = KeyedVectors(vector_size)
    
    # 5. Récupérer la liste de tous les mots
    words_list = ar_full.index_to_key

    # 6. Ajouter les vecteurs de manière sécurisée
    aligned_vectors_ar.add_vectors(words_list, aligned_nump)

    return warped_tensor, aligned_vectors_ar

@torch.no_grad()
def build_csls_index(ar_in_fr, vectors_fr, k=10, hub_size=50000, seed=0):
    """Prépare ce qui est coûteux, une seule fois :
    - vecteurs arabes projetés et français, normalisés
    - hubness r_fr de chaque mot français (CSLS)
    ar_in_fr   : KeyedVectors (sortie de transform_full_space)
    vectors_fr : KeyedVectors français (NLLB)"""
    A = F.normalize(torch.as_tensor(ar_in_fr.vectors, dtype=torch.float32, device=device), dim=1)
    Fr = F.normalize(torch.as_tensor(vectors_fr.vectors, dtype=torch.float32, device=device), dim=1)

    g = torch.Generator().manual_seed(seed)                    # échantillon reproductible
    hub = torch.randperm(len(A), generator=g)[:hub_size].to(device)
    r_fr = mean_topk_sim(Fr, A[hub], k)                        # (Nf,) hubness des mots français
    return {"A": A, "Fr": Fr, "r_fr": r_fr, "k": k}

@torch.no_grad()
def translate_csls(words, index, ar_in_fr, vectors_fr, topn=5, chunk=2048):
    """words : liste de mots arabes.
    Renvoie {mot arabe: [(mot français, score CSLS), ...]} du meilleur au moins bon."""
    A, Fr, r_fr, k = index["A"], index["Fr"], index["r_fr"], index["k"]

    known = [w for w in words if w in ar_in_fr.key_to_index]
    missing = [w for w in words if w not in ar_in_fr.key_to_index]
    if missing:
        print("Absents du vocabulaire arabe :", missing)

    out = {}
    for s in range(0, len(known), chunk):
        batch = known[s:s + chunk]
        ids = torch.tensor([ar_in_fr.key_to_index[w] for w in batch], device=device)
        cos = A[ids] @ Fr.T                                         # (b, Nf)
        r_q = cos.topk(k, dim=1).values.mean(1, keepdim=True)       # hubness du mot arabe
        csls = 2 * cos - r_q - r_fr[None, :]
        vals, top = csls.topk(topn, dim=1)
        for w, v_row, t_row in zip(batch, vals.cpu(), top.cpu()):
            out[w] = [(vectors_fr.index_to_key[j], round(sc, 3))
                      for j, sc in zip(t_row.tolist(), v_row.tolist())]
    return out

# ------------------------------------------------------------------
# Utilisation
# ------------------------------------------------------------------
# ar_full  : (Na, 1024) tout FastText arabe (trié par fréquence si possible)
# fr_full  : (Nf, 1024) tout NLLB français
# dict_ar_idx[i], dict_fr_idx[i] : indices dans ar_full / fr_full de la paire i
#
# phi, mapping, ctx = train(ar_full, fr_full, dict_ar_idx, dict_fr_idx)
# mapping = refine(phi, mapping, ctx)
# ar_warped, ar_in_fr = transform_full_space(phi, mapping, ar_full)
# top = translate_csls(ar_in_fr, fr_full, ar_ids=[word2idx["ammi"]])