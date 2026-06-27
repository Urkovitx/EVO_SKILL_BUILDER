import streamlit as st
from streamlit_drawable_canvas import st_canvas
import re
import pandas as pd
import csv
# TRAINING_TEST_IMPORTS_EVO
import json
import datetime
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image, ImageOps
from core.models import SmallCharCNN
from core.locks import training_lock

from pathlib import Path

from core.config import (
    DEFAULT_ALPHABET,
    MIN_EXAMPLES_PER_CLASS,
    RECOMMENDED_EXAMPLES_PER_CLASS,
    LOCK_FILE,
)
from core.storage import (
    create_project,
    list_projects,
    load_project_config,
    save_project_config,
    save_uploaded_files,
)
from core.locks import is_locked, read_lock
from core.utils import load_first_page_image, crop_relative, draw_roi_overlay, split_fixed_slots, crop_box_pixels, draw_char_boxes_overlay, resize_for_zoom, trim_to_ink_bbox, slot_ink_ratio

st.set_page_config(
    page_title="EVO Data Capture",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Autenticació ----------
USERS = {
    "admin": {"password": "admin", "role": "Mode Builder/Admin", "name": "Administrador"},
    "user": {"password": "user", "role": "Mode Operador", "name": "Operador"},
}

def show_login_screen():
    """Pantalla de login centrada amb estil corporatiu."""
    st.markdown("""
    <style>
    .login-container {
        max-width: 420px;
        margin: 4rem auto;
        padding: 2.5rem;
        background: #ffffff;
        border-radius: 16px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.12);
    }
    .login-title {
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 0.3rem;
    }
    .login-subtitle {
        text-align: center;
        font-size: 0.95rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .login-hint {
        text-align: center;
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

    col_left, col_center, col_right = st.columns([1, 1.5, 1])

    with col_center:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        st.markdown('<div class="login-title">🔐 EVO Data Capture</div>', unsafe_allow_html=True)
        st.markdown('<div class="login-subtitle">Extracció assistida de dades documentals</div>', unsafe_allow_html=True)

        username = st.text_input("Usuari", placeholder="admin / user", key="login_user")
        password = st.text_input("Contrasenya", type="password", placeholder="••••••", key="login_pass")

        if st.button("Entrar", type="primary", use_container_width=True):
            user = USERS.get(username.strip().lower())
            if user and user["password"] == password:
                st.session_state["authenticated"] = True
                st.session_state["username"] = username.strip().lower()
                st.session_state["user_role"] = user["role"]
                st.session_state["user_name"] = user["name"]
                st.rerun()
            else:
                st.error("Usuari o contrasenya incorrectes.")

        st.markdown('<div class="login-hint">Demo: <b>admin/admin</b> (Builder) · <b>user/user</b> (Operador)</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Comprovar autenticació
if not st.session_state.get("authenticated", False):
    show_login_screen()
    st.stop()

st.title("EVO Data Capture")
st.caption(f"Benvingut/da, {st.session_state.get('user_name', 'Usuari')} · Extracció assistida de dades documentals.")

PAGE_LABELS = {
    "00 · Estat": "Estat del sistema",
    "01 · Crear projecte": "Crear projecte",
    "02 · Upload documents": "Documents d'exemple",
    "03 · ROI bàsica": "Zona de lectura",
    "04 · Dataset / labeling": "Etiquetatge",
    "05 · Training": "Entrenament",
    "06 · Test skill": "Provar model",
    "07 · Run batch": "Processar documents",
}

BUILDER_PAGES = [
    "00 · Estat",
    "01 · Crear projecte",
    "02 · Upload documents",
    "03 · ROI bàsica",
    "04 · Dataset / labeling",
    "05 · Training",
    "06 · Test skill",
    "07 · Run batch",
]

OPERATOR_PAGES = [
    "00 · Estat",
    "07 · Run batch",
]

ROLE_PAGES = {
    "Mode Operador": OPERATOR_PAGES,
    "Mode Builder/Admin": BUILDER_PAGES,
}

with st.sidebar:
    st.header("Espai de treball")

    # Mostrar usuari i botó de logout
    st.markdown(f"👤 **{st.session_state.get('user_name', 'Usuari')}**")
    if st.button("🚪 Tancar sessió", use_container_width=True):
        for key in ["authenticated", "username", "user_role", "user_name"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.markdown("---")

    # Selector de mode (l'admin pot canviar; l'operador només veu el seu)
    user_role = st.session_state.get("user_role", "Mode Operador")
    if user_role == "Mode Builder/Admin":
        role = st.radio("Mode", list(ROLE_PAGES.keys()))
    else:
        role = "Mode Operador"
        st.radio("Mode", ["Mode Operador"], disabled=True)

    role_pages = ROLE_PAGES.get(role, OPERATOR_PAGES)
    page_by_label = {PAGE_LABELS[p]: p for p in role_pages}
    selected_page_label = st.radio("Pantalla", list(page_by_label.keys()))
    page = page_by_label[selected_page_label]

    if role == "Mode Operador":
        st.caption("Flux orientat a carregar documents, revisar resultats i exportar.")
    else:
        st.caption("Flux d'administració per configurar, etiquetar i entrenar models.")

    st.markdown("---")
    st.subheader("Estat d'entrenament")
    if is_locked():
        st.error("Entrenament en curs")
        st.code(read_lock())
    else:
        st.success("Recursos disponibles")

projects = list_projects()

def select_project():
    projects = list_projects()
    if not projects:
        st.warning("Encara no hi ha projectes.")
        return None, None

    labels = [p.name for p in projects]
    selected = st.selectbox("Projecte", labels)
    pdir = next(p for p in projects if p.name == selected)
    return pdir, load_project_config(pdir)


def format_status(status: str) -> str:
    labels = {
        "created": "Projecte creat",
        "documents_uploaded": "Documents carregats",
        "roi_defined": "Zona de lectura configurada",
        "samples_labeling_canvas": "Mostres en etiquetatge",
        "review_samples_added": "Correccions afegides a entrenament",
        "trained_demo": "Model entrenat",
        "trained": "Model entrenat",
    }
    return labels.get(str(status or ""), str(status or "Sense estat"))


def config_for_display(config: dict) -> dict:
    out = dict(config)
    out["estat"] = format_status(out.pop("status", None))
    return out



# ---------- Training/Test helpers ----------

def normalize_char_pil(img: Image.Image) -> torch.Tensor:
    """
    Normalització consistent per training i inferència.
    Crop RGB/gray -> tensor 1x32x32 amb tinta alta sobre fons baix.
    """
    img = img.convert("L")
    img = ImageOps.autocontrast(img)

    w, h = img.size
    if w <= 0 or h <= 0:
        img = Image.new("L", (32, 32), 255)
    else:
        pad = max(2, int(max(w, h) * 0.20))
        canvas = Image.new("L", (w + 2 * pad, h + 2 * pad), 255)
        canvas.paste(img, (pad, pad))

        w2, h2 = canvas.size
        side = max(w2, h2)
        square = Image.new("L", (side, side), 255)
        square.paste(canvas, ((side - w2) // 2, (side - h2) // 2))
        img = square.resize((32, 32), Image.Resampling.LANCZOS)

    arr = np.asarray(img).astype("float32") / 255.0
    arr = 1.0 - arr  # fons blanc -> 0, tinta -> alt
    return torch.from_numpy(arr).unsqueeze(0)


class CharSamplesDataset(Dataset):
    def __init__(self, samples_dir: Path, alphabet: str):
        self.samples_dir = Path(samples_dir)
        self.alphabet = alphabet
        self.char_to_idx = {ch: i for i, ch in enumerate(alphabet)}
        self.idx_to_char = {i: ch for ch, i in self.char_to_idx.items()}
        self.items = []

        for ch in alphabet:
            cdir = self.samples_dir / ch
            if not cdir.exists():
                continue
            for p in sorted(cdir.glob("*.png")):
                self.items.append((p, self.char_to_idx[ch], ch))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label_idx, ch = self.items[idx]
        img = Image.open(path).convert("RGB")
        x = normalize_char_pil(img)
        y = torch.tensor(label_idx, dtype=torch.long)
        return x, y, str(path), ch


def collect_sample_counts(samples_dir: Path, alphabet: str) -> dict:
    out = {}
    for ch in alphabet:
        cdir = samples_dir / ch
        out[ch] = len(list(cdir.glob("*.png"))) if cdir.exists() else 0
    return out


def train_char_cnn_for_project(pdir: Path, config: dict, epochs: int = 15, batch_size: int = 16, lr: float = 1e-3) -> dict:
    """
    Entrena CNN petita amb les mostres actuals.
    Permet dataset incomplet per validar pipeline.
    """
    samples_dir = pdir / "samples"
    models_dir = pdir / "models"
    reports_dir = pdir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    alphabet = str(config.get("alphabet", DEFAULT_ALPHABET))
    dataset = CharSamplesDataset(samples_dir, alphabet)

    if len(dataset) < 2:
        raise RuntimeError("No hi ha prou mostres per entrenar. Necessito almenys 2 crops.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCharCNN(num_classes=len(alphabet)).to(device)

    # Split simple per validació
    if len(dataset) >= 5:
        val_size = max(1, int(len(dataset) * 0.20))
    else:
        val_size = 1

    train_size = len(dataset) - val_size
    if train_size < 1:
        train_size = 1
        val_size = len(dataset) - 1

    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, max(1, train_size)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, val_size)), shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_ok = 0
        train_total = 0

        for x, y, _, _ in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item()) * x.size(0)
            pred = logits.argmax(dim=1)
            train_ok += int((pred == y).sum().item())
            train_total += int(y.numel())

        model.eval()
        val_loss = 0.0
        val_ok = 0
        val_total = 0

        with torch.no_grad():
            for x, y, _, _ in val_loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = F.cross_entropy(logits, y)

                val_loss += float(loss.item()) * x.size(0)
                pred = logits.argmax(dim=1)
                val_ok += int((pred == y).sum().item())
                val_total += int(y.numel())

        history.append({
            "epoch": epoch,
            "train_loss": train_loss / max(1, train_total),
            "train_acc": train_ok / max(1, train_total),
            "val_loss": val_loss / max(1, val_total),
            "val_acc": val_ok / max(1, val_total),
        })

    model_path = models_dir / "model_latest.pt"
    metrics_path = reports_dir / "metrics_latest.json"

    payload = {
        "model_state_dict": model.state_dict(),
        "alphabet": alphabet,
        "project_id": config.get("project_id"),
        "field_name": config.get("field_name"),
        "fixed_length": config.get("fixed_length"),
        "roi": config.get("roi"),
        "normalization": "pil_grayscale_autocontrast_invert_32x32",
    }

    torch.save(payload, model_path)

    metrics = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "cuda": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "num_samples": len(dataset),
        "alphabet": alphabet,
        "counts": collect_sample_counts(samples_dir, alphabet),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "history": history,
        "model_path": str(model_path),
    }

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def load_trained_model_for_project(pdir: Path):
    config = load_project_config(pdir)
    alphabet = str(config.get("alphabet", DEFAULT_ALPHABET))
    model_path = pdir / "models" / "model_latest.pt"

    if not model_path.exists():
        raise RuntimeError("No hi ha cap model entrenat. Primer ves a Entrenament.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device)

    alphabet = ckpt.get("alphabet", alphabet)
    model = SmallCharCNN(num_classes=len(alphabet)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, alphabet, device, ckpt


def predict_char_image(model, alphabet: str, device, img: Image.Image) -> dict:
    x = normalize_char_pil(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]

    order = np.argsort(probs)[::-1]
    top = []
    for idx in order[:5]:
        top.append({
            "classe": alphabet[int(idx)],
            "prob": float(probs[int(idx)]),
        })

    best = top[0]
    return {
        "pred": best["classe"],
        "confidence": best["prob"],
        "top": top,
    }




# ---------- Runtime Batch helpers ----------

def build_box_template_from_labels(pdir: Path, fixed_length: int) -> list:
    """
    Construeix una plantilla de caixes per posició a partir de labels.csv.

    Usa els crops manuals canvas:
    - pos / slot_idx
    - box_x0, box_y0, box_x1, box_y1

    Retorna llista ordenada pos 1..N.
    """
    labels_csv = pdir / "labels.csv"

    if not labels_csv.exists():
        raise RuntimeError("No existeix labels.csv. Primer etiqueta caràcters a 04 · Dataset / labeling.")

    df = pd.read_csv(labels_csv)

    # Compatibilitat: canvas_manual usa 'pos'; versions anteriors poden usar 'slot_idx'
    if "pos" not in df.columns and "slot_idx" in df.columns:
        df["pos"] = df["slot_idx"]

    required = ["pos", "box_x0", "box_y0", "box_x1", "box_y1"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"labels.csv no té columnes de caixa necessàries: {missing}")

    out = []

    for pos in range(1, int(fixed_length) + 1):
        sub = df[df["pos"].astype(int) == pos]

        if sub.empty:
            raise RuntimeError(f"No hi ha cap caixa etiquetada per la posició {pos}.")

        box = {
            "pos": pos,
            "x0": int(round(float(sub["box_x0"].mean()))),
            "y0": int(round(float(sub["box_y0"].mean()))),
            "x1": int(round(float(sub["box_x1"].mean()))),
            "y1": int(round(float(sub["box_y1"].mean()))),
            "n": int(len(sub)),
        }
        out.append(box)

    return out


def infer_default_trim_from_labels(pdir: Path) -> dict:
    """
    Recupera configuració d'auto-trim més recent del labels.csv.
    Si no existeix, retorna defaults.
    """
    labels_csv = pdir / "labels.csv"

    defaults = {
        "auto_trim": True,
        "trim_threshold": 245,
        "trim_pad": 4,
    }

    if not labels_csv.exists():
        return defaults

    try:
        df = pd.read_csv(labels_csv)
        if df.empty:
            return defaults

        last = df.iloc[-1]

        return {
            "auto_trim": bool(last.get("auto_trim", defaults["auto_trim"])),
            "trim_threshold": int(last.get("trim_threshold", defaults["trim_threshold"])),
            "trim_pad": int(last.get("trim_pad", defaults["trim_pad"])),
        }

    except Exception:
        return defaults


def predict_document_code_from_path(
    path: Path,
    config: dict,
    model,
    alphabet: str,
    device,
    box_template: list,
    use_auto_trim: bool = True,
    trim_threshold: int = 245,
    trim_pad: int = 4,
) -> dict:
    """
    Prediu el codi complet d'un document nou:
    document -> ROI -> auto-trim -> caixes plantilla -> CNN per caràcter.
    """
    roi = config.get("roi")
    fixed_length = int(config.get("fixed_length", 0) or 0)

    if not roi:
        raise RuntimeError("Aquest projecte no té ROI guardada.")

    img = load_first_page_image(path, dpi=150)
    crop_raw = crop_relative(img, roi)

    if use_auto_trim:
        crop = trim_to_ink_bbox(crop_raw, threshold=int(trim_threshold), pad_px=int(trim_pad))
    else:
        crop = crop_raw.convert("RGB")

    chars = []
    confs = []
    pos_details = []
    char_crops = []

    for b in box_template:
        box = {
            "x0": b["x0"],
            "y0": b["y0"],
            "x1": b["x1"],
            "y1": b["y1"],
        }

        ch_img = crop_box_pixels(crop, box)
        pred = predict_char_image(model, alphabet, device, ch_img)

        chars.append(pred["pred"])
        confs.append(float(pred["confidence"]))
        char_crops.append(ch_img)

        pos_details.append({
            "pos": int(b["pos"]),
            "pred": pred["pred"],
            "confidence": float(pred["confidence"]),
            "box": box,
            "top": pred["top"],
        })

    code = "".join(chars)

    min_conf = min(confs) if confs else 0.0
    avg_conf = float(sum(confs) / max(1, len(confs)))

    return {
        "file": path.name,
        "code": code,
        "min_conf": min_conf,
        "avg_conf": avg_conf,
        "pos_details": pos_details,
        "crop_raw": crop_raw,
        "crop": crop,
        "char_crops": char_crops,
        "fixed_length": fixed_length,
    }


def save_uploaded_batch_files(pdir: Path, uploaded_files) -> Path:
    """
    Desa batch uploads dins del projecte per poder processar-los com Path.
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = pdir / "runtime_batches" / ts
    run_dir.mkdir(parents=True, exist_ok=True)

    for uf in uploaded_files:
        target = run_dir / uf.name
        target.write_bytes(uf.getbuffer())

    return run_dir


def save_operator_review_corrections(
    pdir: Path,
    config: dict,
    pred: dict,
    corrected_code: str,
    use_auto_trim: bool,
    trim_threshold: int,
    trim_pad: int,
) -> dict:
    """
    Guarda una correcció de l'operador com a noves mostres etiquetades.
    Cada posició corregida/confirmada genera un PNG i una fila a labels.csv.
    """
    alphabet = str(config.get("alphabet", DEFAULT_ALPHABET))
    fixed_length = int(config.get("fixed_length", 0) or 0)
    clean_code = "".join([c for c in corrected_code.strip().upper() if c in alphabet])

    if len(clean_code) != fixed_length:
        raise ValueError(f"El valor corregit ha de tenir {fixed_length} caràcters vàlids.")

    char_crops = pred.get("char_crops", [])
    pos_details = pred.get("pos_details", [])

    if len(char_crops) < fixed_length or len(pos_details) < fixed_length:
        raise ValueError("No hi ha prou retalls de caràcter per guardar la correcció.")

    samples_dir = pdir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    labels_csv = pdir / "labels.csv"

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(pred.get("file", "document")))[:80]
    roi = config.get("roi") or {}

    fieldnames = [
        "timestamp",
        "project_id",
        "source_doc",
        "truth",
        "pos",
        "label",
        "image_path",
        "mode",
        "ink_ratio",
        "box_x0",
        "box_y0",
        "box_x1",
        "box_y1",
        "roi_x0",
        "roi_y0",
        "roi_x1",
        "roi_y1",
        "auto_trim",
        "trim_threshold",
        "trim_pad",
        "zoom",
    ]

    write_header = not labels_csv.exists()
    rows_written = 0
    saved_paths = []

    with labels_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for idx, label in enumerate(clean_code):
            ch_img = char_crops[idx]
            detail = pos_details[idx]
            box = detail.get("box", {})

            class_dir = samples_dir / label
            class_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{safe_stem}_{ts}_review_pos{idx+1:02d}_{label}.png"
            out_path = class_dir / out_name
            ch_img.save(out_path)

            ink = slot_ink_ratio(ch_img, threshold=int(trim_threshold))
            writer.writerow({
                "timestamp": ts,
                "project_id": config.get("project_id"),
                "source_doc": pred.get("file"),
                "truth": clean_code,
                "pos": idx + 1,
                "label": label,
                "image_path": str(out_path),
                "mode": "operator_review",
                "ink_ratio": ink,
                "box_x0": box.get("x0", ""),
                "box_y0": box.get("y0", ""),
                "box_x1": box.get("x1", ""),
                "box_y1": box.get("y1", ""),
                "roi_x0": roi.get("x0"),
                "roi_y0": roi.get("y0"),
                "roi_x1": roi.get("x1"),
                "roi_y1": roi.get("y1"),
                "auto_trim": use_auto_trim,
                "trim_threshold": trim_threshold,
                "trim_pad": trim_pad,
                "zoom": "",
            })

            rows_written += 1
            saved_paths.append(str(out_path))

    config["status"] = "review_samples_added"
    save_project_config(pdir, config)

    return {
        "corrected_code": clean_code,
        "rows_written": rows_written,
        "saved_paths": saved_paths,
    }


def delete_all_samples(samples_dir: Path, labels_csv: Path):
    """
    Elimina totes les mostres de caràcters guardades i el fitxer labels.csv
    per a un projecte donat.
    """
    if samples_dir.exists():
        for item in samples_dir.iterdir():
            if item.is_dir():
                for file in item.glob("*.png"):
                    file.unlink()  # Elimina arxius .png
                # Intenta eliminar el subdirectori si està buit.
                # Si no està buit (per ex. conté .DS_Store), la excepció
                # serà silenciosa per no bloquejar l'eliminació d'altres.
                try:
                    item.rmdir()
                except OSError:
                    pass
        # Finalment, intenta eliminar el directori principal de samples
        try:
            samples_dir.rmdir()
        except OSError:
            pass
    if labels_csv.exists():
        labels_csv.unlink()      # Elimina labels.csv


if page == "00 · Estat":
    st.subheader("Estat del sistema")

    st.write("Projectes trobats:", len(projects))

    if projects:
        rows = []
        for p in projects:
            try:
                c = load_project_config(p)
                rows.append({
                    "project_id": c.get("project_id"),
                    "nom": c.get("project_name"),
                    "departament": c.get("department"),
                    "camp": c.get("field_name"),
                    "alfabet": c.get("alphabet"),
                    "longitud": c.get("fixed_length"),
                    "estat": format_status(c.get("status")),
                })
            except Exception as e:
                rows.append({"project_id": p.name, "estat": f"Error: {e}"})

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info("""
Capacitats actuals:
- zona de lectura configurada per projecte
- camps de longitud fixa
- alfabet configurable per camp
- una feina d'entrenament a la vegada
- validació humana recomanada abans d'exportar resultats
""")

elif page == "01 · Crear projecte":
    st.subheader("Crear projecte d'extracció")

    with st.form("create_project_form"):
        project_name = st.text_input("Nom del projecte", placeholder="SAT_partes_codigo_instalacion")
        department = st.text_input("Departament", placeholder="SAT / RRHH / Qualitat / Logística")
        field_name = st.text_input("Camp a llegir", placeholder="numero_parte / codigo_instalacion / empleado")
        alphabet = st.text_input("Alfabet permès", value=DEFAULT_ALPHABET)
        fixed_length = st.number_input("Longitud fixa del camp", min_value=1, max_value=64, value=7, step=1)

        st.markdown("### Condicions inicials")
        st.warning("""
Per aquesta versió:
- el camp ha d'estar sempre en una zona similar del document
- el camp ha de tenir longitud fixa
- és recomanable començar amb només dígits
- mínim 15 exemples per classe
""")

        submitted = st.form_submit_button("Crear projecte", type="primary")

    if submitted:
        if not project_name or not field_name or not alphabet:
            st.error("Falten dades obligatòries.")
        else:
            pdir = create_project(project_name, department, field_name, alphabet, int(fixed_length))
            st.success(f"Projecte creat: {pdir.name}")
            st.code(str(pdir))

elif page == "02 · Upload documents":
    st.subheader("Documents d'exemple")
    pdir, config = select_project()

    if pdir:
        st.json(config_for_display(config))
        uploaded = st.file_uploader(
            "Puja documents d'exemple",
            type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
        )

        if uploaded and st.button("Guardar documents", type="primary"):
            saved = save_uploaded_files(pdir, uploaded)
            config["status"] = "documents_uploaded"
            save_project_config(pdir, config)
            st.success(f"Guardats {len(saved)} documents.")
            st.write(saved)

elif page == "03 · ROI bàsica":
    st.subheader("Zona de lectura")
    st.caption("Defineix visualment la zona del document que conté el camp a extreure.")

    pdir, config = select_project()

    if pdir:
        upload_dir = pdir / "uploads"
        docs = sorted([p for p in upload_dir.iterdir() if p.is_file()]) if upload_dir.exists() else []

        if not docs:
            st.warning("Primer puja documents.")
        else:
            doc = st.selectbox("Document per calibrar ROI", [p.name for p in docs])
            path = next(p for p in docs if p.name == doc)

            img = load_first_page_image(path, dpi=130)
            w, h = img.size

            current_roi = config.get("roi") or {
                "x0": 0.50,
                "y0": 0.00,
                "x1": 0.98,
                "y1": 0.25,
            }

            st.markdown("### 1) Ajust visual de zona")
            st.info("Mou els controls i valida el rectangle vermell i el retall ampliat. Quan el retall contingui només el camp, desa la zona de lectura.")

            # Presets ràpids per no començar des de zero
            p1, p2, p3, p4 = st.columns(4)
            if p1.button("Preset: superior dreta"):
                current_roi = {"x0": 0.55, "y0": 0.00, "x1": 0.98, "y1": 0.22}
            if p2.button("Preset: capçalera ampla"):
                current_roi = {"x0": 0.25, "y0": 0.00, "x1": 0.98, "y1": 0.28}
            if p3.button("Preset: centre dreta"):
                current_roi = {"x0": 0.45, "y0": 0.20, "x1": 0.98, "y1": 0.55}
            if p4.button("Preset: full ample"):
                current_roi = {"x0": 0.00, "y0": 0.00, "x1": 1.00, "y1": 0.35}

            c_img, c_sliders = st.columns([1.25, 1.0], gap="large")

            with c_sliders:
                st.markdown("#### Coordenades de la zona")

                x0 = st.slider("x0 · esquerra", 0.0, 1.0, float(current_roi.get("x0", 0.50)), 0.005)
                y0 = st.slider("y0 · dalt",     0.0, 1.0, float(current_roi.get("y0", 0.00)), 0.005)
                x1 = st.slider("x1 · dreta",    0.0, 1.0, float(current_roi.get("x1", 0.98)), 0.005)
                y1 = st.slider("y1 · baix",     0.0, 1.0, float(current_roi.get("y1", 0.25)), 0.005)

                # Normalitzem perquè no peti si es creuen sliders
                rx0, rx1 = sorted([x0, x1])
                ry0, ry1 = sorted([y0, y1])
                roi = {"x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1}

                px = {
                    "x0_px": int(w * rx0),
                    "y0_px": int(h * ry0),
                    "x1_px": int(w * rx1),
                    "y1_px": int(h * ry1),
                    "ample_px": int(w * (rx1 - rx0)),
                    "alt_px": int(h * (ry1 - ry0)),
                }

                st.markdown("#### Zona en píxels")
                st.json(px)

                if px["ample_px"] < 10 or px["alt_px"] < 10:
                    st.error("Zona massa petita. Mou x1/y1 o separa x0/x1.")
                elif px["ample_px"] > w * 0.95 and px["alt_px"] > h * 0.8:
                    st.warning("Zona massa gran. Pot reduir la precisió del model.")

                if st.button("💾 Desar zona de lectura", type="primary", use_container_width=True):
                    config["roi"] = roi
                    config["status"] = "roi_defined"
                    save_project_config(pdir, config)
                    st.success("Zona de lectura desada.")
                    st.json(roi)

            with c_img:
                st.markdown("#### Pàgina amb zona marcada")
                try:
                    overlay = draw_roi_overlay(img, roi)
                    st.image(overlay, caption="Rectangle vermell = zona seleccionada", use_container_width=True)
                except Exception as e:
                    st.error(f"No he pogut dibuixar la zona: {e}")
                    st.image(img, caption="Pàgina completa", use_container_width=True)

            st.markdown("---")
            st.markdown("### 2) Retall resultant ampliat")
            try:
                crop = crop_relative(img, roi)
                st.image(crop, caption="Zona que s'utilitzarà per entrenar i predir", use_container_width=False)

                cw, ch = crop.size
                st.caption(f"Mida del retall: {cw} x {ch} px")

                if cw < 40 or ch < 20:
                    st.error("Retall massa petit per entrenar bé. Amplia una mica la zona.")
                elif ch > 250:
                    st.warning("Retall molt alt. Intenta incloure només la línia o camp.")
                else:
                    st.success("Zona visualment usable si el camp queda complet dins del retall.")
            except Exception as e:
                st.error(f"No he pogut generar el retall: {e}")

            st.markdown("### 3) Previsualització de la mateixa zona en altres documents")
            other_docs = [p for p in docs if p != path][:5]
            if other_docs:
                cols = st.columns(min(3, len(other_docs)))
                for i, op in enumerate(other_docs):
                    with cols[i % len(cols)]:
                        try:
                            oimg = load_first_page_image(op, dpi=100)
                            ocrop = crop_relative(oimg, roi)
                            st.image(ocrop, caption=op.name[:45], use_container_width=True)
                        except Exception as e:
                            st.caption(f"{op.name}: {e}")
            else:
                st.caption("No hi ha altres documents per validar la generalització de la zona.")


elif page == "04 · Dataset / labeling":
    st.subheader("Etiquetatge de mostres")
    st.caption("Dibuixa manualment el retall de cada caràcter per crear mostres de qualitat.")

    import csv
    from datetime import datetime

    pdir, config = select_project()

    if pdir:
        st.json(config_for_display(config))

        roi = config.get("roi")
        alphabet = str(config.get("alphabet", DEFAULT_ALPHABET))
        fixed_length = int(config.get("fixed_length", 0) or 0)

        if not roi:
            st.error("Primer has de definir i desar la zona de lectura.")
            st.stop()

        if fixed_length <= 0:
            st.error("La longitud fixa del camp no és vàlida.")
            st.stop()

        upload_dir = pdir / "uploads"
        docs = sorted([p for p in upload_dir.iterdir() if p.is_file()]) if upload_dir.exists() else []

        if not docs:
            st.warning("Primer puja documents d'exemple.")
            st.stop()

        samples_dir = pdir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        labels_csv = pdir / "labels.csv"

        # ========================================================
        # Estat dataset
        # ========================================================
        st.markdown("### 1) Estat de les mostres")

        counts = {}
        for ch in alphabet:
            cdir = samples_dir / ch
            counts[ch] = len(list(cdir.glob("*.png"))) if cdir.exists() else 0

        rows = []
        for ch in alphabet:
            n = counts.get(ch, 0)
            rows.append({
                "classe": ch,
                "mostres": n,
                "mínim": MIN_EXAMPLES_PER_CLASS,
                "recomanat": RECOMMENDED_EXAMPLES_PER_CLASS,
                "estat": "mínim assolit" if n >= MIN_EXAMPLES_PER_CLASS else "pendent",
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        total_samples = sum(counts.values())
        st.metric("Mostres totals", total_samples)

        st.markdown("### Esborrar totes les mostres")
        st.warning("Aquesta acció eliminarà TOTES les mostres etiquetades i el fitxer `labels.csv` per a aquest projecte. Aquesta acció és irreversible.")
        if st.button("🗑️ Esborrar TOTES les mostres", type="secondary", use_container_width=True):
            delete_all_samples(samples_dir, labels_csv)
            st.success("Totes les mostres i labels.csv eliminats.")
            st.rerun()

        st.markdown("---")
        st.markdown("### 2) Etiquetar caràcters")

        doc = st.selectbox("Document a etiquetar", [p.name for p in docs])
        path = next(p for p in docs if p.name == doc)

        img = load_first_page_image(path, dpi=150)
        crop_raw = crop_relative(img, roi)

        c_cfg1, c_cfg2, c_cfg3, c_cfg4 = st.columns(4)

        with c_cfg1:
            use_auto_trim = st.checkbox("Auto-trim ROI", value=True)
        with c_cfg2:
            trim_threshold = st.slider("Threshold tinta", 180, 255, 245, 1)
        with c_cfg3:
            trim_pad = st.slider("Padding trim px", 0, 30, 4, 1)
        with c_cfg4:
            zoom = st.slider("Zoom canvas", 3, 16, 8, 1)

        if use_auto_trim:
            crop = trim_to_ink_bbox(crop_raw, threshold=trim_threshold, pad_px=trim_pad)
        else:
            crop = crop_raw.convert("RGB")

        cw, ch = crop.size

        truth_raw = st.text_input(
            f"Valor real complet ({fixed_length} caràcters)",
            key=f"truth_canvas_{pdir.name}_{path.name}",
            placeholder="7000177418",
        )

        truth = "".join([c for c in truth_raw.strip().upper() if c in alphabet])

        if truth_raw and truth != truth_raw.strip().upper():
            st.warning(f"S'han eliminat caràcters fora de l'alfabet. Valor net: {truth}")

        valid_truth = len(truth) == fixed_length

        if truth and not valid_truth:
            st.error(f"Longitud incorrecta: {len(truth)}. Aquest projecte espera {fixed_length}.")
        elif valid_truth:
            st.success(f"Valor vàlid: {truth}")

        # Estat posició activa
        active_key = f"active_char_idx_canvas_{pdir.name}_{path.name}"
        if active_key not in st.session_state:
            st.session_state[active_key] = 0

        active_idx = int(st.session_state[active_key])
        active_idx = max(0, min(fixed_length - 1, active_idx))
        expected_label = truth[active_idx] if valid_truth else ""

        c_left, c_right = st.columns([1.35, 1.0], gap="large")

        with c_left:
            st.markdown("#### Zona original")
            st.image(crop_raw, caption=f"Zona original · {crop_raw.size[0]} x {crop_raw.size[1]} px", use_container_width=False)

            st.markdown("#### Canvas ampliat")
            st.caption("Dibuixa un rectangle al voltant del caràcter actiu. Si surt malament, neteja la selecció.")

            canvas_img = resize_for_zoom(crop, zoom=zoom)
            canvas_w, canvas_h = canvas_img.size

            canvas_rev_key = f"canvas_rev_{pdir.name}_{path.name}_{active_idx}"
            if canvas_rev_key not in st.session_state:
                st.session_state[canvas_rev_key] = 0

            canvas_result = st_canvas(
                fill_color="rgba(255, 0, 0, 0.15)",
                stroke_width=2,
                stroke_color="#ff0000",
                background_image=canvas_img,
                update_streamlit=True,
                height=canvas_h,
                width=canvas_w,
                drawing_mode="rect",
                key=f"canvas_{pdir.name}_{path.name}_{active_idx}_{st.session_state[canvas_rev_key]}",
            )

        with c_right:
            st.markdown("#### Caràcter actiu")

            pos = st.number_input(
                "Posició",
                min_value=1,
                max_value=fixed_length,
                value=active_idx + 1,
                step=1,
            )

            new_idx = int(pos) - 1
            if new_idx != active_idx:
                st.session_state[active_key] = new_idx
                st.rerun()

            if valid_truth:
                st.info(f"Posició {active_idx + 1}/{fixed_length} → etiqueta: `{expected_label}`")
            else:
                st.warning("Escriu primer el valor real complet per saber l'etiqueta del caràcter.")

            # Llegir rectangle del canvas
            box = None
            if canvas_result.json_data and canvas_result.json_data.get("objects"):
                objs = canvas_result.json_data["objects"]
                # agafem l'últim rectangle dibuixat
                obj = objs[-1]
                left = float(obj.get("left", 0))
                top = float(obj.get("top", 0))
                width = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
                height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))

                # Convertim canvas pixels -> crop original pixels
                x0 = int(round(left / zoom))
                y0 = int(round(top / zoom))
                x1 = int(round((left + width) / zoom))
                y1 = int(round((top + height) / zoom))

                box = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}

            if box:
                st.markdown("##### Previsualització del retall")
                char_crop = crop_box_pixels(crop, box)
                char_zoom = resize_for_zoom(char_crop, zoom=max(10, zoom))
                st.image(char_zoom, caption=f"Retall pos {active_idx+1} · etiqueta `{expected_label or '?'}`", use_container_width=False)

                ink = slot_ink_ratio(char_crop, threshold=trim_threshold)
                st.caption(f"box={box} · size={char_crop.size[0]}x{char_crop.size[1]} · ink={ink*100:.2f}%")

                if ink < 0.005:
                    st.error("Aquest retall sembla buit. Dibuixa millor el rectangle.")
                elif char_crop.size[0] < 3 or char_crop.size[1] < 8:
                    st.warning("Retall molt petit. Potser cal redibuixar.")
                else:
                    st.success("Retall usable si visualment només conté aquest caràcter.")
            else:
                st.warning("Dibuixa un rectangle al canvas per obtenir el retall.")

            nav1, nav2, nav3 = st.columns(3)

            if nav1.button("⬅️ Anterior", use_container_width=True, disabled=active_idx <= 0):
                st.session_state[active_key] = max(0, active_idx - 1)
                st.rerun()

            if nav2.button("➡️ Següent", use_container_width=True, disabled=active_idx >= fixed_length - 1):
                st.session_state[active_key] = min(fixed_length - 1, active_idx + 1)
                st.rerun()

            if nav3.button("🧽 Netejar selecció", use_container_width=True):
                st.session_state[canvas_rev_key] += 1
                st.rerun()

            can_save = bool(valid_truth and expected_label and box)

            if st.button("💾 Guardar caràcter actiu", type="primary", disabled=not can_save, use_container_width=True):
                char_crop = crop_box_pixels(crop, box)
                ink = slot_ink_ratio(char_crop, threshold=trim_threshold)

                if ink < 0.005:
                    st.error("No s'ha desat: retall buit.")
                else:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    class_dir = samples_dir / expected_label
                    class_dir.mkdir(parents=True, exist_ok=True)

                    safe_stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", path.stem)[:80]
                    out_name = f"{safe_stem}_{ts}_pos{active_idx+1:02d}_{expected_label}.png"
                    out_path = class_dir / out_name

                    char_crop.save(out_path)

                    row = {
                        "timestamp": ts,
                        "project_id": config.get("project_id"),
                        "source_doc": path.name,
                        "truth": truth,
                        "pos": active_idx + 1,
                        "label": expected_label,
                        "image_path": str(out_path),
                        "mode": "canvas_manual",
                        "ink_ratio": ink,
                        "box_x0": box["x0"],
                        "box_y0": box["y0"],
                        "box_x1": box["x1"],
                        "box_y1": box["y1"],
                        "roi_x0": roi.get("x0"),
                        "roi_y0": roi.get("y0"),
                        "roi_x1": roi.get("x1"),
                        "roi_y1": roi.get("y1"),
                        "auto_trim": use_auto_trim,
                        "trim_threshold": trim_threshold,
                        "trim_pad": trim_pad,
                        "zoom": zoom,
                    }

                    write_header = not labels_csv.exists()
                    with labels_csv.open("a", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                        if write_header:
                            writer.writeheader()
                        writer.writerow(row)

                    config["status"] = "samples_labeling_canvas"
                    save_project_config(pdir, config)

                    st.success(f"Guardat pos {active_idx+1}: `{expected_label}`")

                    # auto-next i canvas net
                    if active_idx < fixed_length - 1:
                        st.session_state[active_key] = active_idx + 1
                    st.session_state[canvas_rev_key] += 1
                    st.rerun()

        st.markdown("---")
        st.markdown("### 3) Mostres guardades")

        preview_cols = st.columns(min(len(alphabet), 10))
        for idx, ch in enumerate(alphabet):
            with preview_cols[idx % min(len(alphabet), 10)]:
                cdir = samples_dir / ch
                imgs = sorted(cdir.glob("*.png"))[-4:] if cdir.exists() else []
                st.markdown(f"**{ch}** · {len(list(cdir.glob('*.png'))) if cdir.exists() else 0}")
                for im in imgs:
                    st.image(str(im), use_container_width=True)


elif page == "05 · Training":
    st.subheader("Entrenament del model")
    st.caption("Entrena el classificador amb les mostres etiquetades del projecte.")

    pdir, config = select_project()

    if pdir:
        samples_dir = pdir / "samples"
        alphabet = str(config.get("alphabet", DEFAULT_ALPHABET))
        counts = collect_sample_counts(samples_dir, alphabet)

        st.markdown("### Estat de les mostres")

        rows = []
        for ch in alphabet:
            n = counts.get(ch, 0)
            rows.append({
                "classe": ch,
                "mostres": n,
                "mínim recomanat": MIN_EXAMPLES_PER_CLASS,
                "estat": "✅ suficient" if n >= MIN_EXAMPLES_PER_CLASS else "pendent de mostres",
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        total_samples = sum(counts.values())
        st.metric("Mostres totals", total_samples)

        if is_locked():
            st.error("Ara mateix hi ha un entrenament en curs.")
            st.code(read_lock())
        else:
            st.success("Recursos disponibles.")

        st.markdown("### Paràmetres d'entrenament")

        c1, c2, c3 = st.columns(3)
        with c1:
            epochs = st.slider("Epochs", 1, 100, 20, 1)
        with c2:
            batch_size = st.selectbox("Mida del lot", [4, 8, 16, 32], index=1)
        with c3:
            lr = st.selectbox(
                "Taxa d'aprenentatge",
                [1e-2, 3e-3, 1e-3, 3e-4],
                index=2,
                format_func=lambda x: str(x)
            )

        allow_incomplete_training = st.checkbox("Permetre entrenar encara que faltin mostres per classe", value=True)

        missing = [ch for ch, n in counts.items() if n < MIN_EXAMPLES_PER_CLASS]

        if missing and not allow_incomplete_training:
            st.error(f"Falten mostres per: {', '.join(missing)}")
        elif total_samples < 2:
            st.error("Necessites almenys 2 retalls guardats.")
        else:
            st.warning("Amb poques mostres, la precisió pot ser baixa. Revisa manualment els resultats abans d'exportar.")

            if st.button("🚀 Entrenar model ara", type="primary", use_container_width=True):
                try:
                    with training_lock(owner=str(pdir.name)):
                        with st.spinner("Entrenant model..."):
                            metrics = train_char_cnn_for_project(
                                pdir=pdir,
                                config=config,
                                epochs=int(epochs),
                                batch_size=int(batch_size),
                                lr=float(lr),
                            )

                    config["status"] = "trained"
                    save_project_config(pdir, config)

                    st.success("Entrenament completat.")
                    st.json({
                        "device": metrics.get("device"),
                        "cuda": metrics.get("cuda"),
                        "gpu": metrics.get("gpu"),
                        "num_samples": metrics.get("num_samples"),
                        "model_path": metrics.get("model_path"),
                    })

                    hist = pd.DataFrame(metrics["history"])
                    st.line_chart(hist.set_index("epoch")[["train_loss", "val_loss"]])
                    st.line_chart(hist.set_index("epoch")[["train_acc", "val_acc"]])

                except Exception as e:
                    st.error(f"Error entrenant el model: {e}")

        metrics_path = pdir / "reports" / "metrics_latest.json"
        if metrics_path.exists():
            st.markdown("### Últimes mètriques")
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                st.json({
                    "timestamp": metrics.get("timestamp"),
                    "device": metrics.get("device"),
                    "cuda": metrics.get("cuda"),
                    "gpu": metrics.get("gpu"),
                    "num_samples": metrics.get("num_samples"),
                    "model_path": metrics.get("model_path"),
                })

                hist = pd.DataFrame(metrics.get("history", []))
                if not hist.empty:
                    st.dataframe(hist.tail(10), use_container_width=True, hide_index=True)

            except Exception as e:
                st.warning(f"No puc llegir mètriques: {e}")


elif page == "06 · Test skill":
    st.subheader("Provar model")
    st.caption("Carrega el model entrenat i comprova prediccions sobre mostres guardades o una imatge pujada.")

    pdir, config = select_project()

    if pdir:
        model_path = pdir / "models" / "model_latest.pt"

        if not model_path.exists():
            st.error("No hi ha model entrenat. Ves a Entrenament.")
            st.stop()

        try:
            model, alphabet, device, ckpt = load_trained_model_for_project(pdir)
            st.success(f"Model carregat: {model_path}")
            st.caption(f"Entorn: {device} · alfabet: {alphabet}")
        except Exception as e:
            st.error(f"No puc carregar model: {e}")
            st.stop()

        samples_dir = pdir / "samples"

        st.markdown("### 1) Prova amb una mostra guardada")

        sample_files = []
        for ch in alphabet:
            cdir = samples_dir / ch
            if cdir.exists():
                for p in sorted(cdir.glob("*.png")):
                    sample_files.append(p)

        if sample_files:
            sample_label = st.selectbox(
                "Mostra guardada",
                [str(p.relative_to(samples_dir)) for p in sample_files]
            )
            sample_path = samples_dir / sample_label

            img = Image.open(sample_path).convert("RGB")
            pred = predict_char_image(model, alphabet, device, img)

            c1, c2 = st.columns([1, 1])
            with c1:
                st.image(img, caption=f"Mostra: {sample_label}", use_container_width=False)
            with c2:
                st.metric("Predicció", pred["pred"])
                st.metric("Confiança", f"{pred['confidence']*100:.1f}%")
                st.dataframe(pd.DataFrame(pred["top"]), use_container_width=True, hide_index=True)
        else:
            st.warning("No hi ha mostres guardades.")

        st.markdown("---")
        st.markdown("### 2) Prova amb imatge pujada")

        uploaded = st.file_uploader("Puja un retall de caràcter PNG/JPG", type=["png", "jpg", "jpeg"])

        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            pred = predict_char_image(model, alphabet, device, img)

            c1, c2 = st.columns([1, 1])
            with c1:
                st.image(img, caption="Retall pujat", use_container_width=False)
            with c2:
                st.metric("Predicció", pred["pred"])
                st.metric("Confiança", f"{pred['confidence']*100:.1f}%")
                st.dataframe(pd.DataFrame(pred["top"]), use_container_width=True, hide_index=True)


elif page == "07 · Run batch":
    st.subheader("Processar documents")
    st.caption("Puja documents nous i obtén els camps extrets amb indicadors de confiança.")

    pdir, config = select_project()

    if pdir:
        model_path = pdir / "models" / "model_latest.pt"

        if not model_path.exists():
            st.error("No hi ha model entrenat. Ves primer a Entrenament.")
            st.stop()

        try:
            model, alphabet, device, ckpt = load_trained_model_for_project(pdir)
            st.success(f"Model carregat: {model_path}")
            st.caption(f"Entorn: {device} · alfabet: {alphabet}")
        except Exception as e:
            st.error(f"No puc carregar el model: {e}")
            st.stop()

        fixed_length = int(config.get("fixed_length", 0) or 0)

        try:
            box_template = build_box_template_from_labels(pdir, fixed_length)
        except Exception as e:
            st.error(f"No puc construir la plantilla de lectura: {e}")
            st.stop()

        trim_defaults = infer_default_trim_from_labels(pdir)

        st.markdown("### 1) Plantilla de lectura")
        st.dataframe(pd.DataFrame(box_template), use_container_width=True, hide_index=True)

        st.markdown("### 2) Configuració de confiança")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            use_auto_trim = st.checkbox("Retall automàtic", value=trim_defaults.get("auto_trim", True))
        with c2:
            trim_threshold = st.slider("Llindar de tinta", 180, 255, int(trim_defaults.get("trim_threshold", 245)), 1)
        with c3:
            trim_pad = st.slider("Marge del retall px", 0, 30, int(trim_defaults.get("trim_pad", 4)), 1)
        with c4:
            min_conf_threshold = st.slider("Llindar mínim de confiança", 0.0, 1.0, 0.70, 0.05)

        avg_conf_threshold = st.slider("Llindar mitjà de confiança", 0.0, 1.0, 0.85, 0.05)

        st.markdown("### 3) Documents a processar")
        uploaded = st.file_uploader(
            "Puja documents nous per processar",
            type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
        )

        if uploaded:
            st.info(f"Documents pujats: {len(uploaded)}")

            if st.button("▶️ Processar documents", type="primary", use_container_width=True):
                try:
                    run_dir = save_uploaded_batch_files(pdir, uploaded)

                    results = []
                    detail_store = {}

                    progress = st.progress(0.0, text="Processant documents...")

                    files = sorted([p for p in run_dir.iterdir() if p.is_file()])

                    for i, path in enumerate(files, start=1):
                        try:
                            pred = predict_document_code_from_path(
                                path=path,
                                config=config,
                                model=model,
                                alphabet=alphabet,
                                device=device,
                                box_template=box_template,
                                use_auto_trim=use_auto_trim,
                                trim_threshold=trim_threshold,
                                trim_pad=trim_pad,
                            )

                            status = "Validació automàtica" if (
                                pred["min_conf"] >= min_conf_threshold
                                and pred["avg_conf"] >= avg_conf_threshold
                            ) else "Revisió necessària"

                            row = {
                                "fitxer": pred["file"],
                                "codi": pred["code"],
                                "conf_min": round(pred["min_conf"], 4),
                                "conf_mitjana": round(pred["avg_conf"], 4),
                                "estat": status,
                            }

                            results.append(row)
                            detail_store[pred["file"]] = pred

                        except Exception as e:
                            results.append({
                                "fitxer": path.name,
                                "codi": "",
                                "conf_min": 0.0,
                                "conf_mitjana": 0.0,
                                "estat": "Error",
                                "error": str(e),
                            })

                        progress.progress(i / max(1, len(files)), text=f"Processat {i}/{len(files)}")

                    st.session_state["run_batch_results"] = results
                    st.session_state["run_batch_details"] = detail_store
                    st.session_state["run_batch_dir"] = str(run_dir)

                    st.success("Documents processats.")

                except Exception as e:
                    st.error(f"Error processant documents: {e}")

        results = st.session_state.get("run_batch_results", [])
        details = st.session_state.get("run_batch_details", {})

        if results:
            st.markdown("---")
            st.markdown("### 4) Resultats d'extracció")

            df_res = pd.DataFrame(results)
            st.dataframe(df_res, use_container_width=True, hide_index=True)

            csv_bytes = df_res.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                "⬇️ Descarregar resultats CSV",
                data=csv_bytes,
                file_name="evo_data_capture_results.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.markdown("### 5) Detall visual")

            ok_files = [r["fitxer"] for r in results if r.get("fitxer") in details]

            if ok_files:
                selected_file = st.selectbox("Fitxer per inspeccionar", ok_files)
                pred = details[selected_file]

                st.markdown(f"#### `{selected_file}` → `{pred['code']}`")
                st.caption(f"confiança mínima={pred['min_conf']:.3f} · confiança mitjana={pred['avg_conf']:.3f}")

                c_left, c_right = st.columns([1.0, 1.2], gap="large")

                with c_left:
                    st.image(pred["crop"], caption="Zona processada", use_container_width=False)

                with c_right:
                    rows = []
                    for d in pred["pos_details"]:
                        rows.append({
                            "pos": d["pos"],
                            "pred": d["pred"],
                            "confidence": round(d["confidence"], 4),
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                st.markdown("#### Retalls per posició")
                cols = st.columns(min(len(pred["char_crops"]), 10))
                for i, ch_img in enumerate(pred["char_crops"]):
                    detail = pred["pos_details"][i]
                    with cols[i % min(len(pred["char_crops"]), 10)]:
                        st.image(ch_img, caption=f"{detail['pos']} · {detail['pred']} · {detail['confidence']*100:.0f}%", use_container_width=True)

                # ----------------------------------------------------------
                # 6) Revisió manual per a documents de baixa confiança
                # ----------------------------------------------------------
                needs_review = (
                    pred["min_conf"] < min_conf_threshold
                    or pred["avg_conf"] < avg_conf_threshold
                )

                if needs_review:
                    st.markdown("---")
                    st.markdown("### 6) Revisió manual")
                    st.warning(
                        "Aquest document té baixa confiança i requereix revisió. "
                        "Corregeix el valor extret si cal. La correcció es guardarà com a nova mostra d'entrenament."
                    )

                    corrected_code = st.text_input(
                        f"Valor corregit ({fixed_length} caràcters)",
                        value=pred["code"],
                        key=f"corrected_{selected_file}",
                        help=f"Escriu el valor correcte. Ha de tenir {fixed_length} caràcters de l'alfabet ({alphabet}).",
                    )

                    clean_corrected = "".join(
                        [c for c in corrected_code.strip().upper() if c in alphabet]
                    )

                    if corrected_code.strip().upper() != clean_corrected:
                        st.info(f"Valor netejat: {clean_corrected}")

                    valid_correction = len(clean_corrected) == fixed_length

                    if not valid_correction and corrected_code:
                        st.error(
                            f"Longitud incorrecta: {len(clean_corrected)}. Aquest projecte espera {fixed_length} caràcters."
                        )
                    elif valid_correction and clean_corrected != pred["code"]:
                        st.success(f"Correcció vàlida: {clean_corrected}")
                    elif valid_correction and clean_corrected == pred["code"]:
                        st.info("El valor coincideix amb la predicció. Es guardarà com a confirmació.")

                    if st.button(
                        "💾 Guardar correcció com a mostra",
                        type="primary",
                        disabled=not valid_correction,
                        use_container_width=True,
                    ):
                        try:
                            result = save_operator_review_corrections(
                                pdir=pdir,
                                config=config,
                                pred=pred,
                                corrected_code=clean_corrected,
                                use_auto_trim=use_auto_trim,
                                trim_threshold=trim_threshold,
                                trim_pad=trim_pad,
                            )

                            # Actualitzar l'estat del resultat a la sessió
                            for row in st.session_state.get("run_batch_results", []):
                                if row.get("fitxer") == selected_file:
                                    row["estat"] = "Revisió completada"
                                    row["codi"] = clean_corrected
                                    break

                            st.success(
                                f"Correcció guardada: {result['rows_written']} mostres afegides. "
                                f"Codi: {result['corrected_code']}"
                            )
                            st.rerun()

                        except Exception as e:
                            st.error(f"Error guardant la correcció: {e}")
                else:
                    st.markdown("---")
                    st.info("Aquest document ha superat els llindars de confiança. No requereix revisió manual.")
