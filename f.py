# =====================================================
# 0. WINDOWS + HUGGINGFACE HARD FIX (MUST BE FIRST)
# =====================================================
import os
os.environ["HF_HOME"] = "C:/hf"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_MAX_CONCURRENT_DOWNLOADS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

# =====================================================
# 1. IMPORTS & SETUP
# =====================================================
import torch, random, re, numpy as np, pandas as pd, csv
from tqdm import tqdm
from torch.utils.data import DataLoader
from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder,
    InputExample,
    util,
    losses
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

# =====================================================
# 2. LOAD INPUT DATA (NO HEADER)
# =====================================================
df = pd.read_csv(
    "DataInput0.csv",
    sep=";",
    header=None,
    engine="python",
    quoting=csv.QUOTE_NONE,
    dtype=str
).iloc[:, :3]

df.columns = ["Artikelnummer", "Title", "Desc"]
df = df.fillna("")

# =====================================================
# 3. LOAD ETIM CLASS FILE (UTF-16, NO HEADER)
# =====================================================
dfa = pd.read_csv(
    "ETIMARTCLASS0.csv",
    sep="\t",
    header=None,
    engine="python",
    encoding="utf-16",
    quoting=csv.QUOTE_NONE,
    dtype=str
).iloc[:, :5]

dfa.columns = [
    "CodedName",
    "ARTGROUPID",
    "PreferredName",
    "Version",
    "VersionDate"
]

dfa["Definition"] = ""

# =====================================================
# 4. LOAD TRAINING LABELS (NO HEADER)
# =====================================================
dfdd = pd.read_csv(
    "Training0.csv",
    sep=";",
    header=None,
    dtype=str
).iloc[:, :2]

dfdd.columns = ["Artikelnummer", "CodedName"]

# =====================================================
# 5. TEXT CLEANING + NUMERIC FEATURES
# =====================================================
def clean(x):
    x = str(x)
    x = (
        x.replace("ä", "ae")
         .replace("ö", "oe")
         .replace("ü", "ue")
         .replace("ß", "ss")
    )
    return re.sub(r"\s+", " ", x.lower()).strip()

def extract_nums(x):
    return " ".join(re.findall(
        r"\b\d+[.,]?\d*\b|\bmm|cm|m|a|v|kw|hz|ip\d+\b", x.lower()
    ))

df["text"] = (
    "titel: " + df["Title"] +
    " beschreibung: " + df["Desc"]
).apply(clean)

df["text"] += " technik: " + df["text"].apply(extract_nums)

dfa["ct"] = (
    "klasse: " + dfa["PreferredName"] +
    " definition: " + dfa["Definition"] +
    " technik: " + dfa["PreferredName"] + " " +
    dfa["PreferredName"].apply(extract_nums)
).apply(clean)

# =====================================================
# 6. BUILD TRAINING SET
# =====================================================
train_df = (
    df.merge(dfdd, on="Artikelnummer", how="inner")
      .merge(dfa, on="CodedName", how="inner")
)

# 🔥 REMOVE ULTRA-RARE CLASSES (<2 samples)
freq = train_df["CodedName"].value_counts()
valid_codes = freq[freq >= 2].index
train_df = train_df[train_df["CodedName"].isin(valid_codes)]

print("Training samples:", len(train_df))

# =====================================================
# 7. TRAIN BI-ENCODER (RETRIEVAL)
# =====================================================
bi_train = [
    InputExample(texts=[r["text"], r["ct"]])
    for _, r in train_df.iterrows()
]

bi_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cuda"
)

bi_loader = DataLoader(bi_train, shuffle=True, batch_size=16)
bi_loss = losses.MultipleNegativesRankingLoss(bi_model)

bi_model.fit(
    train_objectives=[(bi_loader, bi_loss)],
    epochs=4,
    use_amp=True,
    show_progress_bar=True
)

# Precompute class embeddings
class_embeddings = bi_model.encode(
    dfa["ct"].tolist(),
    batch_size=128,
    convert_to_tensor=True
)

# =====================================================
# 8. TRAIN CROSS-ENCODER (HARD NEGATIVES)
# =====================================================
ce_pairs = []

for _, r in tqdm(train_df.iterrows(), total=len(train_df), desc="Hard negatives"):

    # Positive
    ce_pairs.append(InputExample(
        texts=[r["text"], r["ct"]],
        label=1.0
    ))

    # Same-group hard negatives
    same_group = dfa[
        (dfa["ARTGROUPID"] == r["ARTGROUPID"]) &
        (dfa["CodedName"] != r["CodedName"])
    ]

    for _, n in same_group.sample(min(2, len(same_group))).iterrows():
        ce_pairs.append(InputExample(
            texts=[r["text"], n["ct"]],
            label=0.0
        ))

    # Bi-Encoder retrieval negatives
    q_emb = bi_model.encode(r["text"], convert_to_tensor=True)
    scores = util.cos_sim(q_emb, class_embeddings)[0]
    hard_idx = torch.topk(scores, k=20).indices.tolist()

    for i in hard_idx:
        if dfa.iloc[i]["CodedName"] != r["CodedName"]:
            ce_pairs.append(InputExample(
                texts=[r["text"], dfa.iloc[i]["ct"]],
                label=0.0
            ))

ce_loader = DataLoader(ce_pairs, shuffle=True, batch_size=16)

ce_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cuda"
)

# 🔥 MORE EPOCHS
ce_model.fit(ce_loader, epochs=5, show_progress_bar=True)

# =====================================================
# 9. INFERENCE (TOP-80 → RERANK → ONE CODE)
# =====================================================
final_codes = []

for txt in tqdm(df["text"], desc="Classifying"):

    q_emb = bi_model.encode(txt, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, class_embeddings)[0]

    top_idx = torch.topk(scores, k=80).indices.tolist()
    candidates = dfa.iloc[top_idx]

    ce_scores = ce_model.predict(
        [[txt, c] for c in candidates["ct"].tolist()]
    )

    final_codes.append(
        candidates.iloc[int(np.argmax(ce_scores))]["CodedName"]
    )

# =====================================================
# 10. SAVE OUTPUT (ONE CODE PER ARTICLE)
# =====================================================
pd.DataFrame({
    "Artikelnummer": df["Artikelnummer"],
    "Predicted_CodedName": final_codes
}).to_csv("FINAL_OUTPUT_ETIM.csv", index=False)

print("DONE ✔")
