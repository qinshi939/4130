import os
import json
import csv
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report, average_precision_score, f1_score
from enum import Enum
from tqdm import tqdm
import pandas as pd
import sys
import datetime
os.environ['PYTHONUNBUFFERED'] = '1'
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

print("="*70, flush=True)
print("程序启动", flush=True)
print(f"时间: {pd.Timestamp.now()}", flush=True)
print("="*70, flush=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 服务器数据根目录
DATA_DIR = "/home/qinshan/work0124/data413"
CSV_PATH = "/home/qinshan/work0124/methylation0405new1.csv"

# 缓存：多 seed 复用
_sample_keys_cache = {}
_sample_emb_matrix_cache = {}

# 创建输出目录：data/程序名+启动时间
_script_name = os.path.splitext(os.path.basename(__file__))[0]
_start_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", f"{_script_name}_{_start_time}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"输出目录: {OUTPUT_DIR}", flush=True)

# 与 precompute 分片/全量一致：采样与多种子重复实验用。None = 使用全部数据
SAMPLE_SIZE = None
RANDOM_SEEDS = [42, 123, 456, 789, 1024]
BATCH_SIZE = 32
EPOCHS = 300
LR = 1e-4
NUM_WORKERS = 0 if os.name == "nt" else min(8, (os.cpu_count() or 4))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 早停与学习率调度
PATIENCE = 15
MIN_DELTA = 1e-5
SCHEDULER_PATIENCE = 5
LR_FACTOR = 0.5
LR_MIN = 1e-6

# ================== EarlyStopping（监控验证集 Loss） ==================
class EarlyStopping:
    """验证集 Loss 连续 patience 轮无改善则返回应停止。"""
    def __init__(self, patience, min_delta=0.0, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value = None
        self.no_improve_count = 0

    def step(self, value):
        if self.best_value is None:
            self.best_value = value
            return False
        if self.mode == "min":
            improved = value < (self.best_value - self.min_delta)
        else:
            improved = value > (self.best_value + self.min_delta)
        if improved:
            self.best_value = value
            self.no_improve_count = 0
            return False
        self.no_improve_count += 1
        return self.no_improve_count >= self.patience

# ================== 验证策略枚举 ==================
class ValidationStrategy(Enum):
    CROSS_GENE = "cross_gene"
    CROSS_DISEASE = "cross_disease"

# ================== 工具函数 ==================
def normalize_chr(chrom):
    s = str(chrom).strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    if s.replace(".", "").isdigit():
        return int(float(s))
    su = s.upper()
    if su == "X":
        return 23
    if su == "Y":
        return 24
    if su in ("M", "MT"):
        return 25
    return -1

def load_trait_embeddings():
    texts_path = os.path.join(DATA_DIR, "trait_unique_texts.npy")
    embs_path = os.path.join(DATA_DIR, "trait_unique_embeddings.npy")
    if not os.path.exists(texts_path) or not os.path.exists(embs_path):
        raise FileNotFoundError(f"trait embeddings not found: {texts_path} / {embs_path}")
    texts = np.load(texts_path, allow_pickle=True)
    embs = np.load(embs_path)
    print(f" trait embeddings: {len(texts):,} 条, 维度 {embs.shape[1]}", flush=True)
    return {str(texts[i]): embs[i] for i in range(len(texts))}

def load_tissue_embeddings():
    texts_path = os.path.join(DATA_DIR, "tissue_unique_texts.npy")
    embs_path = os.path.join(DATA_DIR, "tissue_unique_embeddings.npy")
    if not os.path.exists(texts_path) or not os.path.exists(embs_path):
        raise FileNotFoundError(f"tissue embeddings not found: {texts_path} / {embs_path}")
    texts = np.load(texts_path, allow_pickle=True)
    embs = np.load(embs_path)
    print(f" tissue embeddings: {len(texts):,} 条, 维度 {embs.shape[1]}", flush=True)
    return {str(texts[i]): embs[i] for i in range(len(texts))}


def load_sample_embeddings_into_matrix():
    """
    从 data413/matrix.npy + data413/keys.npy 加载 sample embedding。
    结果按路径缓存，多 seed 只加载一次。返回 (emb_matrix, key2idx)。
    """
    import time
    matrix_path = os.path.join(DATA_DIR, "matrix.npy")
    keys_path = os.path.join(DATA_DIR, "keys.npy")

    if matrix_path in _sample_emb_matrix_cache:
        emb_matrix, key2idx = _sample_emb_matrix_cache[matrix_path]
        print(f"[Step 3] 复用已缓存的 sample 矩阵: {emb_matrix.shape[0]:,} keys", flush=True)
        return emb_matrix, key2idx

    if not (os.path.exists(matrix_path) and os.path.exists(keys_path)):
        raise FileNotFoundError(f"sample embeddings not found: {matrix_path} / {keys_path}")

    print(f"[Step 3] 从 npy 加载 sample 矩阵（仅此一次）...", flush=True)
    t0 = time.time()
    emb_matrix = np.load(matrix_path)
    keys_arr = np.load(keys_path, allow_pickle=True)
    key2idx = {keys_arr[i]: i for i in range(len(keys_arr))}
    elapsed = time.time() - t0
    print(f" 矩阵形状 {emb_matrix.shape}，耗时 {elapsed:.1f}s，内存约 {emb_matrix.nbytes / 2**20:.0f} MB", flush=True)
    _sample_emb_matrix_cache[matrix_path] = (emb_matrix, key2idx)
    return emb_matrix, key2idx

# ================== 数据划分（无泄露） ==================
def load_and_prepare_df(seed=None, strategy=None):
    """
    加载和准备数据

    Args:
        seed: 随机种子，用于数据采样。如果为None则使用 RANDOM_SEEDS[0]
        strategy: 验证策略，如果为None则加载所有列
    """
    if seed is None:
        seed = RANDOM_SEEDS[0]

    # 统一dropna条件：始终加载Gene列并在dropna中包含它（与precompute.py保持一致）
    df = pd.read_csv(
        CSV_PATH,
        usecols=["Chr", "Pos", "Trait", "Tissue", "Beta", "source", "Gene",
                 "male_percentage", "mean_age"],
        low_memory=False
    )

    # 处理Gene列：如果有多个分号，取第一个（与precompute.py保持一致）
    df["Gene"] = df["Gene"].astype(str).str.strip()
    df["Gene"] = df["Gene"].apply(lambda x: x.split(";")[0].strip() if pd.notna(x) and ";" in str(x) else x)

    # 统一dropna条件：包含 Gene / male_percentage / mean_age 列
    df = df.dropna(subset=["Trait", "Tissue", "Chr", "Pos", "Beta", "source", "Gene",
                           "male_percentage", "mean_age"])
    df["Chr"] = df["Chr"].apply(normalize_chr)
    df["Pos"] = df["Pos"].astype(int)
    # 注意：embed_trait_tissue_sapbert_data413.py 明确"no strip (preserve exact CSV text)"，
    # 所以训练侧也必须保留 CSV 原样，否则 embedding key 查不到。
    df["Trait"] = df["Trait"].astype(str)
    df["Tissue"] = df["Tissue"].astype(str)
    # embedding 脚本的 unique_nonempty 排除了空字符串；这里对齐过滤掉空串行
    n_before_empty = len(df)
    df = df[(df["Trait"] != "") & (df["Tissue"] != "")].reset_index(drop=True)
    if len(df) < n_before_empty:
        print(f" 过滤 Trait/Tissue 空字符串行: {n_before_empty:,} -> {len(df):,} 行", flush=True)
    # FiLM 条件输入（简单归一化）
    df["male_percentage"] = df["male_percentage"].astype(np.float32)          # 已在 [0,1]
    df["mean_age"] = (df["mean_age"].astype(np.float32) / 100.0).astype(np.float32)  # → [0, ~0.84]

    # 只保留 sample 中存在的样本（key set 来自 data413/keys.npy，按路径缓存）
    keys_npy_path = os.path.join(DATA_DIR, "keys.npy")
    if keys_npy_path not in _sample_keys_cache:
        _sample_keys_cache[keys_npy_path] = set(np.load(keys_npy_path, allow_pickle=True))
    npz_keys = _sample_keys_cache[keys_npy_path]
    n_before = len(df)
    df["_key"] = [f"{c}_{p}_{round(b, 6):.6f}" for c, p, b in zip(df["Chr"], df["Pos"], df["Beta"])]
    df = df[df["_key"].isin(npz_keys)].drop(columns=["_key"]).reset_index(drop=True)
    print(f" 过滤 data413 中不存在的样本: {n_before:,} -> {len(df):,} 行", flush=True)

    if SAMPLE_SIZE is not None and len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=seed).reset_index(drop=True)

    return df

def split_cross_gene(df, seed=42):
    if "Gene" not in df.columns:
        raise ValueError("Cross-gene validation requires 'Gene' column in the data")

    # 分离有基因和无基因的行
    no_gene_mask = df["Gene"] == "-"
    df_with_gene = df[~no_gene_mask].copy()
    df_no_gene = df[no_gene_mask].copy()

    print(f"  有基因标签的行: {len(df_with_gene):,}")
    print(f"  无基因标签的行（全部加入训练集）: {len(df_no_gene):,}")

    # 仅对有基因的行按基因划分 6:2:2
    unique_genes = df_with_gene[["Gene"]].drop_duplicates().reset_index(drop=True)

    train_genes, test_genes = train_test_split(
        unique_genes, test_size=0.2, random_state=seed
    )
    train_genes, val_genes = train_test_split(
        train_genes, test_size=0.25, random_state=seed
    )

    train_df_gene = df_with_gene.merge(train_genes, on=["Gene"], how="inner")
    val_df = df_with_gene.merge(val_genes, on=["Gene"], how="inner")
    test_df = df_with_gene.merge(test_genes, on=["Gene"], how="inner")

    # 无基因的行全部并入训练集
    train_df = pd.concat([train_df_gene, df_no_gene], ignore_index=True)

    print(f"Cross-gene validation:")
    print(f"  Train genes: {len(train_genes)}, rows (with gene): {len(train_df_gene)}, "
          f"rows (no gene added): {len(df_no_gene)}, total train: {len(train_df)}")
    print(f"  Val genes: {len(val_genes)}, rows: {len(val_df)}")
    print(f"  Test genes: {len(test_genes)}, rows: {len(test_df)}")

    return train_df, val_df, test_df

def split_cross_disease(df, seed=42):
    """
    Cross-disease validation: 按疾病类型划分数据（6:2:2）
    在某些疾病的数据上训练，在其他疾病上测试
    """
    # 获取唯一疾病（Trait）
    unique_traits = df[["Trait"]].drop_duplicates().reset_index(drop=True)

    # 按6:2:2划分疾病
    train_traits, test_traits = train_test_split(
        unique_traits, test_size=0.2, random_state=seed
    )
    train_traits, val_traits = train_test_split(
        train_traits, test_size=0.25, random_state=seed
    )

    # 根据疾病划分数据
    train_df = df.merge(train_traits, on=["Trait"], how="inner")
    val_df = df.merge(val_traits, on=["Trait"], how="inner")
    test_df = df.merge(test_traits, on=["Trait"], how="inner")

    print(f"Cross-disease validation:")
    print(f"  Train traits: {len(train_traits)}, rows: {len(train_df)}")
    print(f"  Val traits: {len(val_traits)}, rows: {len(val_df)}")
    print(f"  Test traits: {len(test_traits)}, rows: {len(test_df)}")

    return train_df, val_df, test_df

# ================== Dataset（每个子集独立负样本） ==================
class FusionDataset(Dataset):
    # emb_matrix: (N, D) 连续矩阵，key2idx: key -> 行号；fork 后 worker 只读，COW 零拷贝
    def __init__(self, df, emb_matrix, key2idx, trait_embeddings,
                 tissue_embeddings, negative_ratio=2.0, seed=42):

        print(f" 构建 FusionDataset，数据量: {len(df):,} 行...", flush=True)
        import time
        start = time.time()

        # ===== 使用 numpy 数组而不是 dict records =====
        self.chr_arr = df["Chr"].apply(normalize_chr).values
        self.pos_arr = df["Pos"].astype(int).values
        self.beta_arr = df["Beta"].astype(float).values
        # 注意：Trait/Tissue 必须与 SapBERT embedding 生成脚本一致（不 strip），否则查不到 embedding
        self.trait_arr = df["Trait"].astype(str).values
        self.tissue_arr = df["Tissue"].astype(str).values
        self.male_arr = df["male_percentage"].astype(np.float32).values
        self.age_arr = df["mean_age"].astype(np.float32).values

        self._emb_matrix = emb_matrix
        self._key2idx = key2idx
        self.trait_embeddings = trait_embeddings
        self.tissue_embeddings = tissue_embeddings
        self.negative_ratio = negative_ratio

        self.unique_traits = np.unique(self.trait_arr)
        self.unique_tissues = np.unique(self.tissue_arr)

        # 负样本类型2 必须能找到一个"不同的 trait"；若只剩一个 trait 会退化成假负样本
        if len(self.unique_traits) < 2:
            raise ValueError(
                f"FusionDataset 需要至少 2 个不同的 trait 才能构造负样本类型2，"
                f"当前仅有 {len(self.unique_traits)} 个"
            )

        # ===== 预计算所有 sample keys（与 data413 一致：chrom_pos_原始Beta） =====
        print(" 预计算所有 sample keys (原始Beta)...", flush=True)
        self.sample_keys = []
        for i in tqdm(range(len(self.chr_arr)), desc="Precomputing keys", disable=len(self.chr_arr) < 10000):
            key = f"{self.chr_arr[i]}_{self.pos_arr[i]}_{round(float(self.beta_arr[i]), 6):.6f}"
            self.sample_keys.append(key)

        # ===== 向量化构建负样本索引 =====
        print(" 构建负样本索引...", flush=True)
        rng = np.random.default_rng(seed)
        n = len(self.chr_arr)

        # 构建位点索引字典
        loci_to_indices = {}
        for i in range(n):
            locus = (self.chr_arr[i], self.pos_arr[i])
            if locus not in loci_to_indices:
                loci_to_indices[locus] = []
            loci_to_indices[locus].append(i)

        # 所有唯一位点
        all_loci = list(loci_to_indices.keys())

        # ===== 负样本类型1：随机选择不同的CpG =====
        print(" 构建负样本类型1索引..", flush=True)
        self.neg_samples_type1 = np.zeros(n, dtype=np.int32)

        num_loci = len(all_loci)
        print(f"  唯一CpG位点数: {num_loci:,}", flush=True)

        # 为每个样本随机选一个不同CpG位点的样本
        for i in tqdm(range(n), desc="Sampling neg type1", disable=n < 100000):
            orig_locus = (self.chr_arr[i], self.pos_arr[i])

            # 随机选择，最多尝试20次找到不同位点
            for attempt in range(20):
                rand_locus = all_loci[rng.integers(0, num_loci)]

                if rand_locus != orig_locus:
                    candidates = loci_to_indices[rand_locus]
                    self.neg_samples_type1[i] = candidates[rng.integers(0, len(candidates))]
                    break
            else:
                # 20次都没找到（几乎不可能），随机选一个
                self.neg_samples_type1[i] = rng.integers(0, n)

        print(" 负样本类型1构建完成", flush=True)

        # ===== 负样本类型2：固定CpG，更换trait =====
        print(" 构建负样本类型2索引", flush=True)
        self.neg_samples_type2 = np.empty(n, dtype=object)

        num_unique_traits = len(self.unique_traits)
        print(f"  唯一trait数: {num_unique_traits:,}", flush=True)

        trait_to_different = {}  # 缓存：每个trait -> 所有不同的trait列表

        for i in tqdm(range(n), desc="Sampling neg type2", disable=n < 100000):
            orig_trait = self.trait_arr[i]

            if orig_trait not in trait_to_different:
                different_traits = self.unique_traits[self.unique_traits != orig_trait]
                trait_to_different[orig_trait] = different_traits
            else:
                different_traits = trait_to_different[orig_trait]

            # unique_traits >= 2 已在上方断言，different_traits 非空
            self.neg_samples_type2[i] = different_traits[rng.integers(0, len(different_traits))]

        print(" 负样本类型2构建完成", flush=True)

        print(f"Dataset构建完成，耗时 {time.time()-start:.1f}秒", flush=True)

    def __len__(self):
        return int(len(self.chr_arr) * (1 + self.negative_ratio))

    def __getitem__(self, idx):
        total = len(self.chr_arr)
        neg_type1_end = total + total

        if idx < total:
            # 正样本：cpg / 条件 / trait 全部来自 idx
            sample_idx = idx
            cond_idx = idx
            trait = self.trait_arr[idx]
            label = 1
        elif idx < neg_type1_end:
            # 负样本类型1：换 CpG。cpg/age/male/tissue 全部来自 B（neg1[pos_idx]），trait 保留 A
            pos_idx = (idx - total) % total
            sample_idx = int(self.neg_samples_type1[pos_idx])
            cond_idx = sample_idx
            trait = self.trait_arr[pos_idx]
            label = 0
        else:
            # 负样本类型2：换 trait。cpg/age/male/tissue 全部来自 A，trait 换成 B
            pos_idx = (idx - neg_type1_end) % total
            sample_idx = pos_idx
            cond_idx = pos_idx
            trait = self.neg_samples_type2[pos_idx]
            label = 0

        # 从预加载的连续矩阵按 key 只读取行（fork 共享，不写不触发 COW）
        sample_key = self.sample_keys[sample_idx]
        try:
            row = self._key2idx[sample_key]
        except KeyError:
            raise ValueError(f"sample embedding missing: {sample_key}")
        samp = self._emb_matrix[row]  # 只读，numpy 行视图

        trait_emb = self.trait_embeddings.get(trait)
        if trait_emb is None:
            raise ValueError(f"trait embedding missing: {trait}")

        tissue_key = self.tissue_arr[cond_idx]
        tissue_emb = self.tissue_embeddings.get(tissue_key)
        if tissue_emb is None:
            raise ValueError(f"tissue embedding missing: {tissue_key}")

        age_val = float(self.age_arr[cond_idx])
        male_val = float(self.male_arr[cond_idx])

        return {
            "dna_feat": torch.tensor(samp, dtype=torch.float32),
            "trait_feat": torch.tensor(trait_emb, dtype=torch.float32),
            "tissue_feat": torch.tensor(tissue_emb, dtype=torch.float32),
            "age": torch.tensor([age_val], dtype=torch.float32),
            "male": torch.tensor([male_val], dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
        }

def collate_batch(batch):
    return {
        "dna_feat": torch.stack([b["dna_feat"] for b in batch]),
        "trait_feat": torch.stack([b["trait_feat"] for b in batch]),
        "tissue_feat": torch.stack([b["tissue_feat"] for b in batch]),
        "age": torch.stack([b["age"] for b in batch]),
        "male": torch.stack([b["male"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }

# ================== 模型 ==================
class ResidualMLPBlock(nn.Module):
    """2 层 MLP + 残差，out_dim 与 in_dim 不同时用 Linear 做 shortcut。"""
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.shortcut = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        h = F.relu(self.bn1(self.fc1(x)))
        return self.fc2(h) + self.shortcut(x)


class FiLMConditioner(nn.Module):
    """
    用 (mean_age, male_percentage, tissue_embedding) 生成 gamma/beta，对 cpg embedding 做仿射调制。
    参考: Perez et al. FiLM (AAAI 2018); AlphaFold 3 AdaLN (Nature 2024)。

    初始化：gamma 层 weight=0, bias=1；beta 层 weight=0, bias=0。
    使得训练开始时 e_conditioned == cpg_emb，保证稳定性（残差启动）。
    """
    def __init__(self, cpg_dim=128, tissue_dim=768,
                 age_hidden=32, male_hidden=32, tissue_hidden=64):
        super().__init__()
        cond_dim = age_hidden + male_hidden + tissue_hidden

        self.age_enc = nn.Linear(1, age_hidden)
        self.male_enc = nn.Linear(1, male_hidden)
        self.tissue_enc = nn.Linear(tissue_dim, tissue_hidden)

        self.gamma_layer = nn.Linear(cond_dim, cpg_dim)
        self.beta_layer = nn.Linear(cond_dim, cpg_dim)

        # 条件编码层用 kaiming
        for m in (self.age_enc, self.male_enc, self.tissue_enc):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(m.bias, 0)

        # FiLM 生成层：zero-init 使初始 gamma≈1, beta≈0
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.ones_(self.gamma_layer.bias)
        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

    def forward(self, cpg_emb, age, male, tissue_emb):
        c_age = F.relu(self.age_enc(age))           # (B, age_hidden)
        c_male = F.relu(self.male_enc(male))        # (B, male_hidden)
        c_tissue = F.relu(self.tissue_enc(tissue_emb))  # (B, tissue_hidden)
        c = torch.cat([c_age, c_male, c_tissue], dim=1)  # (B, cond_dim)

        gamma = self.gamma_layer(c)   # (B, cpg_dim)
        beta = self.beta_layer(c)     # (B, cpg_dim)
        return gamma * cpg_emb + beta


class ConditionedFusionMLP(nn.Module):
    """
    FiLMConditioner + FusionMLP（cpg + trait 双分支）。
    tissue / age / male_percentage 作为 FiLM 的条件输入，而非独立分支。
    """
    D_CPG = 128
    D_TRAIT = 256

    def __init__(self, dna_dim=128, trait_dim=768, tissue_dim=768, hidden_dim=256, num_classes=2):
        super().__init__()
        self.film = FiLMConditioner(cpg_dim=dna_dim, tissue_dim=tissue_dim)
        # CPG 分支：2 层 + 残差，128 -> 128 -> D_CPG
        self.mlp_cpg = ResidualMLPBlock(dna_dim, 128, self.D_CPG)
        # Trait 分支：2 层 + 残差，768 -> 256 -> D_TRAIT
        self.mlp_trait = ResidualMLPBlock(trait_dim, 256, self.D_TRAIT)

        fusion_input_dim = self.D_CPG + self.D_TRAIT
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        # 初始化 mlp_cpg / mlp_trait / fusion_head 中的 Linear / BatchNorm
        # 注意：FiLMConditioner 已经在其 __init__ 里做了特殊初始化，这里不要覆盖
        for module in (self.mlp_cpg, self.mlp_trait, self.fusion_head):
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def forward(self, dna_feat, trait_feat, tissue_feat, age, male):
        e_cond = self.film(dna_feat, age, male, tissue_feat)  # (B, D_CPG)
        h_cpg = self.mlp_cpg(e_cond)                           # (B, D_CPG)
        h_trait = self.mlp_trait(trait_feat)                   # (B, D_TRAIT)
        x = torch.cat([h_cpg, h_trait], dim=1)
        return self.fusion_head(x)

# ================== Focal Loss ==================
class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.

    Paper: Focal Loss for Dense Object Detection (Lin et al., 2017)
    Formula: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Args:
        alpha: Weighting factor for each class (list or tensor). If None, no class weighting.
        gamma: Focusing parameter (default: 2.0). Higher gamma focuses more on hard examples.
        reduction: Specifies the reduction to apply to the output ('mean', 'sum', or 'none').
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: Model outputs (logits), shape: [batch_size, num_classes]
            targets: Ground truth labels, shape: [batch_size]

        Returns:
            Focal loss value
        """
        # Use unweighted CE so that p_t = exp(-ce_loss) is the true class probability
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none', weight=None)

        # True probability of the correct class (must not use weighted CE here)
        pt = torch.exp(-ce_loss)

        # FL(p_t) = (1 - p_t)^gamma * (-log(p_t)); apply alpha_t after
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = torch.as_tensor(self.alpha, device=inputs.device, dtype=inputs.dtype)[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def check_data_leakage(train_df, val_df, test_df, strategy):
    """检查训练/验证/测试集之间的数据泄露
    Args:
        train_df: 训练集 DataFrame
        val_df: 验证集 DataFrame
        test_df: 测试集 DataFrame
        strategy: 验证策略 (CROSS_GENE 或 CROSS_DISEASE)
    """
    if strategy not in (ValidationStrategy.CROSS_GENE, ValidationStrategy.CROSS_DISEASE):
        raise ValueError(f"Unsupported strategy: {strategy}")

    # 计算各种集合
    train_loci = set(zip(train_df['Chr'], train_df['Pos']))
    val_loci = set(zip(val_df['Chr'], val_df['Pos']))
    test_loci = set(zip(test_df['Chr'], test_df['Pos']))


    train_genes = set(train_df['Gene']) - {'-'} if 'Gene' in train_df.columns else set()
    val_genes = set(val_df['Gene']) - {'-'} if 'Gene' in val_df.columns else set()
    test_genes = set(test_df['Gene']) - {'-'} if 'Gene' in test_df.columns else set()

    train_traits = set(train_df['Trait'])
    val_traits = set(val_df['Trait'])
    test_traits = set(test_df['Trait'])

    # 根据策略选择检查逻辑
    if strategy == ValidationStrategy.CROSS_GENE:
        # Cross-gene: 检查 gene 泄露（必须为0），统计位点重叠和疾病重叠
        print("\n【1. Gene (基因) 泄露检查】(最关键)")
        print("-" * 70)
        train_test_gene_overlap = len(train_genes & test_genes)
        val_test_gene_overlap = len(val_genes & test_genes)

        print(f"训练集基因数: {len(train_genes)}")
        print(f"验证集基因数: {len(val_genes)}")
        print(f"测试集基因数: {len(test_genes)}")
        print(f"训练-测试基因重叠: {train_test_gene_overlap} (必须为0)")
        print(f"验证-测试基因重叠: {val_test_gene_overlap} (必须为0)")

        if train_test_gene_overlap > 0 or val_test_gene_overlap > 0:
            raise ValueError("❌ 严重错误：检测到基因泄露！")
        print("✅ 基因划分正确，无泄露")

        # 统计位点重叠（仅统计，不报错）
        print("\n【2. 位点重叠统计】(仅统计)")
        print("-" * 70)
        train_test_loci_overlap = len(train_loci & test_loci)
        val_test_loci_overlap = len(val_loci & test_loci)
        print(f"训练集位点数: {len(train_loci)}")
        print(f"验证集位点数: {len(val_loci)}")
        print(f"测试集位点数: {len(test_loci)}")
        print(f"训练-测试位点重叠: {train_test_loci_overlap} (允许重叠)")
        print(f"验证-测试位点重叠: {val_test_loci_overlap} (允许重叠)")

        # 统计疾病重叠（仅统计，不报错）
        print("\n【3. 疾病重叠统计】(仅统计)")
        print("-" * 70)
        train_test_trait_overlap = len(train_traits & test_traits)
        val_test_trait_overlap = len(val_traits & test_traits)
        train_only_traits = len(train_traits - test_traits)
        test_only_traits = len(test_traits - train_traits)
        shared_traits = len(train_traits & test_traits)
        print(f"训练集疾病数: {len(train_traits)}")
        print(f"验证集疾病数: {len(val_traits)}")
        print(f"测试集疾病数: {len(test_traits)}")
        print(f"训练-测试疾病重叠: {train_test_trait_overlap} (允许重叠)")
        print(f"验证-测试疾病重叠: {val_test_trait_overlap} (允许重叠)")
        print(f"训练集独有疾病: {train_only_traits}")
        print(f"测试集独有疾病: {test_only_traits}")
        print(f"共享疾病: {shared_traits}")

    elif strategy == ValidationStrategy.CROSS_DISEASE:
        # Cross-disease: 检查 trait 泄露（必须为0），统计位点重叠和 gene 重叠
        print("\n【1. Trait (疾病/性状) 泄露检查】(最关键)")
        print("-" * 70)
        train_test_trait_overlap = len(train_traits & test_traits)
        val_test_trait_overlap = len(val_traits & test_traits)

        print(f"训练集疾病数: {len(train_traits)}")
        print(f"验证集疾病数: {len(val_traits)}")
        print(f"测试集疾病数: {len(test_traits)}")
        print(f"训练-测试疾病重叠: {train_test_trait_overlap} (必须为0)")
        print(f"验证-测试疾病重叠: {val_test_trait_overlap} (必须为0)")

        if train_test_trait_overlap > 0 or val_test_trait_overlap > 0:
            raise ValueError("❌ 严重错误：检测到疾病泄露！")
        print("✅ 疾病划分正确，无泄露")

        # 统计位点重叠（仅统计，不报错）
        print("\n【2. 位点重叠统计】(仅统计)")
        print("-" * 70)
        train_test_loci_overlap = len(train_loci & test_loci)
        val_test_loci_overlap = len(val_loci & test_loci)
        print(f"训练集位点数: {len(train_loci)}")
        print(f"验证集位点数: {len(val_loci)}")
        print(f"测试集位点数: {len(test_loci)}")
        print(f"训练-测试位点重叠: {train_test_loci_overlap} (允许重叠)")
        print(f"验证-测试位点重叠: {val_test_loci_overlap} (允许重叠)")

        # 统计 gene 重叠（仅统计，不报错）
        if 'Gene' in train_df.columns:
            print("\n【3. Gene (基因) 重叠统计】(仅统计)")
            print("-" * 70)
            train_test_gene_overlap = len(train_genes & test_genes)
            val_test_gene_overlap = len(val_genes & test_genes)
            train_only_genes = len(train_genes - test_genes)
            test_only_genes = len(test_genes - train_genes)
            shared_genes = len(train_genes & test_genes)
            print(f"训练集基因数: {len(train_genes)}")
            print(f"验证集基因数: {len(val_genes)}")
            print(f"测试集基因数: {len(test_genes)}")
            print(f"训练-测试基因重叠: {train_test_gene_overlap} (允许重叠)")
            print(f"验证-测试基因重叠: {val_test_gene_overlap} (允许重叠)")
            print(f"训练集独有基因: {train_only_genes}")
            print(f"测试集独有基因: {test_only_genes}")
            print(f"共享基因: {shared_genes}")

    # 通用统计信息
    print("\n【4. Tissue (组织类型) 分布】")
    print("-" * 70)
    train_tissues = set(train_df['Tissue'])
    test_tissues = set(test_df['Tissue'])

    tissue_train_only = len(train_tissues - test_tissues)
    tissue_test_only = len(test_tissues - train_tissues)
    tissue_shared = len(train_tissues & test_tissues)

    print(f"训练集独有 tissues: {tissue_train_only}")
    print(f"测试集独有 tissues: {tissue_test_only}")
    print(f"共享 tissues: {tissue_shared}")
    print(f"测试集总 tissues: {tissue_test_only + tissue_shared}")
    if tissue_test_only + tissue_shared > 0:
        print(f"零样本组织比例: {tissue_test_only/(tissue_test_only + tissue_shared)*100:.1f}%")

    print("\n【5. 样本数量分布】")
    print("-" * 70)
    total = len(train_df) + len(val_df) + len(test_df)
    print(f"训练集: {len(train_df):,} 行 ({len(train_df)/total*100:.1f}%)")
    print(f"验证集: {len(val_df):,} 行 ({len(val_df)/total*100:.1f}%)")
    print(f"测试集: {len(test_df):,} 行 ({len(test_df)/total*100:.1f}%)")

    print("\n【6. 数据完整性检查】")
    print("-" * 70)
    # 检查是否有空值
    for name, df in [("训练集", train_df), ("验证集", val_df), ("测试集", test_df)]:
        nulls = df[['Chr', 'Pos', 'Trait', 'Tissue', 'Beta']].isnull().sum().sum()
        print(f"{name}空值数: {nulls}")

    print("\n【总结】")
    print("=" * 70)
    if strategy == ValidationStrategy.CROSS_GENE:
        if train_test_gene_overlap == 0 and val_test_gene_overlap == 0:
            print("✅ 基因划分正确，数据划分符合机器学习最佳实践")
        else:
            print("❌ 存在基因泄露风险")
    else:  # CROSS_DISEASE
        if train_test_trait_overlap == 0 and val_test_trait_overlap == 0:
            print("✅ 疾病划分正确，数据划分符合机器学习最佳实践")
        else:
            print("❌ 存在疾病泄露风险")
    print("=" * 70)

# ================== 评估指标计算 ==================
def calculate_metrics(y_true, y_pred, y_probs):
    """
    计算评估指标：AUROC, AUPRC, F1 Score

    Returns:
        dict: 包含各项指标的字典
    """
    metrics = {}

    # AUROC
    try:
        metrics['auroc'] = roc_auc_score(y_true, y_probs)
    except Exception:
        metrics['auroc'] = float('nan')

    # AUPRC
    try:
        metrics['auprc'] = average_precision_score(y_true, y_probs)
    except Exception:
        metrics['auprc'] = float('nan')

    # F1 Score
    try:
        metrics['f1'] = f1_score(y_true, y_pred)
    except Exception:
        metrics['f1'] = float('nan')

    return metrics

# ================== 训练主流程 ==================
def train(seed=None, strategy=None):
    """
    训练函数，支持指定随机种子和验证策略

    Args:
        seed: 随机种子，如果为None则使用 RANDOM_SEEDS[0]
        strategy: 验证策略，必须为 ValidationStrategy.CROSS_GENE 或 CROSS_DISEASE
    """
    if strategy is None:
        raise ValueError("strategy 必须指定为 ValidationStrategy.CROSS_GENE 或 CROSS_DISEASE")
    if seed is None:
        seed = RANDOM_SEEDS[0]

    torch.manual_seed(seed)
    # 根据策略动态调整早停和学习率调度
    if strategy == ValidationStrategy.CROSS_DISEASE:
        _patience = 50
        _scheduler_patience = 10
    else:
        _patience = PATIENCE
        _scheduler_patience = SCHEDULER_PATIENCE
    np.random.seed(seed)

    # 日志文件（按策略、film、种子命名）
    strategy_name = strategy.value
    modality_suffix = "film"
    log_file = os.path.join(OUTPUT_DIR, f"training_log_{strategy_name}_{modality_suffix}_seed{seed}.csv")
    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
        "stage", "epoch", "train_loss", "val_loss", "val_acc", "val_auc", "val_auprc", "val_f1",
        "negative_precision", "negative_recall", "negative_f1", "negative_support",
        "positive_precision", "positive_recall", "positive_f1", "positive_support",
        "group_name", "group_size"
        ])
    print(f"验证策略: {strategy_name}")
    print(f"随机种子: {seed}")
    print(f"日志将保存到: {log_file}")

    # 1. 读取原始数据并划分
    df = load_and_prepare_df(seed=seed, strategy=strategy)

    # 根据验证策略选择划分方法
    if strategy == ValidationStrategy.CROSS_GENE:
        train_df, val_df, test_df = split_cross_gene(df, seed=seed)
    else:  # CROSS_DISEASE
        train_df, val_df, test_df = split_cross_disease(df, seed=seed)
    # ========== 添加数据泄露检查 ==========
    print("\n" + "="*70)
    print("数据泄露检查")
    print("="*70)
    check_data_leakage(train_df, val_df, test_df, strategy=strategy)
    print("="*70 + "\n")

    # 2. 加载 trait / tissue embedding
    print("[Step 2] 加载 trait embeddings...")
    trait_embeddings = load_trait_embeddings()
    print("[Step 2] 加载 tissue embeddings...")
    tissue_embeddings = load_tissue_embeddings()

    # 3. 预加载 sample embeddings 全量到连续矩阵（多 seed 只加载一次）
    emb_matrix, key2idx = load_sample_embeddings_into_matrix()

    # 4. 构建 Dataset / DataLoader
    print("[Step 4] 构建 Dataset...")
    # 正负比1:2，negative_ratio=2.0
    train_dataset = FusionDataset(
        train_df,
        emb_matrix,
        key2idx,
        trait_embeddings,
        tissue_embeddings,
        negative_ratio=2.0,
        seed=seed
    )
    val_dataset = FusionDataset(
        val_df,
        emb_matrix,
        key2idx,
        trait_embeddings,
        tissue_embeddings,
        negative_ratio=2.0,
        seed=seed + 1
    )
    test_dataset = FusionDataset(
        test_df,
        emb_matrix,
        key2idx,
        trait_embeddings,
        tissue_embeddings,
        negative_ratio=2.0,
        seed=seed + 2
    )
    print("[Step 4] 构建 DataLoader (num_workers=%d)..." % NUM_WORKERS)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
        pin_memory=True,
        drop_last=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_batch,
        pin_memory=True,
        drop_last=True
    )
    print("[Step 4] DataLoader 就绪.")

    # 5. 模型、优化器、损失、调度器、早停
    print("[Step 5] 初始化模型、优化器、损失与调度器...")
    model = ConditionedFusionMLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=_scheduler_patience, min_lr=LR_MIN
    )

    early_stopping = EarlyStopping(patience=_patience, min_delta=MIN_DELTA, mode="min")

    # 计算类别权重（基于训练集的正负比例）
    positive_count = len(train_df)
    negative_count = len(train_df) * 2.0  # negative_ratio=2.0
    total = positive_count + negative_count

    # 逆频率加权：权重与类别频率成反比
    weight_negative = total / (2.0 * negative_count)  # 负类权重
    weight_positive = total / (2.0 * positive_count)  # 正类权重

    class_weights = torch.tensor([weight_negative, weight_positive], dtype=torch.float32).to(DEVICE)

    # 使用 Focal Loss（自动关注难分类样本，更适合类别不平衡问题）
    criterion = FocalLoss(alpha=class_weights, gamma=2.0, reduction='mean')

    print(f"\n损失函数设置: Focal Loss")
    print(f"  类别权重 (alpha):")
    print(f"    负类权重 (Negative): {weight_negative:.4f}")
    print(f"    正类权重 (Positive): {weight_positive:.4f}")
    print(f"  聚焦参数 (gamma): 2.0 (关注难分类样本)")
    print(f"  正负样本比例: {positive_count}:{int(negative_count)} = 1:{negative_count/positive_count:.1f}")

    print("\n[Step 6] 开始训练...")
    best_val_loss = float("inf")
    best_model_path = os.path.join(OUTPUT_DIR, f"best_fusion_mlp_noleak_{modality_suffix}_seed{seed}.pth")

    # 6. 训练 + 验证
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tq = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} train")
        train_loss = 0.0
        for batch in tq:
            dna = batch["dna_feat"].to(DEVICE, non_blocking=True)
            trait = batch["trait_feat"].to(DEVICE, non_blocking=True)
            tissue = batch["tissue_feat"].to(DEVICE, non_blocking=True)
            age = batch["age"].to(DEVICE, non_blocking=True)
            male = batch["male"].to(DEVICE, non_blocking=True)
            labels = batch["label"].to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(dna, trait, tissue, age, male)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            tq.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="val"):
                dna = batch["dna_feat"].to(DEVICE, non_blocking=True)
                trait = batch["trait_feat"].to(DEVICE, non_blocking=True)
                tissue = batch["tissue_feat"].to(DEVICE, non_blocking=True)
                age = batch["age"].to(DEVICE, non_blocking=True)
                male = batch["male"].to(DEVICE, non_blocking=True)
                labels = batch["label"].to(DEVICE, non_blocking=True)

                outputs = model(dna, trait, tissue, age, male)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item()

                probs = torch.softmax(outputs, dim=1)[:, 1]
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        avg_val_loss = val_loss_sum / len(val_loader)
        acc = accuracy_score(all_labels, all_preds)
        val_metrics = calculate_metrics(all_labels, all_preds, all_probs)

        cm = confusion_matrix(all_labels, all_preds)
        print(f"\nConfusion Matrix (Epoch {epoch}):")
        print(cm)
        report = classification_report(
            all_labels,
            all_preds,
            target_names=["Negative", "Positive"],
            output_dict=True
        )
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=["Negative", "Positive"]))

        neg_metrics = report["Negative"]
        pos_metrics = report["Positive"]

        with open(log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
            "validation", epoch, avg_train_loss, avg_val_loss, acc, val_metrics['auroc'], val_metrics['auprc'], val_metrics['f1'],
            neg_metrics["precision"], neg_metrics["recall"], neg_metrics["f1-score"], neg_metrics["support"],
            pos_metrics["precision"], pos_metrics["recall"], pos_metrics["f1-score"], pos_metrics["support"],
            "", ""
            ])

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, val_acc={acc:.4f}, "
              f"val_auroc={val_metrics['auroc']:.4f}, val_auprc={val_metrics['auprc']:.4f}, val_f1={val_metrics['f1']:.4f}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            print("Saved best model (by val_loss).")

        if early_stopping.step(avg_val_loss):
            print(f"Early stopping at epoch {epoch} (val_loss no improvement for {_patience} epochs).")
            break

    # 7. 测试集评估（使用最佳模型）
    print("\n" + "=" * 70)
    print("Testing on Test Set with Best Model")
    print("=" * 70)

    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    test_preds, test_labels, test_probs = [], [], []
    test_loss_sum = 0.0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            dna = batch["dna_feat"].to(DEVICE, non_blocking=True)
            trait = batch["trait_feat"].to(DEVICE, non_blocking=True)
            tissue = batch["tissue_feat"].to(DEVICE, non_blocking=True)
            age = batch["age"].to(DEVICE, non_blocking=True)
            male = batch["male"].to(DEVICE, non_blocking=True)
            labels = batch["label"].to(DEVICE, non_blocking=True)

            outputs = model(dna, trait, tissue, age, male)
            loss = criterion(outputs, labels)
            test_loss_sum += loss.item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())

    avg_test_loss = test_loss_sum / len(test_loader)
    test_acc = accuracy_score(test_labels, test_preds)
    test_metrics = calculate_metrics(test_labels, test_preds, test_probs)

    test_cm = confusion_matrix(test_labels, test_preds)
    print("\nTest Set Confusion Matrix:")
    print(test_cm)

    test_report = classification_report(
        test_labels,
        test_preds,
        target_names=["Negative", "Positive"],
        output_dict=True
    )
    print("\nTest Set Classification Report:")
    print(classification_report(test_labels, test_preds, target_names=["Negative", "Positive"]))

    test_neg_metrics = test_report["Negative"]
    test_pos_metrics = test_report["Positive"]

    # ── 全局指标写入（stage = test_global）──
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "test_global", "final", 0.0, avg_test_loss, test_acc,
            test_metrics['auroc'], test_metrics['auprc'], test_metrics['f1'],
            test_neg_metrics["precision"], test_neg_metrics["recall"],
            test_neg_metrics["f1-score"], test_neg_metrics["support"],
            test_pos_metrics["precision"], test_pos_metrics["recall"],
            test_pos_metrics["f1-score"], test_pos_metrics["support"],
            "ALL", len(test_df)
        ])

    # ── 按组计算指标 ──
    # 关键：per-group 的"组"应当是**模型实际吃进去的那个 trait / gene**，不是原始正样本的
    # - cross_disease 的 neg2（换 trait）应归到"替换后的 trait"
    # - cross_gene 的 neg1（换 CpG）应归到"替换后 CpG 所在的 gene"
    if strategy == ValidationStrategy.CROSS_DISEASE:
        group_col = "Trait"
    else:
        group_col = "Gene"

    print("\n[Per-group] 重新收集测试集预测结果（附带分组信息）...")
    model.eval()

    N_test = len(test_df)
    # Trait 不能 strip（与 embedding 脚本一致）；Gene 可以 strip
    if strategy == ValidationStrategy.CROSS_DISEASE:
        groups_pos = test_df[group_col].astype(str).values
    else:
        groups_pos = test_df[group_col].astype(str).str.strip().values
    neg1_arr = test_dataset.neg_samples_type1  # (N_test,) int
    neg2_arr = test_dataset.neg_samples_type2  # (N_test,) object (trait 字符串)

    # 预先构建长度为 3*N_test 的"有效组"数组：
    # [0, N_test)            正样本                → groups_pos[i]
    # [N_test, 2*N_test)     neg1 (换 CpG)         → cross_gene: B 的 gene; cross_disease: A 的 trait
    # [2*N_test, 3*N_test)   neg2 (换 trait)       → cross_gene: A 的 gene;  cross_disease: 换后的 trait
    effective_groups = np.empty(3 * N_test, dtype=object)
    effective_groups[:N_test] = groups_pos
    if strategy == ValidationStrategy.CROSS_DISEASE:
        # neg1: 模型吃的 trait = A 的 trait
        effective_groups[N_test:2 * N_test] = groups_pos
        # neg2: 模型吃的 trait = 替换后的 trait (neg2_arr 里就是 trait 字符串)
        # 与 embedding 脚本一致，不 strip
        effective_groups[2 * N_test:3 * N_test] = np.array(
            [str(t) for t in neg2_arr], dtype=object
        )
    else:  # CROSS_GENE
        # neg1: 模型吃的 CpG = B 的 cpg，B 所在的 gene
        effective_groups[N_test:2 * N_test] = groups_pos[neg1_arr.astype(np.int64)]
        # neg2: 模型吃的 CpG = A 的 cpg
        effective_groups[2 * N_test:3 * N_test] = groups_pos

    test_preds_g, test_labels_g, test_probs_g, test_groups_g = [], [], [], []
    global_idx = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Per-group testing"):
            bsz = batch["label"].shape[0]
            dna = batch["dna_feat"].to(DEVICE, non_blocking=True)
            trait = batch["trait_feat"].to(DEVICE, non_blocking=True)
            tissue = batch["tissue_feat"].to(DEVICE, non_blocking=True)
            age = batch["age"].to(DEVICE, non_blocking=True)
            male = batch["male"].to(DEVICE, non_blocking=True)
            labels = batch["label"].to(DEVICE, non_blocking=True)
            outputs = model(dna, trait, tissue, age, male)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)
            test_preds_g.extend(preds.cpu().numpy())
            test_labels_g.extend(labels.cpu().numpy())
            test_probs_g.extend(probs.cpu().numpy())
            for j in range(bsz):
                test_groups_g.append(effective_groups[global_idx + j])
            global_idx += bsz

    test_preds_g = np.array(test_preds_g)
    test_labels_g = np.array(test_labels_g)
    test_probs_g = np.array(test_probs_g)
    test_groups_g = np.array(test_groups_g)

    unique_groups = np.unique(test_groups_g)
    print(f"\n[Per-group] 共 {len(unique_groups)} 个 {group_col} 分组")

    per_group_results = []
    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        for grp in unique_groups:
            mask = test_groups_g == grp
            g_labels = test_labels_g[mask]
            g_preds = test_preds_g[mask]
            g_probs = test_probs_g[mask]
            g_pos_count = int(g_labels.sum())
            g_metrics = calculate_metrics(g_labels, g_preds, g_probs)
            g_report = classification_report(
                g_labels, g_preds,
                target_names=["Negative", "Positive"],
                output_dict=True, zero_division=0
            )
            g_neg = g_report.get("Negative", {})
            g_pos = g_report.get("Positive", {})
            g_acc = accuracy_score(g_labels, g_preds)
            per_group_results.append({
                'group': grp,
                'auroc': g_metrics['auroc'],
                'auprc': g_metrics['auprc'],
                'f1': g_metrics['f1'],
                'pos_count': g_pos_count,
            })
            writer.writerow([
                "test_per_group", "final", 0.0, "", g_acc,
                g_metrics['auroc'], g_metrics['auprc'], g_metrics['f1'],
                g_neg.get("precision", ""), g_neg.get("recall", ""),
                g_neg.get("f1-score", ""), g_neg.get("support", ""),
                g_pos.get("precision", ""), g_pos.get("recall", ""),
                g_pos.get("f1-score", ""), g_pos.get("support", ""),
                grp, g_pos_count
            ])

    # ── Macro 汇总 ──
    macro_auroc_vals = [r['auroc'] for r in per_group_results if not np.isnan(r['auroc'])]
    macro_auprc_vals = [r['auprc'] for r in per_group_results if not np.isnan(r['auprc'])]
    macro_f1_vals = [r['f1'] for r in per_group_results if not np.isnan(r['f1'])]

    macro_auroc = float(np.mean(macro_auroc_vals)) if macro_auroc_vals else float('nan')
    macro_auprc = float(np.mean(macro_auprc_vals)) if macro_auprc_vals else float('nan')
    macro_f1 = float(np.mean(macro_f1_vals)) if macro_f1_vals else float('nan')
    macro_auroc_std = float(np.std(macro_auroc_vals)) if macro_auroc_vals else float('nan')
    macro_auprc_std = float(np.std(macro_auprc_vals)) if macro_auprc_vals else float('nan')
    macro_f1_std = float(np.std(macro_f1_vals)) if macro_f1_vals else float('nan')

    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "test_macro_mean", "final", 0.0, "", "",
            macro_auroc, macro_auprc, macro_f1,
            "", "", "", "", "", "", "", "",
            "MACRO", len(per_group_results)
        ])
        writer.writerow([
            "test_macro_std", "final", 0.0, "", "",
            macro_auroc_std, macro_auprc_std, macro_f1_std,
            "", "", "", "", "", "", "", "",
            "MACRO_STD", len(per_group_results)
        ])

    print("\n" + "=" * 70)
    print(f"Final Test Results (Global):")
    print(f"  Test Loss:  {avg_test_loss:.4f}")
    print(f"  Accuracy:   {test_acc:.4f}")
    print(f"  AUROC:      {test_metrics['auroc']:.4f}")
    print(f"  AUPRC:      {test_metrics['auprc']:.4f}")
    print(f"  F1 Score:   {test_metrics['f1']:.4f}")
    print(f"\nFinal Test Results (Macro over {len(per_group_results)} {group_col} groups):")
    print(f"  Macro AUROC: {macro_auroc:.4f} ± {macro_auroc_std:.4f}")
    print(f"  Macro AUPRC: {macro_auprc:.4f} ± {macro_auprc_std:.4f}")
    print(f"  Macro F1:    {macro_f1:.4f} ± {macro_f1_std:.4f}")
    print("=" * 70)
    print(f"\n所有训练与测试指标已保存到: {log_file}")

    return {
        'accuracy': test_acc,
        # Global（整个测试集）
        'auroc': test_metrics['auroc'],
        'auprc': test_metrics['auprc'],
        'f1': test_metrics['f1'],
        # Macro（按 trait / gene 分组后求平均）
        'macro_auroc': macro_auroc,
        'macro_auprc': macro_auprc,
        'macro_f1': macro_f1,
    }



def train_multiple_seeds(seeds=None, strategy=None):
    """
    使用多个随机种子进行重复实验

    Args:
        seeds: 随机种子列表，如果为None则使用RANDOM_SEEDS
        strategy: 验证策略
    """
    if seeds is None:
        seeds = RANDOM_SEEDS

    strategy_name = strategy.value if strategy else "default"
    print(f"\n{'='*70}")
    print(f"验证策略: {strategy_name}")
    print(f"开始使用 {len(seeds)} 个随机种子进行重复实验")
    print(f"随机种子: {seeds}")
    print(f"{'='*70}\n")

    all_results = []

    for i, seed in enumerate(seeds, 1):
        print(f"\n{'='*70}")
        print(f"实验 {i}/{len(seeds)}: 随机种子 = {seed}")
        print(f"{'='*70}\n")
        try:
            result = train(seed=seed, strategy=strategy)
            if result:
                all_results.append(result)
            print(f"\n✓ 随机种子 {seed} 的实验完成\n")
        except Exception as e:
            print(f"\n✗ 随机种子 {seed} 的实验失败: {e}\n")
            import traceback
            traceback.print_exc()

    # 计算并报告统计结果
    if all_results:
        print(f"\n{'='*70}")
        print(f"验证策略: {strategy_name}")
        print(f"所有 {len(all_results)} 个随机种子的实验结果统计")
        print(f"{'='*70}\n")

        metrics = ['auroc', 'auprc', 'f1', 'macro_auroc', 'macro_auprc', 'macro_f1']
        print("测试集指标（平均值 ± 标准差）:")
        print("-" * 70)
        for metric in metrics:
            values = [r[metric] for r in all_results if not np.isnan(r[metric])]
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"  {metric.upper()}: {mean_val:.4f} ± {std_val:.4f}")
            else:
                print(f"  {metric.upper()}: NaN")
        print("=" * 70)

        # 保存统计结果
        stats_file = os.path.join(OUTPUT_DIR, f"results_{strategy_name}_summary.csv")
        with open(stats_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strategy", "metric", "mean", "std", "n_runs"])
            for metric in metrics:
                values = [r[metric] for r in all_results if not np.isnan(r[metric])]
                if values:
                    writer.writerow([
                        strategy_name, metric.upper(),
                        np.mean(values), np.std(values), len(values)
                    ])
        print(f"\n统计结果已保存到: {stats_file}")

    print(f"\n{'='*70}")
    print(f"所有 {len(seeds)} 个随机种子的实验完成")
    print(f"{'='*70}\n")

def run_all_validation_strategies(seeds=None):
    """
    运行所有三种验证策略
    Args:
        seeds: 随机种子列表，如果为None则使用RANDOM_SEEDS
    """
    strategies = [
        ValidationStrategy.CROSS_DISEASE,
        ValidationStrategy.CROSS_GENE,
    ]

    for strategy in strategies:
        train_multiple_seeds(seeds=seeds, strategy=strategy)

if __name__ == "__main__":

    run_all_validation_strategies()
