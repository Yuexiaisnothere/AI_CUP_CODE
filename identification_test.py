import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from utils import SGFParsePlayerIdentification
from network import GoPlayerResNet


# 官方設定對齊 (參照 player-identification.py)
TRAIN_DIR = './training'
TEST_DIR = './tests'
FEAT_DIR = './player-features' 
INDEX_PATH = './player_index.json'
CKPT_DIR = './player-trained-models' 

NPROC = 4              # 特徵抽取與 SGF 解析的進程數
TOP_N = 5              # 提交要求 Top-5

# 測試腳本專用設定
GPU_BATCH = 4096
CHUNK = 256
_infer_parser = SGFParsePlayerIdentification()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sgf_windows(args):
    """給 multiprocessing.Pool 用的頂層函式。(sgf, color) → (N, 17, 19, 19)"""
    sgf, color = args
    try:
        feats = _infer_parser.extract_features(sgf, str(color).lower(),
                                               mode='inference')
        return np.asarray(feats, dtype=np.uint8) if len(feats) else None
    except Exception:
        return None


def embed(model, arr):
    outs = []
    with torch.no_grad():
        for i in range(0, len(arr), GPU_BATCH):
            x = torch.from_numpy(arr[i:i + GPU_BATCH]).float().to(DEVICE)
            outs.append(model(x).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 256), np.float32)


def mean_embeddings(model, pool, jobs, keys, label):
    """jobs 與 keys 等長；把同一個 key 的所有窗口平均成一個向量。"""
    sums, counts = {}, {}
    t0 = time.time()
    for start in range(0, len(jobs), CHUNK):
        for key, arr in zip(keys[start:start + CHUNK],
                            pool.map(sgf_windows, jobs[start:start + CHUNK])):
            if arr is None:
                continue
            e = embed(model, arr)
            sums[key] = sums.get(key, 0) + e.sum(0)
            counts[key] = counts.get(key, 0) + len(e)
        done = min(start + CHUNK, len(jobs))
        if done % (CHUNK * 20) == 0 or done == len(jobs):
            el = time.time() - t0
            print('  %s %d/%d 局  %.0f 秒' % (label, done, len(jobs), el), flush=True)
    return {k: sums[k] / counts[k] for k in sums}


def predict(weights_path, out_path):
    net = GoPlayerResNet()
    net.load_state_dict(torch.load(weights_path, map_location='cpu'))
    net.eval().to(DEVICE)

    rows = []
    with Pool(NPROC) as pool:
        # 四池各自獨立：候選庫不同，不能混用。
        # 檔名後綴 '' 是原測試集（pub_/priv_），'2' 是新增測試集（pub2_/priv2_）。
        for suffix, split in (('', 'public'), ('', 'private'),
                              ('2', 'public'), ('2', 'private')):
            print('=== test%s_%s ===' % (suffix, split), flush=True)
            cand = pd.read_csv(
                f'{TEST_DIR}/player_identification_candidates{suffix}_{split}.csv')
            centroids = mean_embeddings(
                net, pool, list(zip(cand['sgf_content'], cand['color'])),
                list(cand['player_id']), '候選')
            names = sorted(centroids)
            C = np.stack([centroids[n] for n in names])
            print('  重心 %d 個' % len(names), flush=True)

            test = pd.read_csv(
                f'{TEST_DIR}/player_identification_test{suffix}_{split}.csv')
            sgf_cols = [c for c in test.columns if c.startswith('sgf_')]
            col_cols = [c for c in test.columns if c.startswith('color_')]

            jobs, keys = [], []
            for _, r in test.iterrows():
                # num_games 之後的 sgf_ 欄位是空字串，要濾掉
                for sc, cc in zip(sgf_cols, col_cols):
                    if pd.notna(r[sc]) and str(r[sc]).strip():
                        jobs.append((r[sc], r[cc]))
                        keys.append(r['question_id'])
            queries = mean_embeddings(net, pool, jobs, keys, '查詢')

            for qid in test['question_id']:
                q = queries.get(qid)
                if q is None:
                    rows.append([qid] + names[:TOP_N])
                    continue
                d = np.linalg.norm(C - q, axis=1)
                rows.append([qid] + [names[i] for i in np.argsort(d)[:TOP_N]])
            print('  test%s_%s 完成 %d 題' % (suffix, split, len(test)), flush=True)

    sub = pd.DataFrame(rows,
                       columns=['question_id'] + ['top_%d' % i
                                                  for i in range(1, TOP_N + 1)])
    sub.to_csv(out_path, index=False)
    print('寫出 %s（%d 列）' % (out_path, len(sub)))
    return sub

if __name__ == '__main__':
    submission = predict(f'{CKPT_DIR}/best_model.pth', './submission_player.csv')
    submission.head()