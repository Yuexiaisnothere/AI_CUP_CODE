import glob
import gzip
import json
import os
import time
from multiprocessing import Pool, Process

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from utils import SGFParsePlayerIdentification
from network import GoPlayerResNet

import matplotlib.pyplot as plt


print('torch', torch.__version__, '| cuda', torch.version.cuda)


# 官方資料放置位置：training/ 與 tests/ 依官方發佈的結構擺放
TRAIN_DIR = './training'
TEST_DIR = './tests'
FEAT_DIR = './player-features'
INDEX_PATH = './player_index.json'
CKPT_DIR = './player-trained-models'

NPROC = 4              # 特徵抽取與 SGF 解析的進程數，設成 CPU 核數
MIN_GAMES = 2          # triplet 需要同一位玩家至少兩局（anchor 與 positive 不同局）
SEED = 42

BATCH_SIZE = 200
LEARNING_RATE = 1e-4
MARGIN = 0.5
NUM_EPOCHS = 5
STEPS_PER_EPOCH = 7_500
LOG_INTERVAL = 5_000
TOP_N = 5              # 提交要求 Top-5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

os.makedirs(CKPT_DIR, exist_ok=True)
print('device', DEVICE)
print('總訓練量 %s 步 = %s 個 triplet'
      % (format(NUM_EPOCHS * STEPS_PER_EPOCH, ','),
         format(NUM_EPOCHS * STEPS_PER_EPOCH * BATCH_SIZE, ',')))
         

df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{TRAIN_DIR}/train_*.csv'))],
               ignore_index=True)

counts = df['player_id'].value_counts()
keep = set(counts[counts >= MIN_GAMES].index)
dropped = len(counts) - len(keep)
df = df[df['player_id'].isin(keep)].reset_index(drop=True)

print('可用 %s 局 / %s 位玩家（濾掉局數 < %d 的 %d 位）'
      % (format(len(df), ','), format(len(keep), ','), MIN_GAMES, dropped))
print('每位玩家局數：中位數 %d，最多 %d' % (counts[list(keep)].median(),
                                            counts[list(keep)].max()))
df.head(3)


_parser = SGFParsePlayerIdentification()
_row = df.iloc[0]
_windows = _parser.extract_features(_row['sgf_content'],
                                    str(_row['color']).lower(), mode='inference')
print('這局產生 %d 個窗口，每個形狀 %s'
      % (len(_windows), np.asarray(_windows[0]).shape))
     
def extract_worker(df_part, wid, shard_path):
    """抽一份切片的特徵。每個進程獨立持有 parser，並寫自己的索引分片。"""
    parser = SGFParsePlayerIdentification()
    written = bad = 0
    index = {}
    t0 = time.time()

    for _, row in df_part.iterrows():
        key = '%s_%s' % (row['rank'], row['game_id'])
        try:
            windows = parser.extract_features(
                row['sgf_content'], str(row['color']).lower(), mode='inference')
        except Exception:
            bad += 1
            continue
        if not len(windows):
            bad += 1
            continue

        arr = np.asarray(windows, dtype=np.uint8)
        with gzip.open('%s/%s.npy.gz' % (FEAT_DIR, key), 'wb', compresslevel=6) as f:
            np.save(f, arr)
        index.setdefault(row['player_id'], []).append(key)
        written += 1
        if written % 20000 == 0:
            print('  [w%d] %d/%d  %.0f 分'
                  % (wid, written, len(df_part), (time.time() - t0) / 60), flush=True)

    with open(shard_path, 'w') as f:
        json.dump(index, f)
    print('  [w%d] 寫入 %d 局（解析失敗 %d）%.1f 分'
          % (wid, written, bad, (time.time() - t0) / 60), flush=True)


def extract_all(df):
    """多進程抽取，合併索引，並確認產出真的有內容。"""
    os.makedirs(FEAT_DIR, exist_ok=True)

    procs, shards = [], []
    for i in range(NPROC):
        shard = '%s/.index_w%d.json' % (FEAT_DIR, i)
        shards.append(shard)
        p = Process(target=extract_worker, args=(df.iloc[i::NPROC], i, shard))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise SystemExit('worker 非正常結束（exitcode %s）' % p.exitcode)

    merged = {}
    for shard in shards:
        with open(shard) as f:
            for pid, keys in json.load(f).items():
                merged.setdefault(pid, []).extend(keys)
        os.remove(shard)

    usable = {pid: ks for pid, ks in merged.items() if len(ks) >= MIN_GAMES}
    with open(INDEX_PATH, 'w') as f:
        json.dump(usable, f)

    files = glob.glob(FEAT_DIR + '/*.npy.gz')
    total = sum(os.path.getsize(x) for x in files)
    avg = total / len(files) if files else 0
    print('產出 %s 個檔、%.2f GB、平均 %.1f KB/檔'
          % (format(len(files), ','), total / 1e9, avg / 1024))
    print('索引：%s 位可用玩家' % format(len(usable), ','))
    # 平均檔案大小是最簡單的健全性檢查：寫入迴圈若出錯，計數器仍會累加、log 看起來
    # 正常，但檔案是空的（gzip 後僅 46 bytes）。只數檔案數量抓不到這種情況。
    if avg < 2 * 1024:
        raise SystemExit('平均僅 %.0f bytes，判定為空檔' % avg)
     
def load_window(key, rng):
    """載入一局的全部窗口，隨機回傳其中一手。"""
    with gzip.open('%s/%s.npy.gz' % (FEAT_DIR, key), 'rb') as f:
        arr = np.load(f)
    return arr[rng.integers(len(arr))]


class TripletDataset(IterableDataset):
    def __init__(self, index, steps_per_epoch, batch_size):
        self.players = list(index.keys())
        self.index = index
        self.samples = steps_per_epoch * batch_size
        self.epoch = 0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        nworkers = info.num_workers if info else 1

        # 種子同時綁 worker 與 epoch，兩個維度都要分開
        rng = np.random.default_rng(SEED + 1000 * self.epoch + wid)
        self.epoch += 1

        for _ in range(self.samples // nworkers):
            pos_player, neg_player = rng.choice(self.players, 2, replace=False)
            pos_games = self.index[pos_player]
            neg_games = self.index[neg_player]
            a_key, p_key = rng.choice(pos_games, 2, replace=False)
            n_key = neg_games[rng.integers(len(neg_games))]
            try:
                yield (load_window(a_key, rng),
                       load_window(p_key, rng),
                       load_window(n_key, rng))
            except (OSError, EOFError, ValueError):
                continue          # 容忍缺檔，跳過該筆


def train_step(model, optimizer, criterion, batch):
    """一個 triplet step。三路合併成單次 forward，以 bf16 執行。"""
    anchor, positive, negative = batch
    n = anchor.size(0)
    # uint8 送 GPU 再轉 float：傳輸量是先轉 float32 的四分之一
    x = torch.cat([anchor, positive, negative], 0).to(DEVICE, non_blocking=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=DEVICE.type == 'cuda'):
        a, p, neg = model(x.float()).split(n)
        loss = criterion(a, p, neg)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


if __name__ == '__main__':
    #t0 = time.time()
    #extract_all(df)
    #print('完成，總耗時 %.1f 分' % ((time.time() - t0) / 60))
    with open(INDEX_PATH) as f:
        index = json.load(f)
    print('索引：%s 位玩家 / %s 局'
        % (format(len(index), ','), format(sum(len(v) for v in index.values()), ',')))

    train_dataset = TripletDataset(index, STEPS_PER_EPOCH, BATCH_SIZE)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, num_workers=NPROC,
                            pin_memory=True, persistent_workers=True, drop_last=True)

    _a, _p, _n = next(iter(train_loader))
    print('一個 batch:', _a.shape, _p.shape, _n.shape)
    
    
    model = GoPlayerResNet().to(DEVICE)
    
    checkpoint_path = f'{CKPT_DIR}/best_model.pth' 
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"成功載入先前進度：{checkpoint_path}，接著繼續訓練！")
    else:
        print("找不到存檔，將從頭開始訓練。")
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.TripletMarginLoss(margin=MARGIN, p=2, reduction='mean')

    print('參數量 {:,}'.format(sum(p.numel() for p in model.parameters())))
    print('batch %d | lr %s | margin %s | %d epochs × %s 步'
        % (BATCH_SIZE, LEARNING_RATE, MARGIN, NUM_EPOCHS,
            format(STEPS_PER_EPOCH, ',')))
            
    # 訓練期間不能中斷 kernel。
    history = []
    model.train()
    best = float('inf')

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        run_loss, steps = 0.0, 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}", total=STEPS_PER_EPOCH)
        
        for batch in train_loader:
            run_loss += train_step(model, optimizer, criterion, batch)
            steps += 1
            
            progress_bar.update(1)
            
            progress_bar.set_postfix({'loss': f"{run_loss / steps:.4f}"})
            
            if steps % LOG_INTERVAL == 0:
                print('  ep%d step %s  loss %.4f  %.1f 分'
                    % (epoch + 1, format(steps, ','), run_loss / steps,
                        (time.time() - t0) / 60), flush=True)
            if steps >= STEPS_PER_EPOCH:
                progress_bar.close()
                break

        avg = run_loss / max(steps, 1)
        history.append({'epoch': epoch + 1, 'loss': avg,
                        'minutes': (time.time() - t0) / 60})
        print('Epoch %d/%d  loss %.4f  %.1f 分'
            % (epoch + 1, NUM_EPOCHS, avg, (time.time() - t0) / 60), flush=True)

        if avg < best:
            best = avg
            torch.save(model.state_dict(), f'{CKPT_DIR}/best_model.pth')
            print('  新的最低 loss %.4f —— 已存 best_model.pth' % best)
        torch.save(model.state_dict(), f'{CKPT_DIR}/epoch_%d.pth' % (epoch + 1))

    pd.DataFrame(history).to_csv(f'{CKPT_DIR}/history.csv', index=False)
    print('訓練完成，最低 loss %.4f' % best)

    hist = pd.read_csv(f'{CKPT_DIR}/history.csv')

    plt.figure(figsize=(8, 4))
    plt.plot(hist['epoch'], hist['loss'], marker='o')
    plt.axhline(MARGIN, ls='--', c='gray', lw=1)
    plt.annotate('margin = %.1f (untrained level)' % MARGIN,
                 xy=(hist['epoch'].iloc[0], MARGIN), xytext=(1.2, MARGIN - 0.02),
                 color='gray')
    plt.xlabel('epoch'); plt.ylabel('triplet loss'); plt.xticks(list(hist['epoch']))
    plt.ylim(0, 0.55); plt.grid(alpha=.3); plt.tight_layout(); plt.show()
