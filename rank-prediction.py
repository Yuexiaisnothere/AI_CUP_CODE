import glob
import os
import time
from multiprocessing import Pool, Process

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import webdataset as wds
from torch.utils.data import DataLoader

from utils import SGFParseRankPrediction
from network import GoRankResNet


import matplotlib.pyplot as plt


print('torch', torch.__version__, '| cuda', torch.version.cuda,
      '| webdataset', wds.__version__)

# 官方資料放置位置：training/ 與 tests/ 依官方發佈的結構擺放
TRAIN_DIR = './training'
TEST_DIR = './tests'
FEAT_DIR = './rank-features'
CKPT_DIR = './rank-trained-models'

# 等級由弱到強。順序很重要：評分時的「相鄰一級」就是這個順序上的相鄰。
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
RANK_TO_ID = {lv: i for i, lv in enumerate(LEVELS)}
ID_TO_RANK = {i: lv for lv, i in RANK_TO_ID.items()}

NPROC = 4              # 特徵抽取的進程數，設成 CPU 核數
PER_SHARD = 1000       # 每個 webdataset 分片的樣本數
SEED = 42
VAL_SIZE = 100_000     # 從訓練集切出來的驗證集大小

BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_EPOCHS = 5
NUM_CLASSES = len(LEVELS)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

os.makedirs(CKPT_DIR, exist_ok=True)
print('device', DEVICE)
RANK_TO_ID





df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{TRAIN_DIR}/train_*.csv'))],
               ignore_index=True)
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print('全量 %s 局' % format(len(df), ','))
print('等級分布', df['rank'].value_counts().to_dict())

df_val, df_train = df.iloc[:VAL_SIZE], df.iloc[VAL_SIZE:]
print('切分：訓練 %s / 驗證 %s' % (format(len(df_train), ','), format(len(df_val), ',')))
df.head(3)







_parser = SGFParseRankPrediction()
_demo = df.iloc[0]['sgf_content']
_feat, _err = _parser.features_from_sgf_content(_demo)
print('一局棋的特徵形狀:', _feat.shape, _feat.dtype)


def extract_worker(df_part, pattern, wid):
    """抽一份切片的特徵並寫成分片。每個進程獨立持有 parser 與 ShardWriter。"""
    parser = SGFParseRankPrediction()
    written = bad = 0
    t0 = time.time()
    with wds.ShardWriter(pattern, maxcount=PER_SHARD, verbose=0) as sink:
        for _, row in df_part.iterrows():
            feat, err = parser.features_from_sgf_content(row['sgf_content'])
            if err is not None:
                bad += 1
                continue
            sink.write({
                '__key__': '%s_%s' % (row['rank'], row['game_id']),
                'features.npy': feat,
                'label.txt': str(row['rank']),
                'rank_idx.txt': str(RANK_TO_ID[row['rank']]),
                'game_name.txt': str(row['game_id']),
            })
            written += 1
            if written % 20000 == 0:
                print('  [w%d] %d/%d  %.0f 分'
                      % (wid, written, len(df_part), (time.time() - t0) / 60),
                      flush=True)
    print('  [w%d] 寫入 %d 筆（解析失敗 %d）%.1f 分'
          % (wid, written, bad, (time.time() - t0) / 60), flush=True)


def extract_split(df_part, tag):
    """跑完一個 split，並確認產出真的有內容。"""
    outdir = f'{FEAT_DIR}/{tag}'
    os.makedirs(outdir, exist_ok=True)

    procs = []
    for i in range(NPROC):
        pat = '%s/%s-w%d-%%06d.tar.gz' % (outdir, tag, i)
        p = Process(target=extract_worker, args=(df_part.iloc[i::NPROC], pat, i))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise SystemExit('%s: worker 非正常結束（exitcode %s）' % (tag, p.exitcode))

    shards = glob.glob(f'{outdir}/*.tar.gz')
    total = sum(os.path.getsize(s) for s in shards)
    avg = total / len(shards) if shards else 0
    print('%s: %d 個分片, %.2f GB, 平均 %.1f KB/分片'
          % (tag, len(shards), total / 1e9, avg / 1024), flush=True)
    # 平均分片大小是最簡單的健全性檢查：寫入迴圈若出錯，計數器仍會累加、log 看起來
    # 正常，但 tar 是空的（gzip 後僅 46 bytes）。只數分片數量抓不到這種情況。
    if avg < 10 * 1024:
        raise SystemExit('%s: 分片平均僅 %.0f bytes，判定為空分片' % (tag, avg))

def decode_sample(sample):
    return (torch.from_numpy(sample['features.npy']).float(),
            torch.tensor(int(sample['rank_idx.txt']), dtype=torch.long),
            sample['game_name.txt'])


def make_loader(shards, workers, shuffle):
    ds = wds.WebDataset(shards, shardshuffle=1 if shuffle else 0)
    if shuffle:
        ds = ds.shuffle(1000)
    ds = ds.decode().map(decode_sample).batched(BATCH_SIZE, partial=True)
    return DataLoader(ds, batch_size=None, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)


def pick_workers(val_shards, candidate=4):
    """數一遍驗證集：筆數對得上才用多 worker，否則退回單執行緒。"""
    total = sum(len(y) for _x, y, _n in make_loader(val_shards, candidate, False))
    if total == VAL_SIZE:
        print('num_workers=%d 驗證通過（%d 筆）' % (candidate, total))
        return candidate
    print('num_workers=%d 讀出 %d 筆（應為 %d），退回 0' % (candidate, total, VAL_SIZE))
    return 0

def validate(model, loader, criterion):
    model.eval()
    loss_sum, correct, total, batches = 0.0, 0, 0, 0
    with torch.no_grad():
        for inputs, labels, _ in loader:
            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            outputs = model(inputs)
            loss_sum += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            batches += 1
    model.train()
    return (loss_sum / batches if batches else 0.0,
            100 * correct / total if total else 0.0)	

if __name__ == '__main__':
    #t0 = time.time()
    #extract_split(df_val, 'val')
    #extract_split(df_train, 'train')
    #print('完成，總耗時 %.1f 分' % ((time.time() - t0) / 60))

    train_shards = sorted(glob.glob(f'{FEAT_DIR}/train/*.tar.gz'))
    val_shards = sorted(glob.glob(f'{FEAT_DIR}/val/*.tar.gz'))
    print('分片：train %d / val %d' % (len(train_shards), len(val_shards)))

    workers = pick_workers(val_shards)
    train_loader = make_loader(train_shards, workers, True)
    val_loader = make_loader(val_shards, workers, False)

    _x, _y, _n = next(iter(val_loader)) 
    print('一個 batch:', _x.shape, _y[:8].tolist())

    model = GoRankResNet(num_classes=NUM_CLASSES).to(DEVICE)

    checkpoint_path = f'{CKPT_DIR}/best_model.pth' 
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"成功載入先前進度：{checkpoint_path}，接著繼續訓練！")
    else:
        print("找不到存檔，將從頭開始訓練。")
        
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler('cuda')

    print('參數量 {:,}'.format(sum(p.numel() for p in model.parameters())))
    print('batch %d | lr %s | epochs %d' % (BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS))

    # 訓練期間不能中斷 kernel。
    history = []
    model.train()
    best_val_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        total_loss, correct, total, steps = 0.0, 0, 0, 0

        # 不設斷點，自然跑完 DataLoader
       
        
        for inputs, labels, _ in train_loader:
            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)



            #optimizer.zero_grad(set_to_none=True)
            #outputs = model(inputs)
            #loss = criterion(outputs, labels)
            #loss.backward()
            #optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast('cuda', dtype=torch.float16):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            steps += 1

            
            if steps % 500 == 0:
                print('  ep%d step %d  loss %.4f  acc %.2f%%  %.1f 分'
                        % (epoch + 1, steps, total_loss / steps,
                            100 * correct / total, (time.time() - t0) / 60), flush=True)


        # epoch 結束，進行驗證
        train_acc = 100 * correct / total if total else 0.0
        val_loss, val_acc = validate(model, val_loader, criterion)
        history.append({'epoch': epoch + 1, 'train_acc': train_acc, 'val_acc': val_acc})
        print('Epoch %d/%d  train acc %.2f%%  |  val loss %.4f acc %.2f%%  |  %.1f 分'
            % (epoch + 1, NUM_EPOCHS, train_acc, val_loss, val_acc,
                (time.time() - t0) / 60), flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'{CKPT_DIR}/best_model.pth')
            print('  新的最佳 val acc %.2f%% —— 已存 best_model.pth' % best_val_acc)
        torch.save(model.state_dict(), f'{CKPT_DIR}/epoch_%d.pth' % (epoch + 1))

    pd.DataFrame(history).to_csv(f'{CKPT_DIR}/history.csv', index=False)
    print('訓練完成，最佳 val acc %.2f%%' % best_val_acc)

    hist = pd.read_csv(f'{CKPT_DIR}/history.csv')
    best = hist.loc[hist['val_acc'].idxmax()]

    plt.figure(figsize=(9, 4))
    plt.plot(hist['epoch'], hist['train_acc'], marker='o', ms=3, label='train acc')
    plt.plot(hist['epoch'], hist['val_acc'], marker='o', ms=3, label='val acc')
    plt.axvline(best['epoch'], ls='--', c='gray', lw=1)
    plt.annotate('best %.2f%%' % best['val_acc'],
                 xy=(best['epoch'], best['val_acc']),
                 xytext=(best['epoch'] + 1.5, best['val_acc'] - 4),
                 arrowprops=dict(arrowstyle='->', color='gray'))
    plt.xlabel('epoch'); plt.ylabel('accuracy (%)')
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.show()
     