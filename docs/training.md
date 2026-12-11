# OASIS 训练和评估

在已安装项目依赖的 Python 环境中，从仓库根目录运行。为每次训练创建独立的输出目录。使用 GPU 前，通过 `nvidia-smi` 确认已分配的设备。

## 单进程训练

```bash
WORK=$(mktemp -d)
export OMP_NUM_THREADS=1

CUDA_VISIBLE_DEVICES= python -m scripts.train --device cpu \
  --game gomoku --board-size 5 --algorithm alphazero --seed 117 \
  --iterations 2 --episodes 4 --simulations 4 --epochs 1 --arena-games 4 \
  --checkpoint-dir "$WORK/gomoku-az"

CUDA_VISIBLE_DEVICES= python -m scripts.train --device cpu \
  --game connect4 --board-size 6x7 --algorithm rgsc --seed 117 \
  --iterations 3 --episodes 4 --simulations 4 --epochs 1 --arena-games 4 \
  --rgsc-warmup-rounds 1 --checkpoint-dir "$WORK/connect4-rgsc"
```

`--game` 省略时是原有黑白棋。`--board-size` 支持方形 `N` 或 `ROWSxCOLS`。黑白棋支持 6×6 和 8×8。新增棋种的两个维度在 4–19 之间，并需容纳相应连线。`--device cuda` 使用当前可见 GPU。每轮先生成 `--episodes` 局，按 `--epochs` 训练，然后让新旧模型交换先后手对弈。竞技场默认在分出胜负的棋局中要求新模型胜率至少 60%。被拒绝的候选会回滚，接受的模型保存在 `best.pth.tar`。

RGSC 复用 OASIS 的自博弈、对称增强、Adam 和竞技场。遗憾标签是已选动作搜索值与终局价值之差平方的后缀均值。遗憾头估计非主线候选，排序头选出待入池局面，重访后用 EMA 更新优先级。`--rgsc-capacity`、`--rgsc-restart`、`--rgsc-temperature` 和 `--rgsc-ema` 控制局面池。预热轮只更新辅助头并保留更新。训练日志会输出池大小、重启局数和主线／树节点的入池数。

`--load-model` 沿用 OASIS 的权重初始化语义，可从同尺寸 AlphaZero 权重初始化 RGSC 的共有层。检查点 `.pth.tar` 主要保存网络权重，从它启动会重新开始优化器和重启池。旧黑白棋 AlphaZero 存档仍可加载。

## DDP

```bash
# 两个 CPU rank 的最小验证
CUDA_VISIBLE_DEVICES= torchrun --standalone --nproc-per-node=2 --module scripts.train \
  --device cpu --game connect4 --board-size 4 --algorithm rgsc --seed 117 \
  --iterations 3 --episodes 4 --simulations 3 --epochs 1 --arena-games 2 \
  --rgsc-warmup-rounds 1 --checkpoint-dir "$WORK/connect4-ddp"

# GPU_IDS 为已分配的两个 GPU 编号，以逗号分隔
CUDA_VISIBLE_DEVICES="${GPU_IDS:?Set GPU_IDS to two allocated device IDs}" torchrun --standalone --nproc-per-node=2 --module scripts.train \
  --device cuda --game othello --board-size 8 --algorithm rgsc --seed 117 \
  --iterations 10 --episodes 16 --simulations 25 --epochs 2 --arena-games 8 \
  --checkpoint-dir "$WORK/othello-ddp"
```

CPU 使用 Gloo，GPU 使用 NCCL。每个 rank 生成全局 `--episodes` 的一部分，自博弈及 RGSC 局面池按 rank 持有。每轮同步优化步数和批大小，梯度由 DDP 聚合。rank 0 负责竞技场和存档，再广播接受或回滚后的权重。DDP 的采样与 BatchNorm 统计会随 rank 数量变化。


## 8×8 黑白棋异步训练

在 Linux 上，从已安装项目依赖的环境和仓库根目录运行。先设置 CUDA_VISIBLE_DEVICES 为一张已分配的 GPU，再选择一个独立的输出目录。

~~~bash
python -m scripts.train_othello_async \
  --algorithm rgsc --checkpoint-dir checkpoints/othello8-rgsc \
  --seed 117 --simulations 25 --actors 12 --games-per-actor 24 \
  --max-batch 33792 --checkpoint-every 3000
~~~

将算法改为 alphazero 可运行 AlphaZero。每个进程在单张 GPU 上独立训练，CPU actor 生成自博弈数据，CUDA 执行批量推理和优化。默认使用 BF16 和 fused Adam，学习率为 0.001。每手做 25 次 PUCT 模拟，搜索深度上限为 32，推理批上限为 512，回放容量为 500,000 条。训练批由显存探测决定。可用 --stop-after-updates 为验证运行设置步数上限，或用 --learning-rate 覆盖初始及续训学习率。

如果安装了 tmux，可以在同一环境中启动后台会话。后台脚本沿用已选 GPU，并将错误输出写到 train.stderr。

~~~bash
bash scripts/launch_othello_async.sh othello8-rgsc checkpoints/othello8-rgsc \
  --algorithm rgsc --checkpoint-every 3000
~~~

- train.jsonl 每约 15 秒记录一次最近批次的 loss、自博弈计数、回放大小、显存和推理指标。RGSC 另外记录遗憾和排序损失。
- latest.pth.tar 约每 120 秒更新一次。milestones/step-000003000.pth.tar 等文件按优化步数独立保留。两类权重都能用于现有评估和网页。
- state.pt 用于续训。默认与权重一起保存。指定 --work-dir 后，工作目录保存约每 120 秒更新的状态，输出目录在首次保存、里程碑和正常退出时保存完整状态。
- 在输出目录创建 pause.request 即可请求保存并停训。续训时删除该标记，以相同算法和输出目录重新启动。回放容量应至少容纳存档中的样本。

## 评估和网页

```bash
CUDA_VISIBLE_DEVICES= python -m scripts.evaluate greedy random --game connect4 --board-size 6x7 --games 4
CUDA_VISIBLE_DEVICES= uvicorn api.main:app --host 127.0.0.1 --port 8000
# 另开终端，在同一仓库根目录执行
python -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

也可以把任一评估玩家写成 AlphaZero 或 RGSC 检查点路径。网页读取仓库的 `checkpoints/`、`results/` 和 `models/`，并筛选对应棋种、尺寸及模型类型。若训练输出在仓库外，可以在 `checkpoints/` 放一个已接受模型的符号链接。远程访问时把服务的 8000 与 4173 两个端口转发到本机。

## 合并回归验证

原版黑白棋取 Git 提交 `b87edba`，CPU 单线程，Python、NumPy 和 PyTorch 的种子均为 117。参数为 `--board-size 6 --iterations 1 --episodes 2 --simulations 3 --epochs 1 --arena-games 4`。合并版可以用同一命令加 `--device cpu --seed 117`。512 条经过对称增强的训练样本、训练后的 46 个候选权重张量及竞技场结果一致。两版的候选都是 0 胜 4 负，均按原有门槛回滚。

五子棋 5×5 和四子棋 6×7 分别与原 `rl_code` 走了 40 局同动作序列，逐手合法动作、棋盘和终局一致。RGSC 的后缀遗憾函数用 100 个输入值与原实现逐项比较。两进程 CPU Gloo 跑通了四子棋 RGSC，最终两 rank 的模型和缓冲区哈希一致。使用单张 GPU 验证了 NCCL 的五子棋 AlphaZero 训练。训练架构与 OASIS 一致，旧 `rl_code` 围棋权重属于另外一套模型。
