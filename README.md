# OASIS

**Othello Arena for Search and Interactive Self-play**

OASIS 用于在黑白棋、五子棋和四子棋上研究强化学习、搜索和自博弈。三个棋种共用 OASIS 的训练、竞技场、MCTS、模型和对局服务。运行 RGSC、DDP 与网页的命令见 [训练与合并验证](docs/training.md)。

## 安装

```powershell
python -m pip install -r requirements.txt
```

### 集成测试

```powershell
python -m pip install pytest httpx
python -m pytest -q
```

## 命令行对战

使用模块方式运行：

```powershell
python -m scripts.evaluate greedy random --games 2 --verbose
python -m scripts.evaluate human greedy
```

直接运行脚本也支持：

```powershell
python scripts/evaluate.py greedy random --games 2
```

玩家参数支持 human、random、greedy 或 PyTorch checkpoint 路径。棋盘默认是 8×8，可以用 --board-size 6 切换到 6×6。

```powershell
python -m scripts.evaluate human results/best.pth.tar
python -m scripts.evaluate results/checkpoint_1.pth.tar results/best.pth.tar --games 2 --verbose
```

## 批量评测

`python -m scripts.evaluate` 默认读取 [评测模板](configs/evaluation_yaml_template.yaml)。用 `--config` 指定实验文件，`--match` 选择同名对阵，`--plan` 只预览对阵、权重和局数。完整模板需要本地训练日志和权重。

- 在 `players` 中定义玩家，用 `player1` 和 `player2` 引用。支持 `random`、`greedy`、`alphabeta`、`mcts`、`alphazero` 和 `rgsc`。后两种用 `checkpoint` 指定固定权重，或用 `runs` 将训练种子映射到训练目录。
- 默认按固定参数对战。`sweep` 扫描一方的单个搜索参数（`simulations`、`cpuct` 或 `depth`）。`steps` 按训练种子和更新步数配对权重，设为 `common` 时取每个种子下双方共有的步数。两种扫描分别配置。
- `openings.moves` 指定开局序列，也可用 `from_jsonl` 从棋谱提取开局。`limit` 限制开局数量，`swap_colors` 控制是否交换执色。
- 黑白棋无合法落子时自动跳过。跳过计入棋谱和总手数，不调用玩家，也不计入决策次数和耗时。
- `workers` 控制并行局数，`--workers` 可临时覆盖。多进程使用 CPU，每个进程独立加载权重，`cpu_threads` 控制每个进程的 PyTorch 线程数。
- `checkpoint_dir` 和 `output_dir` 相对 YAML 所在目录解析。`runs` 和 `checkpoint` 相对 `checkpoint_dir` 解析。

每次运行在 `output_dir` 下新建带时间戳的目录，保存配置（`config.yaml`）、棋谱（`games.jsonl`）和统计（`summary.csv`）。得分率取 `player1` 视角，胜一分、和半分、负零分。按步数配对时，`by_step.csv` 对各训练种子等权汇总。更新步数相同时，实际采样量仍可能不同，详见 `positions`。

`--plots` 逐手回放核验并生成 PNG。固定对阵绘制热图，参数和权重扫描绘制折线图。`python -m scripts.analyze` 用 `--input` 复查评测目录并重绘，或用 `--config` 读取训练日志，单独生成 `training.csv` 和损失曲线。

## AlphaZero 自博弈训练

```powershell
python -m scripts.train --help
python -m scripts.train --board-size 6 --iterations 1 --episodes 1 --simulations 2 --arena-games 2 --epochs 1 --checkpoint-dir results/smoke
```

训练流程包括自博弈、对称数据增强、策略价值网络训练、新旧模型竞技和 checkpoint 保存。已有模型可以通过 --load-model 加载。

## 代码结构

```text
OASIS/
├── othello/
│   ├── board.py
│   ├── rules.py
│   ├── game.py
│   └── state.py
├── agents/
│   ├── base.py
│   ├── random_agent.py
│   ├── greedy_agent.py
│   ├── mcts_agent.py
│   ├── alphazero_agent.py
│   └── rgsc_agent.py
├── search/
│   └── mcts.py
├── training/
│   ├── self_play.py
│   ├── trainer.py
│   ├── coach.py
│   ├── replay_buffer.py
│   └── evaluator.py
├── models/
│   ├── networks.py
│   ├── registry.py
│   └── checkpoints.py
├── api/
│   ├── main.py
│   ├── schemas.py
│   ├── game_service.py
│   └── model_service.py
├── frontend/
│   ├── serve.py
│   └── start.bat
├── configs/
│   └── evaluation_yaml_template.yaml
├── evaluation/
│   ├── checkpoints.py
│   ├── runner.py
│   ├── metrics.py
│   └── plots.py
├── tests/
├── scripts/
│   ├── analyze.py
│   ├── serve_api.py
│   ├── train.py
│   └── evaluate.py
├── results/
├── start_api.bat
├── LICENSE
├── README.md
└── requirements.txt
```

当前已经迁移的实现包括：

- othello/board.py 中的底层棋盘存储和翻子逻辑
- othello/rules.py 中的合法动作、状态转移、终局、对称和计分规则
- othello/state.py 中的统一棋局状态对象
- othello/game.py 中的 AlphaZero 游戏接口和黑白棋实现
- agents/ 中的人工、随机、贪心和 AlphaZero checkpoint 玩家
- search/mcts.py 中的 MCTS
- training/coach.py 和 training/evaluator.py 中的训练和竞技场
- models/networks.py 中的 PyTorch 策略价值网络
- scripts/train.py 和 scripts/evaluate.py 中的命令行入口

实验配置和独立模型导出入口仍在开发。训练、对局和模型发现可以使用现有 CLI 与 API。

核心实现来自 [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general/tree/f1a78e0505c614205f8c60eaa82cd644a07a84b3)，沿用上游 MIT 许可证，见 LICENSE。

## 运行网页（API + 前端）

网页由两个进程组成：**FastAPI 后端**（默认 `18081`）和**静态前端**（默认 `18080`）。两者都必须监听 `0.0.0.0`，否则只有本机能访问。

### 方式一：双击启动

```text
双击 start_api.bat        # 启动后端，窗口保持打开
双击 frontend\start.bat   # 启动前端，窗口保持打开
```

两个窗口都会打印**应该发给别人的访问地址**，例如：

```text
==============================================================
 OASIS API 已启动
==============================================================
 本机      http://127.0.0.1:18081/api/health
 对外      http://59.66.221.78:18081/api/health   <- 把这个地址给访问者
 前端页面  http://59.66.221.78:18080/
 注意: 公网 IP 由 DHCP 分配，换网络或租约到期后会变；
       地址变了就重启本服务，会重新打印。
==============================================================
```

前端窗口会打印类似内容，其中「对外」那一行就是要发出去的游戏地址：

```text
 对外      http://59.66.221.78:18080/   <- 把这个地址发给别人
```

地址是**启动时自动探测**的（取默认路由所在的网卡），所以换网络、IP 变化之后**重启一次服务**就会刷新。VMware / WSL 的虚拟网卡会列在「其他网卡」里，忽略即可。

### 方式二：命令行

```powershell
python -m pip install -r requirements.txt

# 注意：下面的 python 必须是装了 fastapi / uvicorn / torch 的解释器
# 例如本机是 C:\Users\30239\miniconda3\python.exe（bat 里已经写好）

# 后端（0.0.0.0:18081）
python scripts/serve_api.py --host 0.0.0.0 --port 18081

# 前端（0.0.0.0:18080），另开一个终端
python frontend/serve.py --host 0.0.0.0 --port 18080
```

`scripts/serve_api.py` 和 `frontend/serve.py` 都支持 `--host` / `--port`，也支持 `--reload`（仅后端）。

### 端口说明（重要）

| 端口                | 用途        | 说明                                                                   |
| ------------------- | ----------- | ---------------------------------------------------------------------- |
| `18080`           | 前端页面    | 对外访问入口，必须用非标端口                                           |
| `18081`           | 后端 API    | 前端通过 `window.location.hostname + ":18081"` 自动拼接，无需写死 IP |
| `8000` / `8080` | ❌ 不要使用 | **被运营商/校园网封锁**，外部访问会超时                          |

前端页面里没有写死 IP：`index.html` / `rooms.html` 在加载脚本前设置了

```html
<script>window.OASIS_API_BASE = window.location.protocol + "//" + window.location.hostname + ":18081";</script>
```

所以只要页面地址对，API 地址就跟着对，换 IP 不用改代码。

### 公网访问的前提

1. **本机有公网 IPv4**，且中间没有 NAT（校园网直连或公网宽带通常满足）；
2. **端口未被封锁**：`18080` / `18081` 可用，`8000` / `8080` 不可用；
3. **Windows 防火墙放行** Python（首次运行如弹出提示，选择「允许」）；
4. **电脑保持开机、不休眠、网络不切换**，窗口不能关；
5. **IP 会变**：DHCP 租约到期或换 Wi-Fi 后地址会变，重启服务刷新地址；需要固定地址可配 DDNS。

### 相关文件

- `scripts/serve_api.py`：启动后端并打印访问地址
- `frontend/serve.py`：启动前端静态服务并打印访问地址
- `start_api.bat` / `frontend/start.bat`：双击即可运行的封装
