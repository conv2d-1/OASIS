# OASIS 前端

当前版本是一个无需构建工具的静态演示页面。

## 本地运行

在仓库根目录执行：

~~~powershell
python -m http.server 4173 --bind 127.0.0.1 --directory frontend
~~~

然后打开 `http://127.0.0.1:4173/`，并保持运行服务的终端窗口打开。

也可以直接双击 `start.bat`，再打开同一个地址。

页面通过 OASIS API 创建对局。棋盘采用增量 DOM 更新，黑白棋翻子保留原有的 3D 动画。棋种可选黑白棋、五子棋和四子棋。

## 连接真实 API

启动后端：

~~~powershell
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
~~~

再启动前端静态服务：

~~~powershell
python -m http.server 4173 --bind 127.0.0.1 --directory frontend
~~~

前端会通过 API 创建对局、提交真人动作和请求 Agent 下一步。AlphaZero 和 RGSC 的检查点菜单按棋种与尺寸筛选。没有匹配检查点时，可选真人、MCTS、Alpha-Beta、随机或贪心。

播放控制使用 0、0.5、1、1.5、2 秒五档间隔。Agent 会立即开始推理，实际落子等待时间为推理耗时和所选间隔中的较大值。事件记录会显示每次 Agent 的推理时长。
