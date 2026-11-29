# OASIS API

## 运行

在仓库根目录执行：

~~~powershell
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
~~~

前端默认请求 `http://127.0.0.1:8000`。如需修改地址，可以在页面加载前设置 `window.OASIS_API_BASE`。

## 接口

- `GET /api/health` 检查服务状态
- `GET /api/agents` 返回可用 Agent 和 checkpoint。可用 `?game=connect4&board_size=6x7` 筛选
- `POST /api/games` 创建对局。可传 `game` 与 `board_size`，省略时使用 8×8 黑白棋。四子棋可以用 `[6,7]`
- `GET /api/games/{id}` 获取局面
- `POST /api/games/{id}/moves` 提交真人落子
- `POST /api/games/{id}/step` 执行当前 Agent 一步
- `POST /api/games/{id}/end` 结束对局

对局保存在内存中。模型 checkpoint 从 `results/`、`models/` 和 `checkpoints/` 自动发现。五子棋的动作是格点编号，四子棋的动作是从 0 开始的列编号。
