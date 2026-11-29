const SIZE = 8;
const PASS = SIZE * SIZE;
const API_BASE = window.OASIS_API_BASE || "http://127.0.0.1:8000";
const GAME_SIZES = { othello: "8", gomoku: "9", connect4: "6x7" };

const state = {
  board: createInitialBoard(),
  game: "othello",
  legal: [],
  moveNumber: 0,
  passAction: PASS,
  result: null,
  currentPlayer: 1,
  mode: "human",
  gameStarted: false,
  apiGameId: null,
  paused: false,
  autoPlay: true,
  playbackInterval: 0,
  aiTimer: null,
  gameOver: false,
  endedManually: false,
  lastAction: null,
  simulations: 50,
  players: {
    black: { type: "human", simulations: 50, depth: 4, checkpoint: "best.pth.tar" },
    white: { type: "mcts", simulations: 50, depth: 4, checkpoint: "best.pth.tar" },
  },
  events: [],
};

const boardEl = document.querySelector("#board");
const eventListEl = document.querySelector("#eventList");
const setupOverlay = document.querySelector("#setupOverlay");
let squareElements = [];
let renderedBoard = null;
let checkpointLists = {};
const gameSetup = document.querySelector("#gameSetup");
const sizeSetup = document.querySelector("#sizeSetup");

function escapeHtml(value) {
  const element = document.createElement("span");
  element.textContent = value;
  return element.innerHTML;
}

function currentLegal() {
  if (state.gameOver || !state.gameStarted) return [];
  return state.apiGameId ? state.legal : legalActions(state.board, state.currentPlayer);
}

async function apiRequest(path, options) {
  const response = await fetch(API_BASE + path, Object.assign({ headers: { "Content-Type": "application/json" } }, options || {}));
  const payload = await response.json().catch(function () { return {}; });
  if (!response.ok) throw new Error(payload.detail || "API request failed");
  return payload;
}

function apiPlayerConfig(config) {
  const payload = { type: config.type };
  if (config.type === "mcts") payload.simulations = Number(config.simulations || 50);
  if (config.type === "alphabeta") payload.depth = Number(config.depth || 4);
  if (["alphazero", "rgsc"].includes(config.type)) {
    payload.simulations = Number(config.simulations || 50);
    payload.checkpoint = config.checkpoint || null;
  }
  return payload;
}

function applyRemoteState(payload) {
  if (state.game !== payload.game || state.board.length !== payload.board.length || state.board[0].length !== payload.board[0].length) {
    squareElements = [];
    renderedBoard = null;
  }
  state.board = payload.board;
  state.game = payload.game;
  state.legal = payload.legal_actions;
  state.passAction = payload.pass_action;
  state.moveNumber = payload.move_number;
  state.result = payload.result;
  state.currentPlayer = payload.current_player;
  state.lastAction = payload.last_action;
  state.gameOver = payload.status === "finished";
  state.gameStarted = !state.gameOver;
}

async function startRemoteGame() {
  clearAiTimer();
  try {
    const dimensions = sizeSetup.value.trim().toLowerCase().split("x").map(Number);
    const payload = await apiRequest("/api/games", {
      method: "POST",
      body: JSON.stringify({
        game: gameSetup.value,
        board_size: dimensions.length === 1 ? dimensions[0] : dimensions,
        black: apiPlayerConfig(state.players.black),
        white: apiPlayerConfig(state.players.white),
      }),
    });
    state.apiGameId = payload.id;
    state.paused = false;
    state.endedManually = false;
    state.events = [];
    applyRemoteState(payload);
    addEvent("API 对局已创建", "API");
    render();
    if (!isHumanTurn() && state.autoPlay) scheduleAiTurn();
  } catch (error) {
    state.apiGameId = null;
    state.gameStarted = false;
    addEvent("API 未连接 · " + error.message, "ERROR");
    render();
  }
}

async function remoteMove(action) {
  try {
    const payload = await apiRequest("/api/games/" + state.apiGameId + "/moves", { method: "POST", body: JSON.stringify({ action: action }) });
    applyRemoteState(payload);
    addEvent("真人落子 " + actionName(action), "HUMAN");
    render();
    if (!state.gameOver && !isHumanTurn() && state.autoPlay) scheduleAiTurn();
  } catch (error) {
    addEvent("落子失败 · " + error.message, "ERROR");
    renderEvents();
  }
}

async function remoteStep() {
  if (!state.apiGameId) return;
  const startedAt = performance.now();
  try {
    const payload = await apiRequest("/api/games/" + state.apiGameId + "/step", { method: "POST" });
    const roundTripMs = performance.now() - startedAt;
    const move = payload.moves && payload.moves.length ? payload.moves[payload.moves.length - 1] : null;
    const inferenceMs = move && typeof move.inference_ms === "number" ? move.inference_ms : roundTripMs;
    const commit = function () {
      applyRemoteState(payload);
      addEvent(move ? "Agent 落子 " + actionName(move.action) + " · 推理 " + (inferenceMs / 1000).toFixed(2) + "s" : "Agent 已行动 · 推理 " + (inferenceMs / 1000).toFixed(2) + "s", "AGENT");
      render();
      if (!state.gameOver && !isHumanTurn() && state.autoPlay) scheduleAiTurn();
    };
    const delay = state.autoPlay ? Math.max(0, state.playbackInterval * 1000 - inferenceMs) : 0;
    clearAiTimer();
    state.aiTimer = window.setTimeout(function () { state.aiTimer = null; commit(); }, delay);
  } catch (error) {
    addEvent("Agent 执行失败 · " + error.message, "ERROR");
    renderEvents();
  }
}

function createInitialBoard() {
  const board = Array.from({ length: SIZE }, () => Array(SIZE).fill(0));
  board[3][3] = -1;
  board[3][4] = 1;
  board[4][3] = 1;
  board[4][4] = -1;
  return board;
}

function directions() {
  return [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
}

function inside(row, col) {
  return row >= 0 && row < SIZE && col >= 0 && col < SIZE;
}

function captures(board, row, col, player) {
  if (!inside(row, col) || board[row][col] !== 0) return [];
  const captured = [];
  directions().forEach(function (direction) {
    const line = [];
    let r = row + direction[0];
    let c = col + direction[1];
    while (inside(r, c) && board[r][c] === -player) {
      line.push([r, c]);
      r += direction[0];
      c += direction[1];
    }
    if (line.length && inside(r, c) && board[r][c] === player) captured.push.apply(captured, line);
  });
  return captured;
}

function legalActions(board, player) {
  const actions = [];
  for (let row = 0; row < SIZE; row += 1) {
    for (let col = 0; col < SIZE; col += 1) {
      if (captures(board, row, col, player).length) actions.push(row * SIZE + col);
    }
  }
  return actions.length ? actions : [PASS];
}

function applyAction(board, player, action) {
  if (action === PASS) return { board: board, nextPlayer: -player };
  const row = Math.floor(action / SIZE);
  const col = action % SIZE;
  const next = board.map(function (line) { return line.slice(); });
  const captured = captures(next, row, col, player);
  next[row][col] = player;
  captured.forEach(function (position) { next[position[0]][position[1]] = player; });
  return { board: next, nextPlayer: -player };
}

function countPieces(board) {
  return board.flat().reduce(function (counts, value) {
    if (value === 1) counts.black += 1;
    if (value === -1) counts.white += 1;
    return counts;
  }, { black: 0, white: 0 });
}

function isFinished(board) {
  return legalActions(board, 1)[0] === PASS && legalActions(board, -1)[0] === PASS;
}

function actionName(action) {
  if (action === state.passAction) return "跳过";
  if (state.game === "connect4") return "第 " + (action + 1) + " 列";
  const cols = state.board[0].length;
  return String.fromCharCode(65 + (action % cols)) + (Math.floor(action / cols) + 1);
}

const MODEL_LABELS = {
  human: "真人",
  mcts: "MCTS",
  alphabeta: "Alpha-Beta",
  random: "随机",
  greedy: "贪心",
  alphazero: "AlphaZero",
  rgsc: "RGSC",
};

function playerKey(player) {
  return player === 1 ? "black" : "white";
}

function playerConfig(player) {
  return state.players[playerKey(player)];
}

function modelName(side) {
  return MODEL_LABELS[playerConfig(side).type];
}

function modelSummary(config) {
  const label = MODEL_LABELS[config.type];
  if (config.type === "mcts") return label + " · " + config.simulations + " sims";
  if (config.type === "alphabeta") return label + " · depth " + config.depth;
  if (config.type === "alphazero" || config.type === "rgsc") return label + " · " + config.checkpoint + " / " + config.simulations + " sims";
  return label;
}

function deriveMode() {
  const humanCount = [state.players.black, state.players.white].filter(function (config) { return config.type === "human"; }).length;
  return humanCount === 0 ? "ai" : "human";
}

function chooseAiAction(player) {
  const config = playerConfig(player);
  const actions = legalActions(state.board, player);
  if (actions.length === 1) return actions[0];
  if (config.type === "random") return actions[Math.floor(Math.random() * actions.length)];
  if (config.type === "greedy") return actions.slice().sort(function (a, b) {
    return captures(state.board, Math.floor(b / SIZE), b % SIZE, player).length - captures(state.board, Math.floor(a / SIZE), a % SIZE, player).length;
  })[0];

  // Local demo evaluator. Real MCTS, Alpha-Beta, AlphaZero, and RGSC will be called through api/ later.
  const corners = [0, SIZE - 1, SIZE * (SIZE - 1), PASS - SIZE];
  const preferred = actions.filter(function (action) { return corners.includes(action); });
  if (preferred.length) return preferred[0];
  return actions.slice().sort(function (a, b) {
    const score = function (action) {
      const row = Math.floor(action / SIZE);
      const col = action % SIZE;
      const captureScore = captures(state.board, row, col, player).length;
      const edgeScore = (row === 0 || row === SIZE - 1 ? 1 : 0) + (col === 0 || col === SIZE - 1 ? 1 : 0);
      const depthWeight = config.type === "alphabeta" ? config.depth : config.type === "mcts" ? Math.min(config.depth, 8) : 1;
      return captureScore * depthWeight + edgeScore;
    };
    return score(b) - score(a);
  })[0];
}

function configMarkup(side) {
  const config = state.players[side];
  if (["human", "random", "greedy"].includes(config.type)) {
    return '<div class="setup-config-empty">' + (config.type === "human" ? "由真人点击棋盘落子。" : "无需训练参数，直接使用本地规则。") + '</div>';
  }
  if (config.type === "mcts") {
    return '<div class="setup-param-grid single-param"><div class="setup-param"><label>模拟次数<input type="number" min="10" max="500" step="10" data-config-key="simulations" value="' + config.simulations + '"></label></div></div>';
  }
  if (config.type === "alphabeta") {
    return '<div class="setup-param-grid single-param"><div class="setup-param"><label>搜索深度<input type="number" min="1" max="16" step="1" data-config-key="depth" value="' + config.depth + '"></label></div></div>';
  }
  return '<div class="setup-param-grid"><div class="setup-param"><label>Checkpoint<select data-config-key="checkpoint"></select></label></div><div class="setup-param"><label>MCTS 模拟<input type="number" min="10" max="500" step="10" data-config-key="simulations" value="' + config.simulations + '"></label></div></div>';
}

function renderSetupConfig(side) {
  const config = state.players[side];
  const configEl = document.querySelector(side === "black" ? "#blackConfig" : "#whiteConfig");
  configEl.innerHTML = configMarkup(side);
  const checkpoint = configEl.querySelector('[data-config-key="checkpoint"]');
  if (checkpoint) {
    const files = checkpointLists[config.type] || [];
    if (!files.includes(config.checkpoint)) config.checkpoint = files[0] || "";
    for (const file of files) checkpoint.add(new Option(file, file));
    if (!files.length) checkpoint.add(new Option("没有匹配的检查点", ""));
    checkpoint.value = config.checkpoint;
  }
  configEl.querySelectorAll("[data-config-key]").forEach(function (input) {
    input.addEventListener("input", function () {
      const value = input.type === "number" ? Number(input.value) : input.value;
      state.players[side][input.dataset.configKey] = value;
    });
  });
}

function renderSetup() {
  document.querySelector("#blackModelSetup").value = state.players.black.type;
  document.querySelector("#whiteModelSetup").value = state.players.white.type;
  renderSetupConfig("black");
  renderSetupConfig("white");
}

function openSetup() {
  refreshCheckpointLists();
  setupOverlay.classList.remove("hidden");
}

async function refreshCheckpointLists() {
  const game = gameSetup.value, boardSize = sizeSetup.value.trim();
  const query = new URLSearchParams({ game, board_size: boardSize });
  try {
    const payload = await apiRequest("/api/agents?" + query);
    if (game !== gameSetup.value || boardSize !== sizeSetup.value.trim()) return;
    checkpointLists = Object.fromEntries(payload.agents.map(agent => [agent.type, agent.checkpoints]));
  } catch (error) {
    checkpointLists = {};
  }
  renderSetup();
}

function closeSetup() {
  setupOverlay.classList.add("hidden");
}

function buildBoard() {
  const rows = state.board.length, cols = state.board[0].length;
  const columns = document.querySelector(".top-coordinates");
  const numbers = document.querySelector(".side-coordinates");
  boardEl.innerHTML = "";
  const labels = (length, label) => Array.from({ length }, (_, index) => {
    const item = document.createElement("span");
    item.textContent = label(index);
    return item;
  });
  columns.replaceChildren(...labels(cols, index => String.fromCharCode(65 + index)));
  numbers.replaceChildren(...labels(rows, index => index + 1));
  columns.style.gridTemplateColumns = boardEl.style.gridTemplateColumns = "repeat(" + cols + ", 1fr)";
  numbers.style.gridTemplateRows = "repeat(" + rows + ", 1fr)";
  boardEl.style.aspectRatio = cols + " / " + rows;
  document.querySelector(".match-id").textContent = rows + "×" + cols;
  squareElements = Array.from({ length: rows }, () => Array(cols));
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const action = state.game === "connect4" ? col : row * cols + col;
      const square = document.createElement("button");
      square.className = "square";
      square.type = "button";
      square.setAttribute("role", "gridcell");
      square.setAttribute("aria-label", actionName(action));
      square.addEventListener("click", function () { handleHumanMove(action); });
      boardEl.appendChild(square);
      squareElements[row][col] = square;
    }
  }
}

function createPiece(value, animated) {
  const piece = document.createElement("span");
  piece.className = "piece " + (value === 1 ? "black" : "white") + (animated ? " enter" : "");
  return piece;
}

function createFlipPiece(previousValue, nextValue) {
  const flip = document.createElement("span");
  flip.className = "piece-flip";
  const front = document.createElement("span");
  front.className = "flip-face front " + (previousValue === 1 ? "black" : "white");
  const back = document.createElement("span");
  back.className = "flip-face back " + (nextValue === 1 ? "black" : "white");
  flip.appendChild(front);
  flip.appendChild(back);
  return flip;
}

function updatePiece(square, previousValue, nextValue, initialRender) {
  if (previousValue === nextValue) return;
  const oldPiece = square.querySelector(".piece, .piece-flip");
  if (oldPiece) oldPiece.remove();
  if (nextValue === 0) return;
  if (!initialRender && previousValue !== 0 && previousValue !== nextValue) {
    square.appendChild(createFlipPiece(previousValue, nextValue));
  } else {
    square.appendChild(createPiece(nextValue, !initialRender));
  }
}

function renderBoard() {
  const initialRender = squareElements.length === 0;
  if (initialRender) buildBoard();
  const legal = currentLegal();
  const rows = state.board.length, cols = state.board[0].length;
  const gravity = state.game === "connect4";
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const action = gravity ? col : row * cols + col;
      const square = squareElements[row][col];
      const previousValue = renderedBoard ? renderedBoard[row][col] : 0;
      updatePiece(square, previousValue, state.board[row][col], initialRender);
      const landing = !gravity || (state.board[row][col] === 0 && (row === rows - 1 || state.board[row + 1][col] !== 0));
      const last = !gravity || (state.board[row][col] !== 0 && (row === 0 || state.board[row - 1][col] === 0));
      square.classList.toggle("legal", legal.includes(action) && landing);
      square.classList.toggle("last-move", state.lastAction === action && last);
    }
  }
  renderedBoard = state.board.map(function (line) { return line.slice(); });
}

function renderStats() {
  const counts = countPieces(state.board);
  const occupied = counts.black + counts.white;
  const legal = currentLegal();
  const capacity = state.board.length * state.board[0].length;
  const turn = state.apiGameId ? state.moveNumber + 1 : Math.max(1, occupied - 3);
  const pass = legal.includes(state.passAction);
  document.querySelector("#blackCount").textContent = counts.black;
  document.querySelector("#whiteCount").textContent = counts.white;
  document.querySelector("#emptyCount").textContent = capacity - occupied;
  document.querySelector("#leadMetric").textContent = Math.abs(counts.black - counts.white);
  document.querySelector("#turnMetric").textContent = String(turn).padStart(2, "0");
  document.querySelector("#progressText").textContent = occupied + " / " + capacity;
  document.querySelector("#progressBar").style.width = Math.max(6, (occupied / capacity) * 100) + "%";
  document.querySelector("#moveCounter").textContent = state.gameOver ? "对局已结束" : !state.gameStarted ? "等待开始 · 请先确认配置" : "第 " + turn + " 手 · " + (pass ? "必须跳过" : legal.length + " 个合法走法");
  document.querySelector("#passButton").classList.toggle("hidden", !pass || !isHumanTurn());
  document.querySelector("#openSetupButton").disabled = state.gameStarted && !state.gameOver;
  document.querySelector("#turnLabel").textContent = state.gameOver ? "对局结束" : !state.gameStarted ? "等待开始" : (state.currentPlayer === 1 ? "黑方回合" : "白方回合");
  document.querySelector("#boardStatus").textContent = state.gameOver ? "已结束" : !state.gameStarted ? "未开始" : (isHumanTurn() ? "等待落子" : "AI 思考中");
  document.querySelector("#blackPlayerChip").classList.toggle("active-player", state.gameStarted && !state.gameOver && state.currentPlayer === 1);
  document.querySelector("#whitePlayerChip").classList.toggle("active-player", state.gameStarted && !state.gameOver && state.currentPlayer === -1);
  document.querySelector("#startButton span").textContent = state.gameStarted && !state.gameOver ? "结束对局" : "开始对局";
  document.querySelector("#autoPlayToggle").checked = state.autoPlay;
  document.querySelector("#intervalRange").value = String(Math.round(state.playbackInterval / 0.5));
  document.querySelector("#intervalValue").textContent = formatInterval(state.playbackInterval);
  document.querySelector("#stepButton").disabled = !state.gameStarted || state.gameOver || state.autoPlay || state.paused || isHumanTurn();
}

function renderMode() {
  state.mode = deriveMode();
  document.querySelector("#matchTitle").textContent = "当前对局";
  document.querySelector("#blackName").textContent = modelName(1);
  document.querySelector("#whiteName").textContent = modelName(-1);
  const summary = document.querySelector("#selectedModelsSummary");
  if (summary) {
    summary.innerHTML = '<div class="selected-model-row"><b>黑方 · ' + modelName(1) + '</b><span>' + escapeHtml(modelSummary(state.players.black)) + '</span></div><div class="selected-model-row"><b>白方 · ' + modelName(-1) + '</b><span>' + escapeHtml(modelSummary(state.players.white)) + '</span></div>';
  }
}

function renderResult() {
  const banner = document.querySelector("#resultBanner");
  if (!state.gameOver) {
    banner.classList.add("hidden");
    return;
  }
  const counts = countPieces(state.board);
  const side = state.apiGameId
    ? (Math.abs(state.result) === 1 ? state.result * state.currentPlayer : 0)
    : Math.sign(counts.black - counts.white);
  let winner;
  if (state.endedManually) {
    winner = "对局中止";
  } else if (side === 0) {
    winner = "和棋";
  } else {
    winner = (side === 1 ? "黑方" : "白方") + "获胜 · " + modelName(side);
  }
  document.querySelector("#resultWinner").textContent = winner;
  document.querySelector("#resultScore").textContent = "黑方 " + counts.black + " · 白方 " + counts.white;
  document.querySelector("#resultBlack").textContent = "黑方 " + counts.black;
  document.querySelector("#resultWhite").textContent = "白方 " + counts.white;
  document.querySelector("#resultLead").textContent = "差值 " + Math.abs(counts.black - counts.white);
  banner.classList.remove("hidden");
}

function renderEvents() {
  eventListEl.innerHTML = state.events.length ? state.events.map(function (event) {
    return "<div class=\"event\"><time>" + event.time + "</time><span><b>" + escapeHtml(event.text) + "</b></span><span class=\"event-tag\">" + event.tag + "</span></div>";
  }).join("") : "<div class=\"event\"><time>--:--</time><span><b>等待第一步</b></span><span class=\"event-tag\">READY</span></div>";
}

function render() {
  renderBoard();
  renderStats();
  renderMode();
  renderResult();
  renderEvents();
  const pauseButton = document.querySelector("#pauseButton");
  pauseButton.textContent = state.paused ? "继续" : "暂停";
  pauseButton.disabled = !state.gameStarted || state.gameOver;
}

function isHumanTurn() {
  if (!state.gameStarted || state.mode === "replay" || state.gameOver) return false;
  return playerConfig(state.currentPlayer).type === "human";
}

function addEvent(text, tag) {
  const now = new Date();
  const time = String(now.getHours()).padStart(2, "0") + ":" + String(now.getMinutes()).padStart(2, "0");
  state.events.unshift({ time: time, text: text, tag: tag });
  state.events = state.events.slice(0, 8);
}

function formatInterval(seconds) {
  return seconds === 0 ? "0s" : (seconds % 1 === 0 ? String(seconds) : seconds.toFixed(1)) + "s";
}

function clearAiTimer() {
  if (state.aiTimer !== null) {
    window.clearTimeout(state.aiTimer);
    state.aiTimer = null;
  }
}

function scheduleAiTurn() {
  clearAiTimer();
  if (!state.autoPlay || !state.gameStarted || state.gameOver || state.paused || isHumanTurn()) return;
  runAiTurn();
}

function finishIfNeeded() {
  if (!isFinished(state.board)) return false;
  const counts = countPieces(state.board);
  state.gameOver = true;
  state.endedManually = false;
  clearAiTimer();
  const winner = counts.black === counts.white ? "和棋" : counts.black > counts.white ? "黑方获胜" : "白方获胜";
  addEvent(winner + " · " + counts.black + " : " + counts.white, "FINAL");
  return true;
}

function playAction(action, source, inferenceMs) {
  if (!state.gameStarted) return;
  const legal = legalActions(state.board, state.currentPlayer);
  if (!legal.includes(action)) return;
  const player = state.currentPlayer;
  if (action === PASS) {
    addEvent((player === 1 ? "黑方" : "白方") + " 无合法落点，跳过", "PASS");
  } else {
    const applied = applyAction(state.board, player, action);
    state.board = applied.board;
    state.lastAction = action;
    const inferenceLabel = source === "你" ? "" : " · 推理 " + (inferenceMs / 1000).toFixed(2) + "s";
    addEvent((player === 1 ? "黑方" : "白方") + " 落子 " + actionName(action) + " · " + source + inferenceLabel, source === "你" ? "HUMAN" : "AI");
  }
  state.currentPlayer = -player;
  if (finishIfNeeded()) render();
  render();
  if (!state.gameOver && !isHumanTurn() && !state.paused && state.autoPlay) scheduleAiTurn();
}

function handleHumanMove(action) {
  if (!isHumanTurn() || state.paused || !currentLegal().includes(action)) return;
  if (state.apiGameId) { remoteMove(action); return; }
  playAction(action, "你");
}

function runAiTurn() {
  if (!state.gameStarted || state.gameOver || state.paused || isHumanTurn()) return;
  if (state.apiGameId) { remoteStep(); return; }
  const startedAt = performance.now();
  const action = chooseAiAction(state.currentPlayer);
  const inferenceMs = performance.now() - startedAt;
  const delay = state.autoPlay ? Math.max(0, state.playbackInterval * 1000 - inferenceMs) : 0;
  clearAiTimer();
  state.aiTimer = window.setTimeout(function () {
    state.aiTimer = null;
    playAction(action, modelName(state.currentPlayer), inferenceMs);
  }, delay);
}

async function endGame() {
  clearAiTimer();
  if (state.apiGameId) {
    try {
      const payload = await apiRequest("/api/games/" + state.apiGameId + "/end", { method: "POST" });
      applyRemoteState(payload);
    } catch (error) {
      addEvent("结束对局失败 · " + error.message, "ERROR");
    }
  }
  state.gameStarted = false;
  state.gameOver = true;
  state.endedManually = true;
  state.paused = true;
  addEvent("对局已结束", "END");
  render();
}

function resetGame() {
  clearAiTimer();
  state.mode = deriveMode();
  state.gameStarted = true;
  state.board = createInitialBoard();
  state.currentPlayer = 1;
  state.gameOver = false;
  state.endedManually = false;
  state.lastAction = null;
  state.paused = false;
  state.events = [];
  addEvent(state.mode === "ai" ? "AI 对战已准备" : "对局已准备", "READY");
  render();
  if (!isHumanTurn() && !state.paused && state.autoPlay) scheduleAiTurn();
}

document.querySelectorAll(".mode-button").forEach(function (button) {
  button.addEventListener("click", function () {
    if (button.dataset.mode === "replay") {
      addEvent("对局记录将在 API 完成后启用", "TODO");
      renderEvents();
      document.querySelectorAll(".mode-button").forEach(function (item) { item.classList.toggle("active", item.dataset.mode === "match"); item.setAttribute("aria-selected", item.dataset.mode === "match" ? "true" : "false"); });
      return;
    }
    document.querySelectorAll(".mode-button").forEach(function (item) { item.classList.toggle("active", item === button); item.setAttribute("aria-selected", item === button ? "true" : "false"); });
  });
});

document.querySelector("#blackModelSetup").addEventListener("change", function (event) { state.players.black.type = event.target.value; renderSetupConfig("black"); });
document.querySelector("#whiteModelSetup").addEventListener("change", function (event) { state.players.white.type = event.target.value; renderSetupConfig("white"); });
gameSetup.addEventListener("change", function () { sizeSetup.value = GAME_SIZES[gameSetup.value]; refreshCheckpointLists(); });
sizeSetup.addEventListener("change", refreshCheckpointLists);
document.querySelector("#passButton").addEventListener("click", function () { handleHumanMove(state.passAction); });
document.querySelector("#confirmSetup").addEventListener("click", function () { closeSetup(); addEvent("对局配置已保存", "SETUP"); render(); });
document.querySelector("#openSetupButton").addEventListener("click", openSetup);
document.querySelector("#startButton").addEventListener("click", function () { if (state.gameStarted && !state.gameOver) endGame(); else startRemoteGame(); });
document.querySelector("#pauseButton").addEventListener("click", function () { if (!state.gameStarted || state.gameOver) return; state.paused = !state.paused; if (state.paused) clearAiTimer(); render(); if (!state.paused && !isHumanTurn() && state.autoPlay) scheduleAiTurn(); });
document.querySelector("#autoPlayToggle").addEventListener("change", function (event) { state.autoPlay = event.target.checked; clearAiTimer(); render(); if (state.autoPlay && !isHumanTurn()) scheduleAiTurn(); });
document.querySelector("#intervalRange").addEventListener("input", function (event) { state.playbackInterval = Number(event.target.value) * 0.5; render(); if (state.autoPlay && !isHumanTurn()) scheduleAiTurn(); });
document.querySelector("#stepButton").addEventListener("click", function () { if (state.autoPlay || state.paused || state.gameOver || !state.gameStarted || isHumanTurn()) return; runAiTurn(); });
document.querySelector("#clearLog").addEventListener("click", function () { state.events = []; renderEvents(); });
document.querySelector("#themeButton").addEventListener("click", function () { document.body.classList.toggle("light"); });

addEvent("等待配置双方模型", "SETUP");
render();
renderSetup();
