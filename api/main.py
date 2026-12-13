from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.factory import agent_catalog
from api.game_service import GameManager
from api.room_service import RoomManager
from games import make_game, parse_size

ROOT = Path(__file__).resolve().parents[1]
manager = GameManager(ROOT)
rooms = RoomManager(manager)
app = FastAPI(title="OASIS API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlayerConfig(BaseModel):
    type: str
    simulations: int = Field(default=50, ge=1, le=2000)
    cpuct: float = 1.0
    depth: int = Field(default=4, ge=1, le=32)
    checkpoint: str | None = None


class CreateGameRequest(BaseModel):
    game: Literal["othello", "gomoku", "connect4"] = "othello"
    board_size: int | tuple[int, int] | None = None
    black: PlayerConfig
    white: PlayerConfig


class MoveRequest(BaseModel):
    action: int = Field(ge=0)


class CreateRoomRequest(BaseModel):
    nickname: str = Field(default="", max_length=24)
    color: Literal["black", "white"] = "black"
    opponent: PlayerConfig | None = None
    agents: dict[str, PlayerConfig] | None = None


class JoinRoomRequest(BaseModel):
    nickname: str = Field(default="", max_length=24)


def display_name(raw: str) -> str:
    """昵称留空时自动生成一个，避免 422 把用户挡在门外。"""
    name = (raw or "").strip()
    if name:
        return name
    return "玩家" + uuid4().hex[:3].upper()


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/agents")
def list_agents(game: str | None = None, board_size: str | None = None):
    try:
        selected = make_game(game, parse_size(board_size) if board_size else None) if game else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"agents": agent_catalog(ROOT, selected)}


@app.post("/api/games")
def create_game(request: CreateGameRequest):
    players = {"black": request.black.model_dump(), "white": request.white.model_dump()}
    try:
        session = manager.create(request.board_size, players, name=request.game)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return manager.response(session)


@app.get("/api/games/{game_id}")
def get_game(game_id: str):
    try:
        return manager.response(manager.get(game_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/games/{game_id}/moves")
def apply_move(game_id: str, request: MoveRequest):
    try:
        session = manager.get(game_id)
        side = "black" if session.state.current_player == 1 else "white"
        if session.agents[side] is not None:
            raise ValueError("current player is an agent")
        manager.apply(session, request.action, "human")
        return manager.response(session)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/games/{game_id}/step")
def agent_step(game_id: str):
    try:
        session = manager.get(game_id)
        manager.step(session)
        return manager.response(session)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/games/{game_id}/end")
def end_game(game_id: str):
    try:
        session = manager.end(manager.get(game_id))
        return manager.response(session)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/rooms")
def create_room(request: CreateRoomRequest, device_id: str | None = Header(default=None, alias="X-Device-Id")):
    opponent = request.opponent.model_dump() if request.opponent else None
    agents = {side: config.model_dump() for side, config in request.agents.items()} if request.agents else None
    if opponent or agents:
        if rooms.active_ai_rooms(device_id):
            raise HTTPException(status_code=429,
                                detail="你这台设备已有一个进行中的模型对局，请先结束或等待它下完")
    room = rooms.create(display_name(request.nickname), request.color, opponent, agents, device_id)
    return {"token": room.host_token, **rooms.response(room, room.host_token)}


@app.delete("/api/rooms/{room_id}")
def delete_room(room_id: str, token: str):
    try:
        rooms.close(room_id, token)
        return {"closed": room_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/rooms")
def list_rooms():
    ordered = sorted(rooms.rooms.values(), key=lambda room: room.created_at, reverse=True)
    return {"rooms": [{"room_id": room.room_id, "host": room.host_name, "guest": room.guest_name,
                       "color": "黑方" if room.host_player == 1 else "白方",
                       "status": "playing" if (room.guest_token or room.is_ai) else "waiting",
                       "opponent": "ai" if room.is_ai else "human",
                       "ai_vs_ai": room.is_ai_vs_ai,
                       "move_number": room.session.state.move_number,
                       "finished": room.session.finished}
                      for room in ordered if not room.session.finished]}


@app.get("/api/rooms/{room_id}")
def get_room(room_id: str, token: str | None = None):
    try:
        return rooms.response(rooms.get(room_id), token)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/rooms/{room_id}/join")
def join_room(room_id: str, request: JoinRoomRequest):
    try:
        room = rooms.get(room_id)
        token = rooms.join(room, display_name(request.nickname))
        return {"token": token, **rooms.response(room, token)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/rooms/{room_id}/moves")
def room_move(room_id: str, request: MoveRequest, token: str):
    try:
        room = rooms.get(room_id)
        player = rooms.player_for(room, token)
        if player is None:
            raise PermissionError("观战者不能落子")
        if room.session.state.current_player != player:
            raise ValueError("还没有轮到你行动")
        with rooms._lock:
            manager.apply(room.session, request.action, "human")
        return rooms.response(room, token)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
