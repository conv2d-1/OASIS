from dataclasses import dataclass, field
from threading import RLock, Thread
from time import sleep, time
from uuid import uuid4

from agents.factory import AGENT_TYPES, build_agent
from api.game_service import GameManager, GameSession

AI_MOVE_INTERVAL = 2.0  # 模型落子间隔（秒）


@dataclass
class Room:
    room_id: str
    host_name: str
    host_token: str
    host_player: int
    session: GameSession
    guest_name: str | None = None
    guest_token: str | None = None
    created_at: float = field(default_factory=time)
    agents: dict[int, object] = field(default_factory=dict)  # side(1/-1) -> agent
    owner_only: bool = False       # 双方都是模型：创建者只观战
    owner_device: str | None = None
    next_move_at: float = 0.0

    @property
    def guest_player(self):
        return -self.host_player

    @property
    def is_ai(self) -> bool:
        return bool(self.agents)

    @property
    def is_ai_vs_ai(self) -> bool:
        return self.owner_only

    @property
    def agent(self):
        return next(iter(self.agents.values()), None)

    @property
    def agent_side(self):
        return next(iter(self.agents), None)


class RoomManager:
    def __init__(self, games: GameManager):
        self.games = games
        self.rooms: dict[str, Room] = {}
        self._next_number = 0
        self._lock = RLock()
        Thread(target=self._ticker, daemon=True).start()

    # ---------- 房间创建 ----------
    def create(self, nickname: str, color: str, opponent: dict | None = None,
               agents: dict | None = None, device: str | None = None) -> Room:
        player = 1 if color == "black" else -1
        session = self.games.create(8, {"black": {"type": "human"}, "white": {"type": "human"}})
        self._next_number += 1
        room = Room(str(self._next_number), nickname, uuid4().hex, player, session,
                    owner_device=device)

        if agents and len(agents) == 2:
            # 双方模型：创建者是房主/观众，不占座位
            room.owner_only = True
            labels = {}
            for side, config in agents.items():
                agent = build_agent(self.games.root, session.game, dict(config))
                if agent is None:
                    continue
                side_value = 1 if side == "black" else -1
                room.agents[side_value] = agent
                session.agents[side] = agent
                labels[side_value] = AGENT_TYPES.get(config["type"], {}).get("label", config["type"])
            room.host_name = labels.get(1, "黑方模型")
            room.guest_name = labels.get(-1, "白方模型")
            room.host_player = 1
        elif opponent and opponent.get("type") not in (None, "", "human"):
            config = dict(opponent)
            agent = build_agent(self.games.root, session.game, config)
            if agent is not None:
                side_value = -player
                room.agents[side_value] = agent
                session.agents["black" if side_value == 1 else "white"] = agent
                room.guest_name = AGENT_TYPES.get(config["type"], {}).get("label", config["type"])

        room.next_move_at = time() + AI_MOVE_INTERVAL
        self.rooms[room.room_id] = room
        return room

    # ---------- 模型自动落子 ----------
    def _ticker(self) -> None:
        while True:
            sleep(0.4)
            now = time()
            with self._lock:
                for room in list(self.rooms.values()):
                    if room.session.finished or not room.agents:
                        continue
                    if room.session.state.current_player not in room.agents:
                        continue
                    if now < room.next_move_at:
                        continue
                    try:
                        self.games._auto_pass(room.session)
                        if (not room.session.finished
                                and room.session.state.current_player in room.agents):
                            self.games.step(room.session)
                    except Exception:
                        pass
                    room.next_move_at = time() + AI_MOVE_INTERVAL

    def active_ai_rooms(self, device: str | None) -> list[Room]:
        if not device:
            return []
        return [r for r in self.rooms.values()
                if r.owner_device == device and r.is_ai and not r.session.finished]

    def close(self, room_id: str, token: str) -> None:
        room = self.get(room_id)
        if token != room.host_token:
            raise PermissionError("invalid room token")
        self.rooms.pop(room.room_id, None)

    # ---------- 查询 ----------
    def get(self, room_id: str) -> Room:
        key = str(room_id).strip().lstrip("#")
        try:
            return self.rooms[key]
        except KeyError as exc:
            raise KeyError("room not found") from exc

    def join(self, room: Room, nickname: str) -> str:
        if room.owner_only:
            raise ValueError("room is full")
        if room.guest_token:
            raise ValueError("room is full")
        room.guest_name = nickname
        room.guest_token = uuid4().hex
        return room.guest_token

    def player_for(self, room: Room, token: str):
        if token == room.host_token:
            return None if room.owner_only else room.host_player
        if room.guest_token and token == room.guest_token:
            return room.guest_player
        raise PermissionError("invalid room token")

    def response(self, room: Room, token: str | None = None) -> dict:
        player = self.player_for(room, token) if token else None
        return {
            "room_id": room.room_id,
            "host": room.host_name,
            "guest": room.guest_name,
            "host_player": room.host_player,
            "your_player": player,
            "opponent": "ai" if room.is_ai else "human",
            "ai_vs_ai": room.is_ai_vs_ai,
            "owner": token == room.host_token if token else False,
            "status": "finished" if room.session.finished else (
                "playing" if (room.guest_token or room.is_ai) else "waiting"),
            "state": self.games.response(room.session),
        }
