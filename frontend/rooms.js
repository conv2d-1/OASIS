const API=window.OASIS_API_BASE||(window.location.protocol+"//"+window.location.hostname+":8000");
const SIZE=8;
let mode="idle";              // idle | player | spectator
let roomId="",token="",myPlayer=0,status="",currentPlayer=0,board=[],legal=[],lastAction=null;
let oppLegal=[],myPoints=[],oppPoints=[];
let isOwner=false;
let squares=[],rendered=null;
const $=id=>document.getElementById(id);
const msg=t=>{const el=$("message");if(el)el.textContent=t};

/* 设备标识：用于限制单设备同时只能开一个模型对局 */
function deviceId(){
  let id=localStorage.oasisDeviceId;
  if(!id){
    id="dev-"+Math.random().toString(16).slice(2)+Date.now().toString(16);
    localStorage.oasisDeviceId=id;
  }
  return id;
}

async function req(path,opt){
  const headers=Object.assign({"Content-Type":"application/json","X-Device-Id":deviceId()},(opt&&opt.headers)||{});
  const r=await fetch(API+path,Object.assign({},opt||{},{headers}));
  const d=await r.json().catch(()=>({}));
  if(!r.ok){
    const detail=Array.isArray(d.detail)?d.detail.map(x=>x.msg||x).join("；"):(d.detail||"请求失败");
    throw Error(detail);
  }
  return d;
}

/* ---------- 本地保存每个房间的玩家 token ---------- */
function tokenMap(){
  try{return JSON.parse(localStorage.oasisRoomTokens||"{}")}catch(e){return{}}
}
function tokenFor(id){return tokenMap()[id]||""}
function forgetToken(id){
  const map=tokenMap(); delete map[id];
  localStorage.oasisRoomTokens=JSON.stringify(map);
}
function rememberToken(id,t){
  if(!id||!t)return;
  const map=tokenMap(); map[id]=t;
  localStorage.oasisRoomTokens=JSON.stringify(map);
}

/* ---------- 棋盘：与 index.html / app.js 一致 ---------- */
function buildBoard(){
  const el=$("board"); if(!el)return;
  el.innerHTML=""; squares=[];
  for(let r=0;r<SIZE;r++){
    squares[r]=[];
    for(let c=0;c<SIZE;c++){
      const action=r*SIZE+c;
      const sq=document.createElement("button");
      sq.className="square"; sq.type="button";
      sq.setAttribute("role","gridcell");
      sq.setAttribute("aria-label","落子 "+action);
      sq.addEventListener("click",()=>play(action));
      el.appendChild(sq);
      squares[r][c]=sq;
    }
  }
  rendered=null;
}

function createPiece(value,animated){
  const piece=document.createElement("span");
  piece.className="piece "+(value===1?"black":"white")+(animated?" enter":"");
  return piece;
}
function createFlipPiece(prev,next){
  const flip=document.createElement("span"); flip.className="piece-flip";
  const front=document.createElement("span"); front.className="flip-face front "+(prev===1?"black":"white");
  const back=document.createElement("span"); back.className="flip-face back "+(next===1?"black":"white");
  flip.appendChild(front); flip.appendChild(back);
  return flip;
}
function updatePiece(square,prev,next,initial){
  if(prev===next)return;
  const old=square.querySelector(".piece,.piece-flip");
  if(old)old.remove();
  if(next===0)return;
  if(!initial&&prev!==0&&prev!==next)square.appendChild(createFlipPiece(prev,next));
  else square.appendChild(createPiece(next,!initial));
}
function canPlay(){
  return mode==="player"&&status==="playing"&&myPlayer!==0&&currentPlayer===myPlayer;
}
function renderBoard(){
  if(!$("board"))return;
  if(squares.length!==SIZE)buildBoard();
  const initial=squares.length===0;
  for(let r=0;r<SIZE;r++){
    for(let c=0;c<SIZE;c++){
      const action=r*SIZE+c;
      const sq=squares[r][c];
      const prev=rendered?rendered[r][c]:0;
      const value=board[r]?board[r][c]:0;
      updatePiece(sq,prev,value,initial);
      const mine=myPoints.includes(action);
      const theirs=oppPoints.includes(action);
      sq.classList.toggle("legal",mine);
      sq.classList.toggle("legal-opponent",theirs&&!mine);
      sq.classList.toggle("last-move",lastAction===action);
    }
  }
  rendered=board.map(row=>row.slice());
}
function countPieces(){
  let black=0,white=0;
  board.forEach(row=>row.forEach(v=>{if(v===1)black+=1;else if(v===-1)white+=1}));
  return {black,white};
}

/* ---------- 渲染房间 ---------- */
function render(d){
  status=d.status||"waiting";
  currentPlayer=d.state?d.state.current_player:0;
  board=d.state?d.state.board:[];
  legal=(d.state&&d.state.legal_actions)||[];
  oppLegal=(d.state&&d.state.opponent_legal_actions)||[];
  lastAction=d.state?d.state.last_action:null;
  isOwner=Boolean(d.owner);
  if(mode==="player"&&d.your_player!==undefined&&d.your_player!==null)myPlayer=d.your_player;
  if(mode==="spectator"||d.ai_vs_ai)myPlayer=0;

  // 对局未开始/已结束时一律不显示可落点
  const myTurn=status==="playing"&&myPlayer!==0&&currentPlayer===myPlayer;
  if(status!=="playing"){ myPoints=[]; oppPoints=[]; }
  else if(myPlayer===0||myTurn){ myPoints=legal; oppPoints=[]; }
  else { myPoints=[]; oppPoints=legal; }

  $("game").classList.remove("hidden");
  $("roomTitle").textContent="房间 #"+d.room_id;
  $("roomStatus").textContent=(d.host||"-")+(d.ai_vs_ai?"":"（"+(d.host_player===1?"黑":"白")+"）")+(d.guest?" vs "+d.guest:"，等待对手加入");
  const spectating=mode==="spectator"||Boolean(d.ai_vs_ai);
  $("spectatorTag").classList.toggle("hidden",!spectating);
  $("spectatorTag").textContent=d.ai_vs_ai?"机机对局 · 观战":"观战中 · 只读";
  $("closeRoom").classList.toggle("hidden",!isOwner);

  if(status==="waiting")$("turn").textContent="等待对手加入";
  else if(status==="finished")$("turn").textContent="对局结束";
  else if(spectating)$("turn").textContent=(currentPlayer===1?"黑方":"白方")+"回合 · 观战";
  else $("turn").textContent=currentPlayer===myPlayer?"轮到你落子":"等待对手行动";

  const lastMove=d.state&&Array.isArray(d.state.moves)&&d.state.moves.length?d.state.moves[d.state.moves.length-1]:null;
  if(status==="playing"&&lastMove&&lastMove.source==="pass")
    msg((lastMove.player===1?"黑方":"白方")+"无子可下，已自动跳过");

  const counts=countPieces();
  $("pieceCount").textContent="黑 "+counts.black+" · 白 "+counts.white;
  renderPlayers(d,counts);
  renderBoard();
}

/* 棋盘上方的双方信息条，样式与主对局页一致 */
function renderPlayers(d,counts){
  if(!$("blackName"))return;
  const hostIsBlack=d.host_player===1;
  let blackName=hostIsBlack?d.host:(d.guest||"等待加入");
  let whiteName=hostIsBlack?(d.guest||"等待加入"):d.host;
  if(d.opponent==="ai"){
    if(hostIsBlack)whiteName+="（模型）";
    else blackName+="（模型）";
  }
  if(mode==="player"&&myPlayer===1)blackName+="（你）";
  if(mode==="player"&&myPlayer===-1)whiteName+="（你）";
  $("blackName").textContent=blackName;
  $("whiteName").textContent=whiteName;
  $("blackCount").textContent=counts.black;
  $("whiteCount").textContent=counts.white;
  $("blackPlayerChip").classList.toggle("active-player",status==="playing"&&currentPlayer===1);
  $("whitePlayerChip").classList.toggle("active-player",status==="playing"&&currentPlayer===-1);
  $("turnLabel").textContent=status==="waiting"?"等待开始":status==="finished"?"对局结束":(currentPlayer===1?"黑方回合":"白方回合");
}

/* ---------- 进入 / 观战 ---------- */
async function startPlayer(id,tok,silent){
  mode="player"; roomId=String(id); token=tok||"";
  try{
    const d=await req(`/api/rooms/${roomId}?token=${encodeURIComponent(token)}`);
    render(d);
    rememberToken(roomId,token);
    $("game").scrollIntoView({behavior:"smooth",block:"start"});
    return true;
  }catch(e){
    if(!silent)msg(e.message);
    mode="idle";
    return false;
  }
}

async function startSpectate(id){
  mode="spectator"; roomId=String(id); token=""; myPlayer=0;
  try{ render(await req(`/api/rooms/${roomId}`)); }
  catch(e){ msg(e.message); mode="idle"; return; }
  msg("正在观战房间 #"+roomId+"（只读）");
  $("game").scrollIntoView({behavior:"smooth",block:"start"});
}

function stopWatching(){
  mode="idle"; roomId=""; token="";
  $("game").classList.add("hidden");
}

/* ---------- 交互 ---------- */
function nick(){
  const raw=($("nickname").value||"").trim();
  return raw||("玩家"+Math.floor(Math.random()*900+100));
}

async function play(action){
  if(mode!=="player"||!roomId||!canPlay()||!legal.includes(action))return;
  try{
    const d=await req(`/api/rooms/${roomId}/moves?token=${encodeURIComponent(token)}`,{method:"POST",body:JSON.stringify({action})});
    render(d);
  }catch(e){msg(e.message)}
}

async function create(){
  try{
    const type=$("opponent").value;
    const body={nickname:nick(),color:$("color").value};
    if(type==="vs"){
      body.agents={
        black:modelConfigFor("black",$("blackModel").value||"mcts"),
        white:modelConfigFor("white",$("whiteModel").value||"random")
      };
    }else{
      const opponent=opponentConfig();
      if(opponent)body.opponent=opponent;
    }
    const d=await req("/api/rooms",{method:"POST",body:JSON.stringify(body)});
    rememberToken(d.room_id,d.token);
    await startPlayer(d.room_id,d.token);
    if(d.ai_vs_ai)msg("机机对局 #"+d.room_id+" 已开始，每 2 秒一步，可分享链接邀请观战");
    else if(d.opponent==="ai")msg("房间已创建（#"+d.room_id+"），对手："+(d.guest||"模型")+"，已直接开局");
    else msg("房间已创建（#"+d.room_id+"），把房间号发给对手");
    refreshRooms();
  }catch(e){msg(e.message)}
}

async function join(id){
  const target=String(id||$("roomId").value||"").trim().replace(/^#/,"");
  if(!target){msg("请先填写房间号");return}
  const known=tokenFor(target);
  if(known){
    if(await startPlayer(target,known,true))return;
    forgetToken(target);   // token 已失效（例如服务重启），清掉再走加入流程
  }
  try{
    const d=await req(`/api/rooms/${target}/join`,{method:"POST",body:JSON.stringify({nickname:nick()})});
    await startPlayer(d.room_id,d.token);
    msg("已加入房间 #"+d.room_id);
    refreshRooms();
  }catch(e){msg(e.message)}
}

/* ---------- 房间列表 ---------- */
function roomRow(r){
  const row=document.createElement("div"); row.className="room-row";

  const info=document.createElement("div"); info.className="room-info";
  const no=document.createElement("span"); no.className="room-no"; no.textContent="#"+r.room_id;
  const names=document.createElement("span"); names.className="room-names";
  names.innerHTML=r.guest
    ? r.host+'<span class="vs">vs</span>'+r.guest
    : r.host+'<span class="vs">·</span>等待对手';
  const badge=document.createElement("span");
  badge.className="room-badge"+((r.opponent==="ai"||r.status!=="waiting")?" playing":"");
  badge.textContent=r.ai_vs_ai?"机机对局":(r.opponent==="ai"?"人机对局":(r.status==="waiting"?"等待加入":"对局中"));
  info.append(no,names,badge);

  const actions=document.createElement("div"); actions.className="room-actions";
  const known=tokenFor(r.room_id);
  const canEnter=Boolean(known)||r.status==="waiting";

  const enter=document.createElement("button");
  enter.className="mini-button primary";
  enter.textContent=known?"进入":(r.status==="waiting"?"加入":"已满");
  enter.disabled=!canEnter;
  enter.onclick=()=>join(r.room_id);

  const watch=document.createElement("button");
  watch.className="mini-button";
  watch.textContent="观战";
  watch.onclick=()=>startSpectate(r.room_id);

  actions.append(enter,watch);
  row.append(info,actions);
  return row;
}

function renderRooms(list){
  const el=$("rooms");
  if(!list||!list.length){el.textContent="暂无房间，创建一个或等待别人创建";return}
  el.innerHTML="";
  list.forEach(r=>el.appendChild(roomRow(r)));
}

async function refreshRooms(){
  try{
    const d=await req("/api/rooms");
    renderRooms(d.rooms);
    const meta=$("roomsMeta");
    if(meta)meta.textContent="共 "+d.rooms.length+" 个房间 · 每 2 秒自动刷新 · 最近 "+new Date().toLocaleTimeString("zh-CN",{hour12:false});
  }catch(e){
    const el=$("rooms"); if(el)el.textContent="房间列表加载失败："+e.message;
    const meta=$("roomsMeta"); if(meta)meta.textContent="API 地址："+API;
  }
}

/* ---------- 轮询自己所在的房间 ---------- */
setInterval(async()=>{
  if(mode==="idle"||!roomId)return;
  const path=mode==="player"
    ? `/api/rooms/${roomId}?token=${encodeURIComponent(token)}`
    : `/api/rooms/${roomId}`;
  try{ render(await req(path)); }
  catch(e){ msg(e.message); if(/not found/i.test(e.message))stopWatching(); }
},1000);

/* ---------- 对手模型选择 ---------- */
let agentCatalog=[];
const SIMS_TYPES=["mcts","alphazero","rgsc"];
const CKPT_TYPES=["alphazero","rgsc"];

function fillModelSelect(select,placeholder){
  select.innerHTML="";
  const first=document.createElement("option");
  first.value=""; first.textContent=placeholder;
  select.appendChild(first);
  agentCatalog.filter(a=>a.type!=="human"&&a.available).forEach(a=>{
    const o=document.createElement("option");
    o.value=a.type; o.textContent=a.label;
    select.appendChild(o);
  });
}

async function loadAgents(){
  try{
    const d=await req("/api/agents?game=othello&board_size=8");
    agentCatalog=d.agents||[];
    const sel=$("opponent");
    sel.innerHTML="";
    const human=document.createElement("option");
    human.value="human"; human.textContent="对手：真人";
    sel.appendChild(human);
    agentCatalog.filter(a=>a.type!=="human"&&a.available).forEach(a=>{
      const o=document.createElement("option");
      o.value=a.type; o.textContent="对手："+a.label;
      sel.appendChild(o);
    });
    const vs=document.createElement("option");
    vs.value="vs"; vs.textContent="双方模型（观战）";
    sel.appendChild(vs);
    sel.onchange=updateForm;
    fillModelSelect($("blackModel"),"选择黑方模型");
    fillModelSelect($("whiteModel"),"选择白方模型");
    $("blackModel").value="mcts";
    $("whiteModel").value="random";
    $("blackModel").onchange=()=>syncSideParams("black");
    $("whiteModel").onchange=()=>syncSideParams("white");
    updateForm();
    const preset=new URLSearchParams(location.search).get("opponent");
    if(preset&&[...sel.options].some(o=>o.value===preset)){
      sel.value=preset;
      updateForm();
    }
  }catch(e){/* 拉不到就只保留真人 */}
}

/* 每一侧的参数行按所选模型单独显示 */
function syncSideParams(side){
  const type=$(side+"Model").value;
  const sims=$(side+"Sims").closest(".param");
  const depth=$(side+"Depth").closest(".param");
  const ckWrap=$(side+"Checkpoint").closest(".param");
  sims.classList.toggle("hidden",!SIMS_TYPES.includes(type));
  depth.classList.toggle("hidden",type!=="alphabeta");
  const meta=agentCatalog.find(a=>a.type===type);
  const checkpoints=(meta&&meta.checkpoints)||[];
  const select=$(side+"Checkpoint");
  select.innerHTML="";
  const auto=document.createElement("option");
  auto.value=""; auto.textContent="自动选择";
  select.appendChild(auto);
  checkpoints.forEach(path=>{
    const o=document.createElement("option"); o.value=path; o.textContent=path;
    select.appendChild(o);
  });
  ckWrap.classList.toggle("hidden",!CKPT_TYPES.includes(type)||!checkpoints.length);
}

function updateForm(){
  const type=$("opponent").value;
  const vs=type==="vs";
  $("createForm").classList.toggle("vs",vs);
  $("color").style.display=vs?"none":"";
  $("vsBlackRow").classList.toggle("hidden",!vs);
  $("vsWhiteRow").classList.toggle("hidden",!vs);
  const single=type!=="human"&&!vs;
  $("agentParams").classList.toggle("hidden",!single);
  if(vs){
    syncSideParams("black");
    syncSideParams("white");
    return;
  }
  if(!single)return;
  $("agentSims").closest(".param").classList.toggle("hidden",!SIMS_TYPES.includes(type));
  $("agentDepth").closest(".param").classList.toggle("hidden",type!=="alphabeta");
  const meta=agentCatalog.find(a=>a.type===type);
  const checkpoints=(meta&&meta.checkpoints)||[];
  const select=$("agentCheckpoint");
  select.innerHTML="";
  const auto=document.createElement("option");
  auto.value=""; auto.textContent="自动选择";
  select.appendChild(auto);
  checkpoints.forEach(path=>{
    const o=document.createElement("option"); o.value=path; o.textContent=path;
    select.appendChild(o);
  });
  select.closest(".param").classList.toggle("hidden",!CKPT_TYPES.includes(type)||!checkpoints.length);
}

function modelConfigFor(side,type){
  const config={type};
  if(SIMS_TYPES.includes(type))config.simulations=Number($(side+"Sims").value||50);
  if(type==="alphabeta")config.depth=Number($(side+"Depth").value||4);
  const checkpoint=$(side+"Checkpoint").value;
  if(CKPT_TYPES.includes(type)&&checkpoint)config.checkpoint=checkpoint;
  return config;
}

function opponentConfig(){
  const type=$("opponent").value;
  if(!type||type==="human"||type==="vs")return null;
  return modelConfigFor("agent",type);
}

$("create").onclick=create;

$("closeRoom").onclick=async()=>{
  if(!roomId||!token)return;
  try{
    await req(`/api/rooms/${roomId}?token=${encodeURIComponent(token)}`,{method:"DELETE"});
    msg("房间 #"+roomId+" 已结束");
    stopWatching();
    refreshRooms();
  }catch(e){msg(e.message)}
};
$("join").onclick=()=>join();
$("nickname").addEventListener("keydown",e=>{if(e.key==="Enter")create()});
$("roomId").addEventListener("keydown",e=>{if(e.key==="Enter")join()});

/* ---------- 链接直达：?room=3&token=... 或 ?room=3&spectate=1 ---------- */
const params=new URLSearchParams(location.search);
const presetRoom=params.get("room");
if(presetRoom&&$("roomId"))$("roomId").value=presetRoom;
if(presetRoom&&params.get("token")){ startPlayer(presetRoom,params.get("token")); }
else if(presetRoom&&params.get("spectate")){ startSpectate(presetRoom); }

buildBoard();
loadAgents();
refreshRooms();
setInterval(refreshRooms,2000);
