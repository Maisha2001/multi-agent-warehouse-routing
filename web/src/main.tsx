import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import type { CSSProperties, FormEvent } from "react";
import "./style.css";

type Cell = [number, number];
type Scenario = {layout:string; load:string; policy:string; seed:string; outage:boolean; closure:boolean};
type Frame = {tick:number; positions:Cell[]; targets:Cell[]; jobs:(number|null)[]; phases:string[];
  queued:number; released:number; delivered:number; rejected:number; events:string[]; recovery:boolean};
type Lane = {key:string; name:string; frames:Frame[]};
type Replay = {rows:string[]; robots:number; jobs:number; closure:Cell|null; last_tick:number; lanes:Lane[]};
const initial:Scenario = {layout:"parallel",load:"busy",policy:"recovery",seed:"1081",outage:false,closure:false};
const key = (c:Cell) => c.join(",");
const coord = ([r,c]:Cell) => String.fromCharCode(65+c)+(r+1);

function LaneView({lane,data,tick,robot,pick}:{lane:Lane;data:Replay;tick:number;robot:number;pick:(n:number)=>void}) {
  const index=Math.min(tick,lane.frames.length-1);
  const frame=lane.frames[index];
  const at=new Map(frame.positions.map((c,i)=>[key(c),i]));
  const target=key(frame.targets[robot]);
  const selected=key(frame.positions[robot]);
  const latest=lane.frames.slice(0,index+1).reverse().find(f=>f.events.length);
  return <article className={"lane "+(lane.key==="reserved"?"planner":"learned")} aria-label={lane.name}>
    <div className="lane-heading"><h2><i/>{lane.name}</h2><b>{frame.delivered}<small> / {data.jobs} delivered</small></b></div>
    <div className="board-area">
      <div className="map" role="group" aria-label={lane.name+" warehouse map"}
        style={{"--cols":data.rows[0].length} as CSSProperties}>
        {data.rows.flatMap((row,r)=>Array.from(row,(tile,c)=>{
          const id=r+","+c, bot=at.get(id), closed=data.closure&&key(data.closure)===id;
          const border=r===0||r===data.rows.length-1||c===0||c===row.length-1;
          return <div key={id} className={["tile",tile==="#"?(border?"boundary":"rack"):"floor",
            tile==="S"?"station":"",closed?"closure":"",id===target?"target":""].join(" ")}>
            {tile==="S"&&<span aria-hidden="true" className="station-mark">◆</span>}
            {bot!==undefined&&<button type="button" aria-label={"Inspect robot "+(bot+1)+" in "+lane.name}
              className={"bot "+(frame.phases[bot]==="Offline"?"offline ":"")+(id===selected?"selected":"")}
              onClick={()=>pick(bot)}>{bot+1}</button>}
          </div>;
        }))}
      </div>
    </div>
    <div className="lane-stats"><div><span>Queued jobs</span><strong>{frame.queued}</strong></div>
      <div><span>Rejected moves</span><strong>{frame.rejected}</strong></div>
      <div><span>Jobs released</span><strong>{frame.released}</strong></div></div>
    <div className="inspection"><div><b>Robot {robot+1}</b><span className="phase">{frame.phases[robot]}</span></div>
      <span>Cell {coord(frame.positions[robot])} → {coord(frame.targets[robot])}{frame.jobs[robot]!==null?" · Job "+frame.jobs[robot]:" · Home"}</span></div>
    <div className="event"><span>Latest event</span><strong>{latest?.events.join(" · ")}</strong><time>t{latest?.tick}</time></div>
  </article>;
}

function App(){
  const [form,setForm]=useState(initial), [active,setActive]=useState(initial);
  const [data,setData]=useState<Replay|null>(null),[error,setError]=useState("");
  const [tick,setTick]=useState(0),[playing,setPlaying]=useState(false),[speed,setSpeed]=useState(1),[robot,setRobot]=useState(0);
  const [attempt,setAttempt]=useState(0);
  useEffect(()=>{
    const abort=new AbortController();
    setData(null); setError(""); setTick(0); setPlaying(false); setRobot(0);
    const params=new URLSearchParams(Object.entries(active).map(([k,v])=>[k,String(v)]));
    fetch("/api/replay?"+params,{signal:abort.signal}).then(async res=>{
      if(!res.ok) throw new Error("Could not load the replay. Check the scenario and try again.");
      return res.json() as Promise<Replay>;
    }).then(result=>{if(!abort.signal.aborted)setData(result)}).catch(e=>{if(!abort.signal.aborted)setError(String(e.message))});
    return ()=>abort.abort();
  },[active,attempt]);
  useEffect(()=>{
    if(!playing||!data)return;
    const timer=window.setInterval(()=>setTick(t=>Math.min(t+1,data.last_tick)),440/speed);
    return ()=>window.clearInterval(timer);
  },[playing,speed,data]);
  useEffect(()=>{if(data&&tick>=data.last_tick)setPlaying(false)},[tick,data]);
  function field<K extends keyof Scenario>(name:K,value:Scenario[K]){setForm(old=>({...old,[name]:value}))}
  function submit(e:FormEvent){e.preventDefault();setActive({...form});}
  function seek(v:number){setPlaying(false);setTick(v)}
  return <><header><div className="brand"><span className="logo" aria-hidden="true"><i/><i/><i/></span>Dispatch Room</div>
    <a href="https://github.com/Maisha2001/multi-agent-warehouse-routing">Project repository ↗</a></header>
    <main><section className="intro"><h1>Routing comparison</h1><p>Follow two controllers as they move the same jobs through a warehouse.</p></section>
    <form onSubmit={submit} className="settings"><div className="fields">
      <label>Warehouse<select value={form.layout} onChange={e=>field("layout",e.target.value)}><option value="parallel">Parallel aisles</option><option value="crossdock">Cross-dock</option></select></label>
      <label>Traffic<select value={form.load} onChange={e=>field("load",e.target.value)}><option value="quiet">Light · 2 robots</option><option value="busy">Busy · 4 robots</option></select></label>
      <label>Compare with planner<select value={form.policy} onChange={e=>field("policy",e.target.value)}><option value="recovery">Policy + recovery</option><option value="actor">Local policy</option></select></label>
      <label>Workload seed<input type="number" min="1000" max="1999" required value={form.seed} onChange={e=>field("seed",e.target.value)}/></label>
      <button className="apply" type="submit">Load scenario <span>→</span></button></div>
      <div className="checks"><label><input type="checkbox" checked={form.closure} onChange={e=>field("closure",e.target.checked)}/>Close one aisle cell</label>
      <label><input type="checkbox" checked={form.outage} onChange={e=>field("outage",e.target.checked)}/>Robot 1 outage · ticks 48–67</label></div></form>
    {error?<div role="alert" className="notice">{error} <button onClick={()=>setAttempt(n=>n+1)}>Retry</button></div>:
     !data?<p role="status" className="notice">Loading matched replays…</p>:
     <section aria-label="Replay">
      <div className="transport"><button className="play" onClick={()=>{if(tick===data.last_tick)setTick(0);setPlaying(p=>!p)}}>{playing?"Ⅱ  Pause":"▶  Play"}</button>
        <button className="step" aria-label="Advance one tick" disabled={tick===data.last_tick} onClick={()=>seek(tick+1)}>▸│</button>
        <label className="scrub"><span>Tick <b data-testid="current-tick">{tick}</b> / {data.last_tick}</span>
          <input aria-label="Replay tick" type="range" min="0" max={data.last_tick} value={tick} onChange={e=>seek(Number(e.target.value))}/></label>
        <label className="rate"><span>Speed</span><select aria-label="Playback speed" value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label></div>
      <div className="lanes">{data.lanes.map(lane=><LaneView key={lane.key} lane={lane} data={data} tick={tick} robot={robot} pick={setRobot}/>)}</div>
      <div className="legend"><span><i className="legend-station">◆</i> Station</span><span><i className="legend-goal"/> Selected robot’s target</span><span><i className="legend-rack"/> Storage rack</span>
        <label>Inspect robot <select value={robot} onChange={e=>setRobot(Number(e.target.value))}>{Array.from({length:data.robots},(_,i)=><option key={i} value={i}>{i+1}</option>)}</select></label></div>
     </section>}</main></>;
}
createRoot(document.getElementById("root")!).render(<App/>);
