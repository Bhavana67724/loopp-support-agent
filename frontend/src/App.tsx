import { useEffect, useRef, useState } from 'react'
import { Activity, AudioLines, Bot, Check, ChevronDown, ChevronRight, CircleHelp, Clock3, Command, Headphones, Mic, MicOff, PanelRightClose, PanelRightOpen, Paperclip, Radio, Send, ShieldCheck, Sparkles, Square, Volume2, X } from 'lucide-react'

type Message = { role: 'user'|'assistant'; content: string; citations?: {id:string;title:string;score:number}[]; escalated?: boolean }
type Step = { name:string; status:string; detail:string }
type Trace = {tool:string;latency_ms:number;status:string;input?:unknown;output?:unknown;error?:string}
const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const initialSteps: Step[] = [
  {name:'Understand request',status:'idle',detail:'Classify intent and session context'},
  {name:'Verify customer identity',status:'idle',detail:'Mock identity provider'},
  {name:'Check subscription tier',status:'idle',detail:'Mock subscription service'},
  {name:'Verify contract status',status:'idle',detail:'Mock CRM contract registry'},
  {name:'Retrieve policy context',status:'idle',detail:'Tier-aware knowledge retrieval'},
  {name:'Confidence and safety check',status:'idle',detail:'Grounding threshold and scope guardrail'},
  {name:'Generate grounded response',status:'idle',detail:'LLM with deterministic fallback'},
]
const starterPrompts = ['How do I download my invoice?','What features are included in my plan?','I want to cancel my subscription','I was charged twice. Can I get a refund?']

export default function App(){
  const [messages,setMessages] = useState<Message[]>([])
  const [input,setInput] = useState('')
  const [steps,setSteps] = useState<Step[]>(initialSteps)
  const [trace,setTrace] = useState<Trace[]>([])
  const [hits,setHits] = useState<any[]>([])
  const [confidence,setConfidence] = useState(0)
  const [metrics,setMetrics] = useState({latency_ms:0,tokens:0,estimated_cost_usd:0,fallback:''})
  const [session,setSession] = useState('')
  const [busy,setBusy] = useState(false)
  const [drawer,setDrawer] = useState(true)
  const [voice,setVoice] = useState(false)
  const [listening,setListening] = useState(false)
  const [speaking,setSpeaking] = useState(false)
  const [liveTranscript,setLiveTranscript] = useState('')
  const [apiStatus,setApiStatus] = useState('checking')
  const [expanded,setExpanded] = useState<string|null>('tool-traces')
  const abortRef = useRef<AbortController|null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const recognitionRef = useRef<any>(null)
  const finalTranscriptRef = useRef('')

  useEffect(()=>{ fetch(`${API}/health`).then(r=>r.json()).then(()=>setApiStatus('online')).catch(()=>setApiStatus('offline')) },[])
  useEffect(()=>{bottomRef.current?.scrollIntoView({behavior:'smooth'})},[messages,busy])
  useEffect(()=>()=>{window.speechSynthesis?.cancel(); recognitionRef.current?.stop()},[])

  function updateStep(name:string,status:string,detail:string){setSteps(prev=>{const idx=prev.findIndex(s=>s.name===name); if(idx<0)return [...prev,{name,status,detail}]; const copy=[...prev];copy[idx]={name,status,detail};return copy})}
  async function sendMessage(text=input){
    const clean=text.trim(); if(!clean||busy)return
    window.speechSynthesis?.cancel(); setSpeaking(false); recognitionRef.current?.stop(); setListening(false); setLiveTranscript('')
    setMessages(prev=>[...prev,{role:'user',content:clean}]);setInput('');setBusy(true);setSteps(initialSteps);setTrace([]);setHits([]);setConfidence(0)
    const controller=new AbortController();abortRef.current=controller
    try{
      const response=await fetch(`${API}/api/chat/stream`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:clean,session_id:session||null,mode:voice?'voice':'chat'}),signal:controller.signal})
      if(!response.ok||!response.body)throw new Error(`API error ${response.status}`)
      const reader=response.body.getReader();const decoder=new TextDecoder();let buffer='';let answer='';let citations:any[]=[];let escalated=false
      while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});const chunks=buffer.split('\n\n');buffer=chunks.pop()||''
        for(const chunk of chunks){const line=chunk.split('\n').find(l=>l.startsWith('data: '));if(!line)continue;const event=JSON.parse(line.slice(6))
          if(event.type==='meta')setSession(event.session_id)
          if(event.type==='step')updateStep(event.name,event.status,event.detail)
          if(event.type==='tool')setTrace(prev=>[...prev,{tool:event.name,latency_ms:0,status:event.status,output:event.result,error:event.error}])
          if(event.type==='retrieval'){setHits(event.hits);setConfidence(event.confidence)}
          if(event.type==='answer'){answer=event.content;citations=event.citations||[];escalated=event.escalated}
          if(event.type==='observability'){setMetrics({latency_ms:event.latency_ms,tokens:event.tokens,estimated_cost_usd:event.estimated_cost_usd,fallback:event.fallback||''});if(event.trace)setTrace(event.trace)}
        }
      }
      setMessages(prev=>[...prev,{role:'assistant',content:answer||'I could not complete the response. Please try again.',citations,escalated}])
      if(voice&&answer){speak(answer)}
    }catch(err:any){if(err.name!=='AbortError')setMessages(prev=>[...prev,{role:'assistant',content:'I can’t reach the support service right now. Please check the API connection and try again.',escalated:true}])}
    finally{setBusy(false);abortRef.current=null}
  }
  function stop(){abortRef.current?.abort();setBusy(false);updateStep('Generate grounded response','blocked','Generation interrupted by user')}
  function speak(text:string){if(!('speechSynthesis'in window))return;window.speechSynthesis.cancel();const utterance=new SpeechSynthesisUtterance(text);utterance.onstart=()=>setSpeaking(true);utterance.onend=()=>setSpeaking(false);utterance.onerror=()=>setSpeaking(false);window.speechSynthesis.speak(utterance)}
  function startListening(){
    const SpeechRecognition=(window as any).SpeechRecognition||(window as any).webkitSpeechRecognition
    if(!SpeechRecognition){setMessages(p=>[...p,{role:'assistant',content:'Voice input is not supported in this browser. Please use Chrome or Edge, or type your message.'}]);return}
    window.speechSynthesis.cancel();setSpeaking(false)
    const recognition=new SpeechRecognition();recognition.continuous=true;recognition.interimResults=true;recognition.lang='en-US';recognitionRef.current=recognition;finalTranscriptRef.current='';setLiveTranscript('')
    recognition.onstart=()=>setListening(true);recognition.onend=()=>setListening(false)
    recognition.onerror=()=>setListening(false)
    recognition.onresult=(event:any)=>{let finalText='';let interim='';for(let i=event.resultIndex;i<event.results.length;i++){const t=event.results[i][0].transcript;if(event.results[i].isFinal)finalText+=t;else interim+=t}if(finalText)finalTranscriptRef.current=(finalTranscriptRef.current+' '+finalText).trim();setLiveTranscript((finalTranscriptRef.current+' '+interim).trim());}
    recognition.start()
  }
  function stopListeningAndSend(){recognitionRef.current?.stop();setListening(false);const text=(finalTranscriptRef.current||liveTranscript).trim();if(text)sendMessage(text)}
  const completed=steps.filter(s=>s.status==='done').length
  return <div className="app-shell">
    <header className="topbar"><div className="brand"><div className="brand-mark"><span>l</span></div><span>loopp</span><span className="brand-divider"/><span className="product-name">Support Copilot</span><span className="env-pill">ASSESSMENT DEMO</span></div><div className="top-actions"><div className={`connection ${apiStatus}`}><i/>{apiStatus==='online'?'API connected':apiStatus==='offline'?'API offline':'Connecting'}</div><button className="icon-button" title="Help"><CircleHelp size={17}/></button><div className="avatar">BK</div></div></header>
    <main className="workspace">
      <section className="conversation-panel">
        <div className="conversation-head"><div><div className="eyebrow"><span className="live-dot"/> CUSTOMER SUPPORT / LIVE SESSION</div><h1>How can we help today?</h1><p>Grounded answers, verified customer context, and a human handoff when needed.</p></div><button className={`mode-toggle ${voice?'active':''}`} onClick={()=>setVoice(v=>!v)}><AudioLines size={16}/>{voice?'Voice mode on':'Enable voice'}<span className="toggle-knob"/></button></div>
        <div className="chat-area">
          {messages.length===0?<div className="welcome"><div className="welcome-icon"><Bot size={25}/><span><Sparkles size={12}/></span></div><h2>Hi there. I’m your support copilot.</h2><p>I can help with billing, subscriptions, account access, and product guidance. I’ll verify account context and cite the policy I use.</p><div className="prompt-grid">{starterPrompts.map((p,i)=><button key={p} className="prompt-card" onClick={()=>sendMessage(p)}><span>{['↗','◇','↻','◎'][i]}</span>{p}<ChevronRight size={15}/></button>)}</div><div className="demo-note"><ShieldCheck size={15}/> Demo environment · All customer records and actions are simulated</div></div>:<div className="message-list">{messages.map((m,i)=><div className={`message-row ${m.role}`} key={i}><div className="message-avatar">{m.role==='assistant'?<Bot size={17}/>:<span>BK</span>}</div><div className="message-content"><div className="message-meta">{m.role==='assistant'?'Loopp Assistant':'You'} <span>· {m.role==='assistant'?'AI support':'Just now'}</span></div><div className={`bubble ${m.escalated?'escalated':''}`}>{m.content}</div>{m.citations&&m.citations.length>0&&<div className="citations"><span>GROUNDED IN</span>{m.citations.map(c=><span className="citation" key={c.id}><ShieldCheck size={12}/>{c.title}</span>)}</div>}{m.escalated&&<div className="handoff"><Headphones size={14}/> Human support recommended</div>}</div></div>)}{busy&&<div className="message-row assistant"><div className="message-avatar"><Bot size={17}/></div><div className="message-content"><div className="message-meta">Loopp Assistant <span>· thinking</span></div><div className="typing"><i/><i/><i/><span>Working through support workflow</span></div></div></div>}<div ref={bottomRef}/></div>}
        </div>
        {voice&&<div className="voice-strip"><div className={`waveform ${listening?'listening':''} ${speaking?'speaking':''}`}>{Array.from({length:26},(_,i)=><i key={i} style={{'--h':`${8+Math.abs(Math.sin(i*1.7))*24}px`} as React.CSSProperties}/>)}</div><div className="voice-copy"><strong>{listening?'Listening…':speaking?'Speaking…':'Voice mode ready'}</strong><span>{liveTranscript||'Speak naturally. You can interrupt playback at any time.'}</span></div>{listening?<button className="voice-action stop" onClick={stopListeningAndSend}><Square size={14}/> Send</button>:<button className="voice-action" onClick={startListening}><Mic size={15}/> Talk</button>}{speaking&&<button className="voice-action stop" onClick={()=>{window.speechSynthesis.cancel();setSpeaking(false)}}><MicOff size={14}/> Interrupt</button>}</div>}
        <div className="composer-wrap"><div className="composer"><button className="attach-button" title="Attachment unavailable in demo"><Paperclip size={17}/></button><input value={input} onChange={e=>setInput(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMessage()}}} placeholder="Ask a question about your account…" disabled={busy}/><button className="mic-button" title="Voice input" onClick={()=>{setVoice(true);startListening()}}><Mic size={17}/></button>{busy?<button className="send-button stop-send" onClick={stop}><Square size={15}/></button>:<button className="send-button" onClick={()=>sendMessage()} disabled={!input.trim()}><Send size={16}/></button>}</div><div className="composer-foot"><span><ShieldCheck size={12}/> Protected demo workspace</span><span>AI can make mistakes. Verify critical account decisions.</span></div></div>
      </section>
      <aside className={`insights-panel ${drawer?'':'collapsed'}`}>
        <div className="insights-head"><div><span className="eyebrow">LIVE OBSERVABILITY</span><h3>Run insights</h3></div><button className="icon-button" onClick={()=>setDrawer(v=>!v)} title={drawer?'Collapse insights':'Expand insights'}>{drawer?<PanelRightClose size={17}/>:<PanelRightOpen size={17}/>}</button></div>
        {drawer&&<div className="insights-scroll">
          <div className="metric-grid"><div className="metric-card"><span>LATENCY</span><strong>{metrics.latency_ms?`${metrics.latency_ms}ms`:'—'}</strong><small><Clock3 size={11}/> End-to-end</small></div><div className="metric-card"><span>TOKENS</span><strong>{metrics.tokens||'—'}</strong><small><Activity size={11}/> Estimated usage</small></div><div className="metric-card"><span>EST. COST</span><strong>{metrics.estimated_cost_usd?`$${metrics.estimated_cost_usd.toFixed(5)}`:'$0.00000'}</strong><small><Command size={11}/> USD / request</small></div><div className="metric-card"><span>SIMILARITY</span><strong>{confidence?`${Math.round(confidence*100)}%`:'—'}</strong><small><ShieldCheck size={11}/> Retrieval score</small></div></div>
          <div className="section-block"><div className="section-title"><span>AGENT WORKFLOW</span><span className="progress-count">{completed}/{steps.length} completed</span></div><div className="progress-track"><i style={{width:`${completed/steps.length*100}%`}}/></div><div className="steps-list">{steps.map((s,i)=><div className="step-row" key={s.name}><div className={`step-icon ${s.status}`}>{s.status==='done'?<Check size={12}/>:s.status==='running'?<span className="mini-spinner"/>:s.status==='blocked'?<X size={12}/>:<span>{i+1}</span>}</div><div className="step-text"><strong>{s.name}</strong><small>{s.detail}</small></div><span className={`status-label ${s.status}`}>{s.status==='idle'?'WAITING':s.status.toUpperCase()}</span></div>)}</div></div>
          <div className="section-block"><button className="section-title disclosure" onClick={()=>setExpanded(expanded==='tool-traces'?null:'tool-traces')}><span>TOOL EXECUTION TRACES <b>{trace.length}</b></span>{expanded==='tool-traces'?<ChevronDown size={15}/>:<ChevronRight size={15}/>}</button>{expanded==='tool-traces'&&<div className="trace-list">{trace.length===0?<div className="empty-state">Tool calls will appear here as the agent runs.</div>:trace.map((t,i)=><div className="trace-card" key={i}><div className="trace-top"><code>{t.tool}</code><span className={t.status==='success'?'success-text':'error-text'}>{t.status}</span></div><div className="trace-bottom"><span>{t.latency_ms?`${t.latency_ms}ms`:'mock call'}</span><span>{t.output?'Response received':t.error||'—'}</span></div><pre>{JSON.stringify(t.output||{error:t.error},null,2)}</pre></div>)}</div>}</div>
          <div className="section-block"><button className="section-title disclosure" onClick={()=>setExpanded(expanded==='retrieval'?null:'retrieval')}><span>RETRIEVAL & SOURCES <b>{hits.length}</b></span>{expanded==='retrieval'?<ChevronDown size={15}/>:<ChevronRight size={15}/>}</button>{expanded==='retrieval'&&<div className="retrieval-list">{hits.length===0?<div className="empty-state">Retrieved policy chunks will appear here.</div>:hits.map((h:any)=><div className="retrieval-card" key={h.id}><div><strong>{h.title}</strong><span>{h.tier} · {h.id}</span></div><b>{Math.round(h.score*100)}%</b></div>)}</div>}</div>
          {metrics.fallback&&<div className="fallback-note"><Radio size={14}/><div><strong>Fallback active</strong><span>{metrics.fallback.replaceAll('_',' ')}</span></div></div>}
          <div className="guardrail-card"><div><ShieldCheck size={16}/><strong>Safety guardrails active</strong></div><ul><li>Identity verification before account-specific actions</li><li>Low-confidence answers routed to a human</li><li>Refunds are reviewed, never auto-approved</li><li>Demo actions do not modify real customer data</li></ul></div>
        </div>}
      </aside>
    </main>
    <footer className="footer"><span>LOOPP SUPPORT AGENT <b>·</b> TECHNICAL ASSESSMENT BUILD</span><span>Built with React · FastAPI · Retrieval grounding</span></footer>
  </div>
}
